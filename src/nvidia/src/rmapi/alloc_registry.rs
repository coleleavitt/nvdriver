//! Pure `#![no_std]` allocation lifecycle & budget registry for RMAPI OS memory
//! records (`struct nv_rs_rmapi_alloc` in `kernel-open/nvidia/rmapi_node.c`).
//!
//! Replaces C's manual `struct list_head`, hand-rolled `users` refcount, `freed`
//! tombstone, and page-budget globals so `LIST_POISON` double-unlink bugs (#118,
//! #126) and refcount underflows/overflows are impossible by construction.

/// One tracked OS memory allocation record owned by the registry until its
/// reference count reaches zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocRecord {
    pub token: u64,
    pub ptr: usize,
    pub count: u64,
    /// What the record took from the budget, at most `count`. A record riding on a shared-file extent's charge
    /// carries the pages of the page array it allocates (`nv_rs_rmapi_page_array_pages`), and the first record of an
    /// extent carries 0, the extent holding that charge; `count` keeps the real size the pages are unpinned with.
    pub charge: u64,
    /// Pages of this record's charge held for the encoded addresses of its first per-device DMA map
    /// (`nv_rs_rmapi_page_array_pages`). They are admitted with the record, so a record admitted up to a ceiling can
    /// still be mapped: without them its map would be refused by the headroom its own admission consumed. The first
    /// map takes them over ([`AllocLedger::charge_map`]); what no map takes over returns with the record.
    pub map_charge: u64,
    pub users: u32,
    pub user_pinned: bool,
    pub freed: bool,
}

/// Result of releasing the RM-object hold on a token (`free_pages` / `unlock_user_pages`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseResult {
    /// Opaque C `struct nv_rs_rmapi_alloc *` pointer (0 if token was unknown or already freed).
    pub ptr: usize,
    /// `true` iff `users` reached 0 and the caller must destroy & free `ptr`.
    pub destroy: bool,
    /// Pages of the budget the record held; 0 unless `destroy`. They stay counted until the caller returns them with
    /// [`AllocLedger::release_charge`], after the pages they paid for are pooled or freed. A page that leaves the
    /// budget before it is pooled is counted neither way, and an admission taken in that window can pass the ceiling.
    pub charge: u64,
}

/// Outcome of planning a pool trim for a fresh charge that cannot reuse pooled pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreshTrimPlan {
    /// Even an empty pool cannot admit the charge (exceeds `total_max` or `mem_max`),
    /// or `pages == 0`: caller must fail without retrying.
    CannotFit,
    /// Current pool already sits at or below the maximum size that admits the charge
    /// (e.g. a concurrent shrinker reclaimed idle pool pages): caller may run its
    /// bounded retry immediately without trimming.
    AlreadyFits,
    /// Trimming the combined pool down to the returned page count makes the charge fit.
    TrimTo(u64),
}

/// Slice-backed allocation lifecycle & budget state machine.
///
/// Storage is owned by the caller (e.g. a growable `KernelVec<Option<AllocRecord>>`
/// in kernel mode or a fixed array in host unit tests).
///
/// A token is `(sequence << 32) | (slot + 1)`: lookups by token go straight to the slot, and the
/// full-token compare there rejects a stale token whose slot was reused (issue #412). Tokens stay
/// inside the kernel (C <-> Rust) and are never 0.
///
/// Token ceiling: the sequence part is 32 bits and counts every insert in the ledger, so a stale
/// token can match a record that reuses its slot only when a multiple of 2^32 inserts lie between
/// the two inserts at that slot. Every free path except the module-exit drain (`pop_any`) runs
/// after [`AllocLedger::mark_freed_and_put`] has marked the record `freed` (`put_ptr` reaches zero
/// users only after that call has dropped the RM-object use), so a stale token is refused by
/// the `freed` check or the empty slot until the slot is reused, and by the token compare after.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocLedger {
    next_token: u64,
    total_pages: u64,
    user_pinned_pages: u64,
    /// Every slot below this index is occupied; the next free slot is at or above it.
    free_hint: usize,
    /// Pages admitted whose record does not exist yet, and the user-pinned part of them (see
    /// [`AllocLedger::reserve`]).
    reserved_pages: u64,
    reserved_user_pinned_pages: u64,
    /// Pool pages in-flight driver reservations still expect to take out of the pool. A claim is consumed as those
    /// pages leave the pool ([`AllocLedger::pool_popped`]) and released with its reservation, so a page the pool no
    /// longer holds is never counted as headroom as well.
    pool_claim: u64,
}

impl AllocLedger {
    pub const fn new() -> Self {
        Self {
            next_token: 0,
            total_pages: 0,
            user_pinned_pages: 0,
            free_hint: 0,
            reserved_pages: 0,
            reserved_user_pinned_pages: 0,
            pool_claim: 0,
        }
    }

    #[inline]
    pub const fn total_pages(&self) -> u64 {
        self.total_pages
    }

    #[inline]
    pub const fn user_pinned_pages(&self) -> u64 {
        self.user_pinned_pages
    }

    /// What the charges and reservations amount to: everything admitted, paid for or not.
    #[inline]
    const fn footprint(&self) -> u64 {
        self.total_pages.saturating_add(self.reserved_pages)
    }

    /// The driver side of the budget as it stands: every charged or reserved page that is not a pinned user page,
    /// plus the pool pages nothing has claimed. A claimed page is already inside `reserved_pages`, so counting the
    /// whole pool here would charge it twice.
    #[inline]
    const fn driver_pages(&self, pool_pages: u64) -> u64 {
        self.footprint()
            .saturating_add(self.unclaimed_pool(pool_pages))
            .saturating_sub(
                self.user_pinned_pages
                    .saturating_add(self.reserved_user_pinned_pages),
            )
    }

    /// The pool pages nothing has claimed: what is left of `pool_pages` once the in-flight driver reservations that
    /// will take theirs from it have had their share.
    #[inline]
    const fn unclaimed_pool(&self, pool_pages: u64) -> u64 {
        let claimed = if self.pool_claim > pool_pages {
            pool_pages
        } else {
            self.pool_claim
        };
        pool_pages.saturating_sub(claimed)
    }

    /// Admits `count` pages that cannot come from the page pool - pinned user pages, a page array, a DMA map - and
    /// still counts the pool beside them, because its pages are real and this request will not take any of them.
    pub const fn admits_fresh(
        &self,
        count: u64,
        user_pinned: bool,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> bool {
        if count == 0 || count > total_max {
            return false;
        }
        if !user_pinned && count > mem_max.saturating_sub(self.driver_pages(pool_pages)) {
            return false;
        }
        self.footprint()
            .saturating_add(self.unclaimed_pool(pool_pages))
            .saturating_add(count)
            <= total_max
    }

    /// Checks whether `count` pages fit within the combined ceiling (`total_max`) and, for driver pages, `mem_max`.
    ///
    /// `pool_reuse` says the pages may be taken out of the page pool (a driver allocation that allocates page by
    /// page): it is then counted against the pool pages nothing has claimed, because the pages it takes from there
    /// are already headroom and only what it needs beyond them is new. Anything else cannot use the pool and is
    /// admitted with the pool counted beside it ([`AllocLedger::admits_fresh`]).
    pub const fn can_admit(
        &self,
        count: u64,
        user_pinned: bool,
        pool_reuse: bool,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> bool {
        if count == 0 || count > total_max {
            return false;
        }
        if user_pinned || !pool_reuse {
            return self.admits_fresh(count, user_pinned, pool_pages, total_max, mem_max);
        }
        let unclaimed = self.unclaimed_pool(pool_pages);
        // What it cannot take from the pool it allocates fresh, and only that grows the driver side.
        let fresh = count.saturating_sub(unclaimed);
        if fresh > mem_max.saturating_sub(self.driver_pages(pool_pages)) {
            return false;
        }
        let effective = if unclaimed > count { unclaimed } else { count };
        self.footprint().saturating_add(effective) <= total_max
    }

    /// Admits `count` pages if the budget can take them and keeps them reserved until the record that pays for them is
    /// inserted ([`AllocLedger::insert`]) or the attempt fails ([`AllocLedger::unreserve`]).
    ///
    /// What the charge pays for - pinned user pages, an allocation's page array - is produced with the callers' lock
    /// released and can take seconds for a large range. A check that only reads the budget would let every caller in
    /// flight spend the same headroom, and their records would charge it one after another: the ceiling would be
    /// passed by the sum of the charges. Called in place of a bare `can_admit` by everything that inserts later.
    pub fn reserve(
        &mut self,
        count: u64,
        user_pinned: bool,
        pool_reuse: bool,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> bool {
        if !self.can_admit(
            count,
            user_pinned,
            pool_reuse,
            pool_pages,
            total_max,
            mem_max,
        ) {
            return false;
        }
        self.reserved_pages = self.reserved_pages.saturating_add(count);
        if user_pinned {
            self.reserved_user_pinned_pages = self.reserved_user_pinned_pages.saturating_add(count);
        } else if pool_reuse {
            // It will take these out of the pool first, but only what nobody else has claimed: two reservations must
            // not count on the same pages. The claim is given up page by page as they leave the pool
            // ([`AllocLedger::pool_popped`]) and whatever is left with the reservation.
            let unclaimed = self.unclaimed_pool(pool_pages);
            let claim = if count > unclaimed { unclaimed } else { count };
            self.pool_claim = self.pool_claim.saturating_add(claim);
        }
        true
    }

    /// Admits `pages` for the encoded addresses of a record's first per-device DMA map, beside the record whose
    /// admission is being prepared, and keeps them reserved until [`AllocLedger::insert`] takes them over or
    /// [`AllocLedger::unreserve_map`] returns them. They are fresh memory - they never come from the page pool - so
    /// the pool is counted beside them.
    pub fn reserve_map(
        &mut self,
        pages: u64,
        user_pinned: bool,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> bool {
        if pages == 0 {
            return true;
        }
        if !self.admits_fresh(pages, user_pinned, pool_pages, total_max, mem_max) {
            return false;
        }
        self.reserved_pages = self.reserved_pages.saturating_add(pages);
        if user_pinned {
            self.reserved_user_pinned_pages = self.reserved_user_pinned_pages.saturating_add(pages);
        }
        true
    }

    /// The pool size to trim to before retrying a failed admission of `count` driver pages (which may be taken
    /// out of the page pool) beside their `map_pages` of fresh DMA-map metadata, or `None` when no trim can help.
    ///
    /// The first attempt refused because the driver side of the budget sat over `mem_max`: the retained pool is the
    /// only thing left that can be reclaimed. `None` means even an empty pool cannot admit the request - the charged
    /// driver pages alone leave no room for `count` and `map_pages` under `mem_max`, or the combined footprint and
    /// pool already sit at the `total_max` ceiling - so trimming would only lose pool reuse (CodeRabbit #566 quick
    /// win). Otherwise the target is the largest pool at which both the count's driver pages and its fresh map pages
    /// fit `mem_max`, capped so the request stays under `total_max`.
    ///
    /// The count's own `mem_max` check is independent of the pool size: it takes what it needs from the pool, so its
    /// fresh part is `count - unclaimed_pool(T)`, and the unclaimed part cancels against the pool pages counted
    /// beside the driver side. The map's fresh pages are the binding `mem_max` constraint, and they shrink the pool
    /// by exactly the map's headroom.
    pub const fn pool_trim_target(
        &self,
        count: u64,
        map_pages: u64,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> Option<u64> {
        if count == 0 || map_pages == 0 {
            return None;
        }
        let user = self
            .user_pinned_pages
            .saturating_add(self.reserved_user_pinned_pages);
        // The driver side that is not pool: every charged or reserved page that is not a pinned user page, minus the
        // pool pages in-flight reservations will still take. This is what an empty pool leaves, and what the count's
        // `mem_max` check reduces to once the pool pages cancel.
        let non_pool_driver = self
            .footprint()
            .saturating_sub(user)
            .saturating_sub(self.pool_claim);
        // Quick win: even an empty pool cannot admit the request - trimming would not help, only lose reuse.
        if non_pool_driver.saturating_add(count) > mem_max
            || non_pool_driver.saturating_add(map_pages) > mem_max
            || self.footprint().saturating_add(count) > total_max
        {
            return None;
        }
        // The largest pool at which the map's fresh pages still fit `mem_max`: after the trim the driver side is
        // `non_pool_driver + unclaimed_pool(T)`, and the map needs `non_pool_driver + T + map_pages <= mem_max`.
        let for_mem = mem_max
            .saturating_sub(map_pages)
            .saturating_sub(non_pool_driver);
        // The map's `total_max` check: footprint + unclaimed_pool(T) + map_pages <= total_max, with unclaimed <= T.
        let for_total = total_max
            .saturating_sub(self.footprint())
            .saturating_sub(map_pages);
        let target = if for_mem < for_total {
            for_mem
        } else {
            for_total
        };
        if target >= pool_pages {
            // The pool is already at or under the target: trimming has nothing to offer, so there was never room
            // for the request at this pool. Refuse rather than trim to a target the pool already satisfies.
            return None;
        }
        Some(target)
    }

    /// Plans pool trimming before retrying a failed fresh charge of `pages` (which cannot come
    /// from the page pool: a fresh driver alloc, a shortfall after pool pop, a second-device DMA
    /// map, or a user-pinned / shared / external / KMS registration), distinguishing a charge that
    /// already fits after concurrent reclaim from one that cannot fit even with an empty pool.
    pub const fn fresh_trim_plan(
        &self,
        pages: u64,
        user_pinned: bool,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> FreshTrimPlan {
        if pages == 0 {
            return FreshTrimPlan::CannotFit;
        }
        let footprint = self.footprint();
        let Some(needed_total) = footprint.checked_add(pages) else {
            return FreshTrimPlan::CannotFit;
        };
        if needed_total > total_max {
            return FreshTrimPlan::CannotFit;
        }
        let slack_total = total_max - needed_total;
        let for_total = self.pool_claim.saturating_add(slack_total);
        let target = if user_pinned {
            for_total
        } else {
            let user = self
                .user_pinned_pages
                .saturating_add(self.reserved_user_pinned_pages);
            let driver_base = footprint.saturating_sub(user);
            let Some(needed_mem) = driver_base.checked_add(pages) else {
                return FreshTrimPlan::CannotFit;
            };
            if needed_mem > mem_max {
                return FreshTrimPlan::CannotFit;
            }
            let slack_mem = mem_max - needed_mem;
            let for_mem = self.pool_claim.saturating_add(slack_mem);
            if for_mem < for_total {
                for_mem
            } else {
                for_total
            }
        };
        if target >= pool_pages {
            return FreshTrimPlan::AlreadyFits;
        }
        FreshTrimPlan::TrimTo(target)
    }

    /// The pool size to trim to before retrying a failed fresh charge of `pages`, or `None` when
    /// even an empty pool cannot admit `pages` or the pool already fits.
    pub const fn pool_trim_target_fresh(
        &self,
        pages: u64,
        user_pinned: bool,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> Option<u64> {
        match self.fresh_trim_plan(pages, user_pinned, pool_pages, total_max, mem_max) {
            FreshTrimPlan::TrimTo(target) => Some(target),
            FreshTrimPlan::CannotFit | FreshTrimPlan::AlreadyFits => None,
        }
    }

    /// Returns a map reservation whose record was never inserted.
    pub fn unreserve_map(&mut self, pages: u64, user_pinned: bool) {
        self.reserved_pages = self.reserved_pages.saturating_sub(pages);
        if user_pinned {
            self.reserved_user_pinned_pages = self.reserved_user_pinned_pages.saturating_sub(pages);
        }
    }

    /// Pages left the pool: no reservation can count on taking them from there any more.
    pub fn pool_popped(&mut self, pages: u64) {
        self.pool_claim = self.pool_claim.saturating_sub(pages);
    }

    /// Returns a reservation whose attempt did not produce a record, retiring `claim_release`
    /// pages of aggregate `pool_claim` (pass `0` when per-pool claim tracking already retired
    /// this reservation's credit via [`AllocLedger::pool_popped`]).
    pub fn unreserve_with_claim(&mut self, count: u64, user_pinned: bool, claim_release: u64) {
        self.release_reservation(count, user_pinned, claim_release);
    }

    /// Returns a reservation whose attempt did not produce a record.
    pub fn unreserve(&mut self, count: u64, user_pinned: bool) {
        self.unreserve_with_claim(count, user_pinned, count);
    }

    /// Drops the charge a removed record handed back ([`AllocLedger::put_ptr`],
    /// [`AllocLedger::mark_freed_and_put`], [`AllocLedger::pop_any`]): the caller calls this once the pages the
    /// charge paid for are pooled or freed, so a page is never counted as neither charged nor pooled.
    pub fn release_charge(&mut self, charge: u64, user_pinned: bool) {
        self.account_remove(charge, user_pinned);
    }

    /// Pages admitted and reserved whose record does not exist yet. While the driver is idle only the pages failed
    /// allocations had to leak are left, normally 0; node exit reports them (`nv_rs_alloc_reg_reserved_pages`).
    pub const fn reserved_pages(&self) -> u64 {
        self.reserved_pages
    }

    /// Pool pages in-flight driver reservations still expect to take from the pool.
    pub const fn pool_claim(&self) -> u64 {
        self.pool_claim
    }

    /// Drops `count` of the reservation, on insertion (the record takes the charge over) or on failure (nothing
    /// did), retiring `claim_release` pages from `pool_claim` for non-user-pinned reservations.
    fn release_reservation(&mut self, count: u64, user_pinned: bool, claim_release: u64) {
        self.reserved_pages = self.reserved_pages.saturating_sub(count);
        if user_pinned {
            self.reserved_user_pinned_pages = self.reserved_user_pinned_pages.saturating_sub(count);
        } else if claim_release != 0 {
            self.pool_claim = self.pool_claim.saturating_sub(claim_release);
        }
    }

    /// Inserts a newly allocated record into the first free slot in `slots`, retiring
    /// `claim_release` pages of `pool_claim` (pass `0` when per-pool claim tracking already
    /// retired this reservation's credit via [`AllocLedger::pool_popped`]).
    #[allow(clippy::too_many_arguments)]
    pub fn insert_with_claim(
        &mut self,
        slots: &mut [Option<AllocRecord>],
        ptr: usize,
        count: u64,
        charge: u64,
        map_charge: u64,
        user_pinned: bool,
        claim_release: u64,
    ) -> Option<u64> {
        if ptr == 0 || count == 0 {
            return None;
        }
        // A free below the hint moves it back, so a long-lived hole pattern can rescan; a free
        // list would avoid the rescan if a profile shows it.
        let start = self.free_hint.min(slots.len());
        let free_idx = start + slots[start..].iter().position(|s| s.is_none())?;
        // Unique among live records by the slot bits; never 0 because slot + 1 >= 1.
        let token = (self.next_token << 32) | u64::from(u32::try_from(free_idx + 1).ok()?);
        self.next_token = self.next_token.wrapping_add(1);
        self.free_hint = free_idx + 1;
        slots[free_idx] = Some(AllocRecord {
            token,
            ptr,
            count,
            charge: 0,
            map_charge: 0,
            users: 1,
            user_pinned,
            freed: false,
        });
        let charge = if charge > count { count } else { charge };
        // The record pays what its admission reserved: the reservation becomes this record's charge instead of
        // staying beside it, so the budget moves by `charge` once and no longer holds the reservation. The map
        // reservation becomes part of the record's charge too, held by it for the first map that needs it.
        self.release_reservation(charge, user_pinned, claim_release);
        self.unreserve_map(map_charge, user_pinned);
        let charged = charge.saturating_add(map_charge);
        self.total_pages = self.total_pages.saturating_add(charged);
        if user_pinned {
            self.user_pinned_pages = self.user_pinned_pages.saturating_add(charged);
        }
        if let Some(rec) = slots[free_idx].as_mut() {
            // The record owes both to the budget; `map_charge` marks the part of its charge held for its first map.
            rec.charge = charged;
            rec.map_charge = map_charge;
        }
        Some(token)
    }

    /// Inserts a newly allocated record into the first free slot in `slots`.
    /// Returns `None` if `slots` has no free slot (caller should grow storage and retry)
    /// or `ptr == 0` or `count == 0`.
    /// `charge` is what the record takes from the budget; it is at most `count`, and it is what the caller reserved
    /// ([`AllocLedger::reserve`]) before producing the pages, whose reservation this record takes over. A range of
    /// one MAP_SHARED file pinned by several processes maps the same physical pages, so every registration after the
    /// first is charged only the page array it allocates, not its pages (see `nv_rs_rmapi_shared_range`).
    pub fn insert(
        &mut self,
        slots: &mut [Option<AllocRecord>],
        ptr: usize,
        count: u64,
        charge: u64,
        map_charge: u64,
        user_pinned: bool,
    ) -> Option<u64> {
        let claim_release = if charge > count { count } else { charge };
        self.insert_with_claim(
            slots,
            ptr,
            count,
            charge,
            map_charge,
            user_pinned,
            claim_release,
        )
    }

    /// The slot index a token names, if any.
    #[inline]
    fn slot_of(token: u64) -> Option<usize> {
        (token as u32 as usize).checked_sub(1)
    }

    /// Charges `pages` for the encoded addresses of the per-device DMA map of the record named by `token`: up to what the
    /// record reserved for it at admission ([`AllocRecord::map_charge`]), then a fresh admission for the rest, so a
    /// record admitted up to a ceiling can still be mapped on its first GPU. Either all of `pages` is charged and the
    /// caller owns them ([`AllocLedger::uncharge_detached`] returns them), or nothing moves and this returns `false`.
    pub fn charge_map(
        &mut self,
        slots: &mut [Option<AllocRecord>],
        token: u64,
        pages: u64,
        user_pinned: bool,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> Option<u64> {
        if pages == 0 {
            return None;
        }
        // The caller already has the allocation token under the allocation lock.
        // Check the full identity (including its generation), not just the slot.
        let rec = slots.get_mut(Self::slot_of(token)?)?.as_mut()?;
        if rec.token != token {
            return None;
        }
        let taken = pages.min(rec.map_charge);
        let rest = pages - taken;
        // Moving the record's reservation does not alter the total charge.
        // Admit the fresh part before changing either owner, so failure is a no-op.
        if rest > 0 && !self.admits_fresh(rest, user_pinned, pool_pages, total_max, mem_max) {
            return None;
        }
        rec.map_charge -= taken;
        rec.charge = rec.charge.saturating_sub(taken);
        self.charge_detached(rest, user_pinned);
        Some(taken)
    }

    /// Returns the fresh page count [`AllocLedger::charge_map`] would need beyond the record's own
    /// remaining `map_charge` reservation (0 if `token` is absent/stale or `pages == 0`).
    pub fn map_fresh_need(&self, slots: &[Option<AllocRecord>], token: u64, pages: u64) -> u64 {
        if pages == 0 {
            return 0;
        }
        let Some(Some(rec)) = Self::slot_of(token).and_then(|i| slots.get(i)) else {
            return 0;
        };
        if rec.token != token {
            return 0;
        }
        pages.saturating_sub(rec.map_charge)
    }

    /// Gives a map charge back that never reached a map - the `pages` [`AllocLedger::charge_map`] reported as taken
    /// from the record named by `token`, called when the map is not created after all. They return to that record's
    /// reservation, so a retry of its map does not have to find the headroom again; a record that is gone gives them
    /// back to the budget instead, which keeps the whole charge accounted either way.
    ///
    /// The record is named by its token and not by its address. The map outlives the critical section that created
    /// it: teardown pops it from the registry and destroys it with the budget lock released, so the record can be
    /// freed in between, a new record can take its address, and a refund matched on the address would hand this
    /// record's reservation to that one. Tokens are unique among live records ([`AllocLedger::insert`]) and are not
    /// reused in practice, so they identify the record across the window.
    pub fn return_map_charge(
        &mut self,
        slots: &mut [Option<AllocRecord>],
        token: u64,
        pages: u64,
        user_pinned: bool,
    ) {
        if pages == 0 {
            return;
        }
        if let Some(Some(rec)) = Self::slot_of(token).and_then(|i| slots.get_mut(i)) {
            if rec.token == token {
                // A freed record can still hold references and its charge.
                rec.map_charge = rec.map_charge.saturating_add(pages);
                rec.charge = rec.charge.saturating_add(pages);
                return;
            }
        }
        self.uncharge_detached(pages, user_pinned);
    }

    /// Charges `pages` on behalf of something that is not an allocation record - a shared-file extent, a record's
    /// per-device DMA map - and keeps them charged until it goes ([`AllocLedger::uncharge_detached`]): there is no
    /// record whose `charge` they could ride on. Admission is the caller's decision (`can_admit`, with no pool: the
    /// pages are new). `user_pinned` books them on the side of the budget the record they belong to is on.
    pub fn charge_detached(&mut self, pages: u64, user_pinned: bool) {
        self.total_pages = self.total_pages.saturating_add(pages);
        if user_pinned {
            self.user_pinned_pages = self.user_pinned_pages.saturating_add(pages);
        }
    }

    /// Returns a detached charge when what it paid for goes.
    pub fn uncharge_detached(&mut self, pages: u64, user_pinned: bool) {
        self.total_pages = self.total_pages.saturating_sub(pages);
        if user_pinned {
            self.user_pinned_pages = self.user_pinned_pages.saturating_sub(pages);
        }
    }

    /// Charges `pages` on behalf of a shared-file extent, which owns the charge until its last record is released
    /// ([`AllocLedger::uncharge_shared`]). The pages are pinned user pages, which never come from the pool, so this is
    /// a fresh charge and `false` when the ceiling has no room for it.
    pub fn charge_shared(
        &mut self,
        pages: u64,
        pool_pages: u64,
        total_max: u64,
        mem_max: u64,
    ) -> bool {
        if !self.admits_fresh(pages, true, pool_pages, total_max, mem_max) {
            return false;
        }
        self.charge_detached(pages, true);
        true
    }

    /// Returns a shared-file extent's charge when its last record is released.
    pub fn uncharge_shared(&mut self, pages: u64) {
        self.uncharge_detached(pages, true);
    }

    /// Looks up a live (`!freed`) allocation by `token`, returning its C pointer.
    pub fn find_live(&self, slots: &[Option<AllocRecord>], token: u64) -> usize {
        match Self::slot_of(token).and_then(|i| slots.get(i)) {
            Some(Some(rec)) if !rec.freed && rec.token == token => rec.ptr,
            _ => 0,
        }
    }

    /// Retains a file-context reference on a live (`!freed`) allocation by `token`.
    /// Returns its C pointer on success, or `0` if absent, freed, or refcount saturated.
    pub fn retain_live(&self, slots: &mut [Option<AllocRecord>], token: u64) -> usize {
        match Self::slot_of(token).and_then(|i| slots.get_mut(i)) {
            Some(Some(rec)) if !rec.freed && rec.token == token => {
                let Some(next) = rec.users.checked_add(1) else {
                    return 0;
                };
                rec.users = next;
                rec.ptr
            }
            _ => 0,
        }
    }

    /// Retains a reference on an allocation by `token` whether or not its RM object has already
    /// marked it `freed`, so unlocked per-device DMA unmap during GPU removal cannot race final
    /// record teardown while another holder still pins the allocation.
    /// Returns its C pointer on success, or `0` if absent or refcount saturated.
    pub fn retain_any(&self, slots: &mut [Option<AllocRecord>], token: u64) -> usize {
        match Self::slot_of(token).and_then(|i| slots.get_mut(i)) {
            Some(Some(rec)) if rec.token == token => {
                let Some(next) = rec.users.checked_add(1) else {
                    return 0;
                };
                rec.users = next;
                rec.ptr
            }
            _ => 0,
        }
    }

    /// Retains a use of the allocation whose C pointer is `ptr`, freed by its RM object or not, for a range of user
    /// memory pinned (class 0x71) through a user mapping of it: the pinned record keeps the allocation, and with it
    /// the pages' cache attribute and their place outside the page pool, until the record is destroyed
    /// ([`AllocLedger::put_ptr`]). The caller knows the record exists because the user mapping holds its file, whose
    /// mapping context holds a use. `false` if no record has `ptr` or its count is saturated.
    /// Linear in the record count; it runs on the pin and teardown paths, not per page.
    pub fn retain_ptr(&self, slots: &mut [Option<AllocRecord>], ptr: usize) -> bool {
        if ptr == 0 {
            return false;
        }
        for rec in slots.iter_mut().flatten() {
            if rec.ptr == ptr {
                let Some(next) = rec.users.checked_add(1) else {
                    return false;
                };
                rec.users = next;
                return true;
            }
        }
        false
    }

    /// Marks the live allocation named by `token` as `freed` and drops the RM-object
    /// reference. A second call for the same `token` is a safe no-op (`ptr = 0, destroy = false`).
    ///
    /// A destroyed record's charge comes back in [`ReleaseResult::charge`] instead of leaving the budget here: the
    /// caller returns it with [`AllocLedger::release_charge`] once the pages are pooled or freed.
    pub fn mark_freed_and_put(
        &mut self,
        slots: &mut [Option<AllocRecord>],
        token: u64,
    ) -> ReleaseResult {
        let none = ReleaseResult {
            ptr: 0,
            destroy: false,
            charge: 0,
        };
        let Some(idx) = Self::slot_of(token) else {
            return none;
        };
        let Some(slot) = slots.get_mut(idx) else {
            return none;
        };
        let Some(rec) = slot else {
            return none;
        };
        if rec.freed || rec.token != token {
            return none;
        }
        rec.freed = true;
        let ptr = rec.ptr;
        if rec.users <= 1 {
            let charge = rec.charge;
            *slot = None;
            self.free_hint = self.free_hint.min(idx);
            return ReleaseResult {
                ptr,
                destroy: true,
                charge,
            };
        }
        rec.users -= 1;
        ReleaseResult {
            ptr,
            destroy: false,
            charge: 0,
        }
    }

    /// Forgets the record of `token` without handing its pages back: pages a device may still write after its
    /// GPU went (a retired RUSD buffer) are never freed, not by their objects and not by the module-exit drain
    /// (`pop_any`). Their pages stay counted. Returns the record's C pointer (0: no such record).
    pub fn abandon(&mut self, slots: &mut [Option<AllocRecord>], token: u64) -> usize {
        let Some(idx) = Self::slot_of(token) else {
            return 0;
        };
        let Some(slot) = slots.get_mut(idx) else {
            return 0;
        };
        if !slot.as_ref().is_some_and(|rec| rec.token == token) {
            return 0;
        }
        let Some(rec) = slot.take() else {
            return 0;
        };
        self.free_hint = self.free_hint.min(idx);
        rec.ptr
    }

    /// Drops one reference for `token` without marking it `freed`. If `users` reaches 0
    /// (for example after `mark_freed_and_put` already marked `freed = true`), removes the
    /// slot and returns `destroy = true` with its C pointer and charge.
    pub fn put_token(&mut self, slots: &mut [Option<AllocRecord>], token: u64) -> ReleaseResult {
        let none = ReleaseResult {
            ptr: 0,
            destroy: false,
            charge: 0,
        };
        let Some(idx) = Self::slot_of(token) else {
            return none;
        };
        let Some(slot) = slots.get_mut(idx) else {
            return none;
        };
        let Some(rec) = slot else {
            return none;
        };
        if rec.token != token {
            return none;
        }
        let ptr = rec.ptr;
        if rec.users <= 1 {
            let charge = rec.charge;
            *slot = None;
            self.free_hint = self.free_hint.min(idx);
            return ReleaseResult {
                ptr,
                destroy: true,
                charge,
            };
        }
        rec.users -= 1;
        ReleaseResult {
            ptr,
            destroy: false,
            charge: 0,
        }
    }

    /// Drops one file-context reference for `ptr`. Returns the charge the record held ([`Some`]) iff `users`
    /// reached 0 and the caller must destroy `ptr`; the caller returns the charge with
    /// [`AllocLedger::release_charge`] once the record's pages are pooled or freed.
    pub fn put_ptr(&mut self, slots: &mut [Option<AllocRecord>], ptr: usize) -> Option<u64> {
        if ptr == 0 {
            return None;
        }
        for (idx, slot) in slots.iter_mut().enumerate() {
            let Some(rec) = slot else {
                continue;
            };
            if rec.ptr != ptr {
                continue;
            }
            if rec.users <= 1 {
                let charge = rec.charge;
                *slot = None;
                self.free_hint = self.free_hint.min(idx);
                return Some(charge);
            }
            rec.users -= 1;
            return None;
        }
        None
    }

    /// Drains one remaining record (for module exit cleanup), returning its C pointer and the charge the caller
    /// returns with [`AllocLedger::release_charge`] once its pages are gone.
    pub fn pop_any(&mut self, slots: &mut [Option<AllocRecord>]) -> Option<(usize, u64)> {
        for (idx, slot) in slots.iter_mut().enumerate() {
            if let Some(rec) = slot.take() {
                self.free_hint = self.free_hint.min(idx);
                return Some((rec.ptr, rec.charge));
            }
        }
        None
    }

    #[inline]
    fn account_remove(&mut self, count: u64, user_pinned: bool) {
        self.total_pages = self.total_pages.saturating_sub(count);
        if user_pinned {
            self.user_pinned_pages = self.user_pinned_pages.saturating_sub(count);
        }
    }
}

/// One per-GPU DMA mapping record attached to an `AllocRecord` (replaces C's
/// `struct list_head dma_maps` / `struct list_head link` in `rmapi_node.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaMapRecord {
    pub alloc_ptr: usize,
    pub gpu_id: u32,
    pub dev_ptr: usize,
    pub dm_ptr: usize,
    /// `true` when this mapping requires explicit DMA sync or SWIOTLB bounce buffering.
    ///
    /// Exclusivity invariant: a mapping with `needs_sync == true` must be the sole DMA
    /// mapping on its `alloc_ptr` (never coexisting with a coherent/direct mapping or a
    /// second bounced mapping), so CPU sync on reads cannot copy a stale bounce buffer
    /// over newer writes from another GPU.
    pub needs_sync: bool,
}

/// Failure reason returned by [`DmaMapLedger::insert_with_sync`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaMapInsertError {
    Invalid,
    Duplicate,
    /// Rejected because admitting the mapping would mix coherent and non-coherent/bounced
    /// mappings or attach multiple non-coherent/bounced mappings to the same allocation.
    Conflict,
    Full,
}

/// Pure slice-backed DMA-map registry keyed by `(alloc_ptr, gpu_id, dev_ptr)`.
///
/// The slots are an open-addressing table with linear probing, keyed by `alloc_ptr`, so the
/// maps of one allocation sit together and a find or a miss stops at the first empty slot
/// (issue #412). The caller keeps the table at most half full and moves the records with
/// [`DmaMapLedger::rehash`] when it changes the slot count.
pub struct DmaMapLedger;

impl DmaMapLedger {
    #[inline]
    fn home(len: usize, alloc_ptr: usize) -> usize {
        ((alloc_ptr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize % len
    }

    /// Slots from the home of `alloc_ptr` up to (not including) the first empty slot.
    fn probe(len: usize, alloc_ptr: usize) -> impl Iterator<Item = usize> {
        let home = if len == 0 {
            0
        } else {
            Self::home(len, alloc_ptr)
        };
        (0..len).map(move |i| (home + i) % len)
    }

    pub fn find(
        slots: &[Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
    ) -> usize {
        if alloc_ptr == 0 || dev_ptr == 0 {
            return 0;
        }
        for i in Self::probe(slots.len(), alloc_ptr) {
            let Some(rec) = slots[i] else {
                return 0;
            };
            if rec.alloc_ptr == alloc_ptr && rec.gpu_id == gpu_id && rec.dev_ptr == dev_ptr {
                return rec.dm_ptr;
            }
        }
        0
    }

    /// Removes the entry for `(alloc_ptr, gpu_id, dev_ptr)`, returning its full record so
    /// callers can maintain exact counters (e.g. active `needs_sync` count).
    pub fn remove_record(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
    ) -> Option<DmaMapRecord> {
        if alloc_ptr == 0 || dev_ptr == 0 {
            return None;
        }
        for i in Self::probe(slots.len(), alloc_ptr) {
            match slots[i] {
                None => return None,
                Some(rec)
                    if rec.alloc_ptr == alloc_ptr
                        && rec.gpu_id == gpu_id
                        && rec.dev_ptr == dev_ptr =>
                {
                    return Self::remove_at_record(slots, i);
                }
                Some(_) => {}
            }
        }
        None
    }

    /// Removes the entry for `(alloc_ptr, gpu_id, dev_ptr)`, returning the map it named: a map this call created and
    /// that mapped no page is taken out again instead of staying charged in the registry. The table is open
    /// addressing, so the slot is emptied with [`DmaMapLedger::remove_at_record`] - which moves later records of the probe
    /// run back - to keep every other record of the allocation reachable from its home.
    pub fn remove(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
    ) -> usize {
        Self::remove_record(slots, alloc_ptr, gpu_id, dev_ptr).map_or(0, |r| r.dm_ptr)
    }

    /// Returns `true` if `alloc_ptr` may admit a mapping with `needs_sync` without violating
    /// non-coherent/bounced exclusivity.
    ///
    /// When `exclude_dm_ptr != 0`, that existing record is ignored (used when checking whether
    /// an already-registered mapping may transition to `needs_sync = true`).
    pub fn can_admit(
        slots: &[Option<DmaMapRecord>],
        alloc_ptr: usize,
        exclude_dm_ptr: usize,
        needs_sync: bool,
    ) -> bool {
        if alloc_ptr == 0 {
            return false;
        }
        for i in Self::probe(slots.len(), alloc_ptr) {
            let Some(rec) = slots[i] else {
                return true;
            };
            if rec.alloc_ptr == alloc_ptr
                && rec.dm_ptr != exclude_dm_ptr
                && (needs_sync || rec.needs_sync)
            {
                return false;
            }
        }
        true
    }

    pub fn insert_with_sync(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
        dm_ptr: usize,
        needs_sync: bool,
    ) -> Result<(), DmaMapInsertError> {
        if alloc_ptr == 0 || dev_ptr == 0 || dm_ptr == 0 {
            return Err(DmaMapInsertError::Invalid);
        }
        for i in Self::probe(slots.len(), alloc_ptr) {
            match slots[i] {
                None => {
                    slots[i] = Some(DmaMapRecord {
                        alloc_ptr,
                        gpu_id,
                        dev_ptr,
                        dm_ptr,
                        needs_sync,
                    });
                    return Ok(());
                }
                Some(rec) if rec.alloc_ptr == alloc_ptr => {
                    if rec.gpu_id == gpu_id && rec.dev_ptr == dev_ptr {
                        return Err(DmaMapInsertError::Duplicate);
                    }
                    if needs_sync || rec.needs_sync {
                        return Err(DmaMapInsertError::Conflict);
                    }
                }
                Some(_) => {}
            }
        }
        Err(DmaMapInsertError::Full)
    }

    /// Marks an already-registered mapping `(alloc_ptr, gpu_id, dev_ptr)` as `needs_sync = true`,
    /// returning `Some(true)` if transitioned `false -> true`, `Some(false)` if already
    /// `needs_sync == true`, or `None` if absent or another DMA mapping is registered on
    /// `alloc_ptr` (leaving the record unchanged).
    pub fn mark_needs_sync_checked(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
    ) -> Option<bool> {
        if alloc_ptr == 0 || dev_ptr == 0 {
            return None;
        }
        let mut target: Option<usize> = None;
        for i in Self::probe(slots.len(), alloc_ptr) {
            let Some(rec) = slots[i] else {
                break;
            };
            if rec.alloc_ptr == alloc_ptr {
                if rec.gpu_id == gpu_id && rec.dev_ptr == dev_ptr {
                    target = Some(i);
                } else {
                    return None;
                }
            }
        }
        if let Some(idx) = target {
            if let Some(rec) = slots[idx].as_mut() {
                let transitioned = !rec.needs_sync;
                rec.needs_sync = true;
                return Some(transitioned);
            }
        }
        None
    }

    /// Marks an already-registered mapping `(alloc_ptr, gpu_id, dev_ptr)` as `needs_sync = true`,
    /// returning `false` if any other DMA mapping is registered on `alloc_ptr` (leaving the
    /// record unchanged).
    pub fn mark_needs_sync(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
    ) -> bool {
        Self::mark_needs_sync_checked(slots, alloc_ptr, gpu_id, dev_ptr).is_some()
    }

    /// Clears `needs_sync` on an already-registered mapping `(alloc_ptr, gpu_id, dev_ptr)`,
    /// returning `Some(true)` if transitioned `true -> false`, `Some(false)` if already
    /// `needs_sync == false`, or `None` if absent. Used to unwind a failed batch that promoted
    /// a pre-existing DMA record before failing on a later page.
    pub fn clear_needs_sync_checked(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
    ) -> Option<bool> {
        if alloc_ptr == 0 || dev_ptr == 0 {
            return None;
        }
        for i in Self::probe(slots.len(), alloc_ptr) {
            let Some(rec) = slots[i].as_mut() else {
                break;
            };
            if rec.alloc_ptr == alloc_ptr && rec.gpu_id == gpu_id && rec.dev_ptr == dev_ptr {
                let transitioned = rec.needs_sync;
                rec.needs_sync = false;
                return Some(transitioned);
            }
        }
        None
    }

    /// Returns `true` if any active DMA mapping in `slots` requires synchronization
    /// (`needs_sync == true`).
    pub fn has_any_needs_sync(slots: &[Option<DmaMapRecord>]) -> bool {
        slots.iter().flatten().any(|r| r.needs_sync)
    }

    /// Returns the active DMA-map record at table slot `idx`, if occupied.
    #[inline]
    pub fn entry_at(slots: &[Option<DmaMapRecord>], idx: usize) -> Option<DmaMapRecord> {
        slots.get(idx).copied().flatten()
    }

    pub fn insert(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
        gpu_id: u32,
        dev_ptr: usize,
        dm_ptr: usize,
    ) -> bool {
        Self::insert_with_sync(slots, alloc_ptr, gpu_id, dev_ptr, dm_ptr, false).is_ok()
    }

    /// Moves every record of `old` into the empty table `new`. `false` if `new` is too small.
    pub fn rehash(old: &[Option<DmaMapRecord>], new: &mut [Option<DmaMapRecord>]) -> bool {
        old.iter().flatten().all(|r| {
            Self::insert_with_sync(
                new,
                r.alloc_ptr,
                r.gpu_id,
                r.dev_ptr,
                r.dm_ptr,
                r.needs_sync,
            )
            .is_ok()
        })
    }

    /// Empties slot `hole`, returning its removed record, and moves later records of its probe
    /// run back so every remaining record stays reachable from its home without tombstones.
    fn remove_at_record(
        slots: &mut [Option<DmaMapRecord>],
        mut hole: usize,
    ) -> Option<DmaMapRecord> {
        let len = slots.len();
        let removed = slots[hole].take();
        let mut j = hole;
        loop {
            j = (j + 1) % len;
            let Some(rec) = slots[j] else {
                return removed;
            };
            let home = Self::home(len, rec.alloc_ptr);
            if (hole + len - home) % len < (j + len - home) % len {
                slots[hole] = slots[j].take();
                hole = j;
            }
        }
    }

    pub fn pop_for_alloc_record(
        slots: &mut [Option<DmaMapRecord>],
        alloc_ptr: usize,
    ) -> Option<DmaMapRecord> {
        if alloc_ptr == 0 {
            return None;
        }
        for i in Self::probe(slots.len(), alloc_ptr) {
            match slots[i] {
                None => return None,
                Some(rec) if rec.alloc_ptr == alloc_ptr => return Self::remove_at_record(slots, i),
                Some(_) => {}
            }
        }
        None
    }

    pub fn pop_for_alloc(slots: &mut [Option<DmaMapRecord>], alloc_ptr: usize) -> usize {
        Self::pop_for_alloc_record(slots, alloc_ptr).map_or(0, |r| r.dm_ptr)
    }

    /// Linear in the slot count; it runs only when a device goes away.
    pub fn pop_for_dev_record(
        slots: &mut [Option<DmaMapRecord>],
        dev_ptr: usize,
    ) -> Option<DmaMapRecord> {
        if dev_ptr == 0 {
            return None;
        }
        match slots
            .iter()
            .position(|s| s.is_some_and(|r| r.dev_ptr == dev_ptr))
        {
            Some(i) => Self::remove_at_record(slots, i),
            None => None,
        }
    }

    /// Linear in the slot count; it runs only when a device goes away.
    pub fn pop_for_dev(slots: &mut [Option<DmaMapRecord>], dev_ptr: usize) -> usize {
        Self::pop_for_dev_record(slots, dev_ptr).map_or(0, |r| r.dm_ptr)
    }

    #[inline]
    pub fn for_each_for_alloc(
        slots: &[Option<DmaMapRecord>],
        alloc_ptr: usize,
        mut cb: impl FnMut(usize),
    ) {
        if alloc_ptr == 0 || slots.is_empty() {
            return;
        }
        // Every matching record is in the occupied probe run beginning at
        // its home. Preserve physical slot order even when that run wraps.
        let (low, high) = slots.split_at(Self::home(slots.len(), alloc_ptr));
        let end = high.iter().position(Option::is_none);
        let mut visit = |run: &[Option<DmaMapRecord>]| {
            for rec in run.iter().flatten() {
                if rec.alloc_ptr == alloc_ptr && rec.dm_ptr != 0 {
                    cb(rec.dm_ptr);
                }
            }
        };
        if let Some(end) = end {
            visit(&high[..end]);
        } else {
            let end = low.iter().position(Option::is_none).unwrap_or(low.len());
            visit(&low[..end]);
            visit(high);
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;

    #[test]
    fn insert_charges_only_what_the_caller_asks_for() {
        // A range of one MAP_SHARED file pinned by a second process maps pages the first
        // registration already charged: the record keeps the full size, the budget moves by 0.
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        let first = ledger.insert(&mut slots, 0x1000, 16, 16, 0, true).unwrap();
        assert_eq!(ledger.total_pages(), 16);
        assert_eq!(ledger.user_pinned_pages(), 16);
        let second = ledger.insert(&mut slots, 0x2000, 16, 0, 0, true).unwrap();
        assert_ne!(first, second);
        assert_eq!(ledger.total_pages(), 16);
        assert_eq!(ledger.user_pinned_pages(), 16);
        // A charge larger than the record is clamped to the record.
        ledger.insert(&mut slots, 0x3000, 4, 400, 0, false).unwrap();
        assert_eq!(ledger.total_pages(), 20);
        // Removal returns exactly what the record took: a record riding on a shared extent's charge returns nothing.
        let zero = ledger.insert(&mut slots, 0x4000, 16, 0, 0, true).unwrap();
        assert_eq!(ledger.total_pages(), 20);
        assert_eq!(ledger.user_pinned_pages(), 16);
        assert!(ledger.mark_freed_and_put(&mut slots, zero).destroy);
        assert_eq!(ledger.total_pages(), 20);
        assert_eq!(ledger.user_pinned_pages(), 16);
    }

    /// CodeRabbit on #566: a registration riding on a live extent allocates its own page array (one pointer per page,
    /// so `count / 512` pages with 4 KiB pages), which the pin budget has to bound. The record carries that charge and
    /// returns exactly it when it is destroyed, while the extent keeps the charge of the pages themselves.
    #[test]
    fn riding_record_returns_the_page_array_it_was_charged() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        // one charged extent of 16 pages, then two registrations of the same range riding on it
        assert!(ledger.can_admit(16, true, false, 0, 100, 50));
        ledger.charge_shared(16, 0, 100, 50);
        // 16 pages of range = 128 B of page array = one page of budget (nv_rs_rmapi_page_array_pages)
        let first = ledger.insert(&mut slots, 0x1000, 16, 0, 0, true).unwrap();
        let second = ledger.insert(&mut slots, 0x2000, 16, 1, 0, true).unwrap();
        let third = ledger.insert(&mut slots, 0x3000, 16, 1, 0, true).unwrap();
        assert_eq!(ledger.total_pages(), 18);
        assert_eq!(ledger.user_pinned_pages(), 18);
        // page arrays of riding records are bounded by the same ceiling as the pages
        assert!(!ledger.can_admit(100, true, false, 0, 100, 50));
        // each record returns what it took; the extent's charge outlives all of them
        let released = ledger.mark_freed_and_put(&mut slots, second);
        assert!(released.destroy);
        // the page array is not back anywhere yet: its charge counts until the caller releases it
        assert_eq!(ledger.total_pages(), 18);
        ledger.release_charge(released.charge, true);
        assert_eq!(ledger.total_pages(), 17);
        let released = ledger.mark_freed_and_put(&mut slots, third);
        assert!(released.destroy);
        ledger.release_charge(released.charge, true);
        assert_eq!(ledger.total_pages(), 16);
        let released = ledger.mark_freed_and_put(&mut slots, first);
        assert!(released.destroy);
        ledger.release_charge(released.charge, true);
        assert_eq!(ledger.total_pages(), 16);
        ledger.uncharge_shared(16);
        assert_eq!(ledger.total_pages(), 0);
        assert_eq!(ledger.user_pinned_pages(), 0);
    }

    /// CodeRabbit on #566: a driver allocation reserves its pages before it takes them out of the page pool, so the
    /// same pages must not also count as unclaimed pool headroom - that charges them twice and refuses work the
    /// budget has room for.
    /// CodeRabbit on #566: a claim on the pool must be given up as the pages leave it. Otherwise the pages a
    /// reservation has already taken out of the pool are neither pooled nor claimed, and can be handed out twice.
    /// CodeRabbit on #566: a pool-reusing request takes its pages out of the pool, so `mem_max` must only see what it
    /// cannot take from there - otherwise a pool that has grown past `mem_max` refuses allocations that fit.
    #[test]
    fn mem_max_counts_only_what_a_reusing_request_cannot_take() {
        let mut ledger = AllocLedger::new();
        // no driver pages charged, 60,000 pooled, mem_max 65,536: a 10,000-page reusing request comes from the pool
        assert!(ledger.can_admit(10_000, false, true, 60_000, 1_000_000, 65_536));
        assert!(ledger.reserve(10_000, false, true, 60_000, 1_000_000, 65_536));
        // a contiguous one allocates every page, so it would take the driver side to 70,000 and must be refused
        assert!(!ledger.can_admit(10_000, false, false, 60_000, 1_000_000, 65_536));
        // the claimed 10,000 pages are not counted twice: the driver side is 10,000 reserved + 50,000 unclaimed, so
        // 5,536 more fresh pages fit against mem_max and 5,537 do not
        assert_eq!(ledger.pool_claim(), 10_000);
        assert!(ledger.can_admit(5_000, false, false, 60_000, 1_000_000, 65_536));
        assert!(!ledger.can_admit(6_000, false, false, 60_000, 1_000_000, 65_536));
    }

    /// CodeRabbit on #566: two in-flight reservations must not claim the same pool pages - the second claims only what
    /// the first left unclaimed.
    #[test]
    fn a_second_reservation_claims_only_unclaimed_pool_pages() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 10 pages charged, 10 pooled, ceiling 40
        ledger.insert(&mut slots, 0x1000, 10, 10, 0, false).unwrap();
        assert!(ledger.reserve(10, false, true, 10, 40, 100));
        assert_eq!(ledger.pool_claim(), 10);
        // the second reservation is admitted - it will allocate fresh pages - but claims nothing
        assert!(ledger.reserve(10, false, true, 10, 40, 100));
        assert_eq!(ledger.pool_claim(), 10);
        // the pool empties, the first reservation takes over its pages, the second finds nothing to claim
        ledger.pool_popped(10);
        assert_eq!(ledger.pool_claim(), 0);
        // 10 charged + both reservations = 30 pages, so 10 more fit and 11 do not
        assert!(ledger.can_admit(10, true, false, 0, 40, 100));
        assert!(!ledger.can_admit(11, true, false, 0, 40, 100));
        // and the stale claim did not hand the empty pool out twice
        assert_eq!(ledger.pool_claim(), 0);
    }

    #[test]
    fn a_pool_claim_is_consumed_as_the_pages_leave_the_pool() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 160 charged, 32 pooled, ceiling 224: 16 reserved (claiming 16 of the pool), then the allocation pops them
        ledger
            .insert(&mut slots, 0x1000, 160, 160, 0, true)
            .unwrap();
        assert!(ledger.reserve(16, false, true, 32, 224, 1000));
        ledger.pool_popped(16);
        // pool 16, reservation 16, nothing claimed: 160 + 16 + 16 = 192, so 32 pages fit and 33 do not
        assert!(ledger.can_admit(32, true, false, 16, 224, 1000));
        assert!(!ledger.can_admit(33, true, false, 16, 224, 1000));
        // CodeRabbit's example: a 48-page registration must be refused, the combined count would be 240
        assert!(!ledger.can_admit(48, true, false, 16, 224, 1000));
    }

    /// CodeRabbit on #566: a contiguous allocation uses the page allocator and never the pool, so it claims nothing
    /// and is admitted with its full cost.
    #[test]
    fn a_contiguous_allocation_claims_no_pool_pages() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 70 charged, 20 pooled, ceiling 100: 20 pages fit a pool-reusing allocation, 10 a contiguous one
        ledger.insert(&mut slots, 0x1000, 70, 70, 0, false).unwrap();
        assert!(ledger.can_admit(20, false, true, 20, 100, 1000));
        assert!(!ledger.can_admit(11, false, false, 20, 100, 1000));
        assert!(ledger.can_admit(10, false, false, 20, 100, 1000));
        // and it reserves no claim: a second check sees the same pool
        assert!(ledger.reserve(10, false, false, 20, 100, 1000));
        assert_eq!(ledger.pool_claim(), 0);
    }

    /// CodeRabbit on #566 (round 8): a record admitted up to a ceiling cannot pay for the arrays of its first DMA map
    /// out of headroom its own admission consumed. The array is therefore reserved with the record, and the first map
    /// takes that reservation over: a record that fills `mem_max` exactly still maps.
    #[test]
    fn a_record_admitted_up_to_the_ceiling_can_still_be_mapped() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 64 pages of driver memory and 1 page of map array fill a ceiling of 65: nothing is left over
        assert!(ledger.reserve_map(1, false, 0, 65, 65));
        assert!(ledger.reserve(64, false, false, 0, 65, 65));
        let token = ledger.insert(&mut slots, 0x1000, 64, 64, 1, false).unwrap();
        assert_eq!(ledger.total_pages(), 65);
        assert_eq!(ledger.reserved_pages(), 0);
        // the admission leaves no headroom at all
        assert!(!ledger.admits_fresh(1, false, 0, 65, 65));
        // the map's array still fits: the record already holds it
        assert!(ledger
            .charge_map(&mut slots, token, 1, false, 0, 65, 65)
            .is_some());
        // and the map now owns it: the record returns 64, the map 1
        let released = ledger.mark_freed_and_put(&mut slots, token);
        assert!(released.destroy);
        assert_eq!(released.charge, 64);
        // the record's pages count until they are pooled, so the budget is not freed before the pages are
        assert_eq!(ledger.total_pages(), 65);
        ledger.release_charge(released.charge, false);
        assert_eq!(ledger.total_pages(), 1);
        ledger.uncharge_detached(1, false);
        assert_eq!(ledger.total_pages(), 0);
    }

    /// CodeRabbit on #566 (round 8): the reservation is one per record, so the second GPU's map is charged on its own
    /// and is refused when the ceiling has no room - it is not silently exempt.
    #[test]
    fn only_the_first_map_of_a_record_rides_on_the_record() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        assert!(ledger.reserve_map(1, false, 0, 70, 70));
        assert!(ledger.reserve(64, false, false, 0, 70, 70));
        let token = ledger.insert(&mut slots, 0x1000, 64, 64, 1, false).unwrap();
        // 64 charged + 1 reserved for the map = 65, so 5 pages of headroom
        assert!(ledger
            .charge_map(&mut slots, token, 1, false, 0, 70, 70)
            .is_some());
        // a second map has no reservation left: 5 pages fit, 6 do not
        assert!(ledger
            .charge_map(&mut slots, token, 5, false, 0, 70, 70)
            .is_some());
        assert!(ledger
            .charge_map(&mut slots, token, 6, false, 0, 70, 70)
            .is_none());
        // a refused map charge moves nothing
        assert_eq!(ledger.total_pages(), 70);
        let released = ledger.mark_freed_and_put(&mut slots, token);
        assert!(released.destroy);
        assert_eq!(released.charge, 64);
        ledger.release_charge(released.charge, false);
        assert_eq!(ledger.total_pages(), 6);
    }

    /// CodeRabbit on #566 (round 8): a map charge that does not fit leaves the record its reservation, so it is not
    /// spent by a failed attempt and a later one still rides.
    #[test]
    fn a_refused_map_charge_keeps_the_records_reservation() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        assert!(ledger.reserve_map(4, false, 0, 20, 20));
        assert!(ledger.reserve(16, false, false, 0, 20, 20));
        let token = ledger.insert(&mut slots, 0x1000, 16, 16, 4, false).unwrap();
        // the first two pages come from the reservation, the two that follow do not fit
        assert_eq!(ledger.total_pages(), 20);
        assert!(ledger
            .charge_map(&mut slots, token, 6, false, 0, 20, 20)
            .is_none());
        // nothing moved: the record still holds its four pages, which the next attempt gets
        assert_eq!(ledger.total_pages(), 20);
        assert!(ledger
            .charge_map(&mut slots, token, 3, false, 0, 20, 20)
            .is_some());
        assert_eq!(ledger.total_pages(), 20);
        let released = ledger.mark_freed_and_put(&mut slots, token);
        assert!(released.destroy);
        // the record returns the 16 pages it still pays for and its unspent map page; the charged map is left
        assert_eq!(released.charge, 17);
        ledger.release_charge(released.charge, false);
        assert_eq!(ledger.total_pages(), 3);
        ledger.uncharge_detached(3, false);
        assert_eq!(ledger.total_pages(), 0);
    }

    /// CodeRabbit on #566 (round 9): a map charge the record has already given up must come back to its reservation
    /// when the map is not created after all, or a retry of its first map has to find headroom that is no longer
    /// there. The charge that was admitted fresh returns to the budget; only the record's part is handed back.
    #[test]
    fn a_failed_map_creation_returns_the_record_its_reservation() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 16 pages of driver memory and 2 pages of map array fill a ceiling of 18
        assert!(ledger.reserve_map(2, false, 0, 18, 18));
        assert!(ledger.reserve(16, false, false, 0, 18, 18));
        let token = ledger.insert(&mut slots, 0x1000, 16, 16, 2, false).unwrap();
        assert_eq!(ledger.total_pages(), 18);
        // the first map takes the whole reservation, and nothing is left over for a second one
        let taken = ledger
            .charge_map(&mut slots, token, 2, false, 0, 18, 18)
            .unwrap();
        assert_eq!(taken, 2);
        assert!(ledger
            .charge_map(&mut slots, token, 1, false, 0, 18, 18)
            .is_none());
        // the map is not created: the record gets its two pages back and can try again
        ledger.return_map_charge(&mut slots, token, taken, false);
        assert_eq!(
            ledger.charge_map(&mut slots, token, 2, false, 0, 18, 18),
            Some(2)
        );
        assert_eq!(ledger.total_pages(), 18);
        let released = ledger.mark_freed_and_put(&mut slots, token);
        assert!(released.destroy);
        ledger.release_charge(released.charge, false);
        assert_eq!(ledger.total_pages(), 2);
    }

    /// CodeRabbit on #566 (round 9): when the record is gone, the part it had reserved goes back to the budget, so a
    /// map charge is never lost by a failed creation.
    #[test]
    fn a_returned_map_charge_goes_to_the_budget_when_the_record_is_gone() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        assert!(ledger.reserve_map(2, false, 0, 20, 20));
        assert!(ledger.reserve(16, false, false, 0, 20, 20));
        let token = ledger.insert(&mut slots, 0x1000, 16, 16, 2, false).unwrap();
        let taken = ledger
            .charge_map(&mut slots, token, 2, false, 0, 20, 20)
            .unwrap();
        // the record dies first; the map still holds the two pages it took over
        let released = ledger.mark_freed_and_put(&mut slots, token);
        assert!(released.destroy);
        ledger.release_charge(released.charge, false);
        assert_eq!(ledger.total_pages(), 2);
        // and when the map is given up, its part returns to the budget rather than vanishing
        ledger.return_map_charge(&mut slots, token, taken, false);
        assert_eq!(ledger.total_pages(), 0);
    }

    /// CodeRabbit on #566 (round 10): the refund is keyed by the record's token, not by its address. Teardown pops a
    /// map from the registry and destroys it with the budget lock released, so the record can be freed in between and
    /// a new record can take its address. A refund matched on the address would hand this map's reservation to that
    /// record, and the budget would keep pages the old record no longer holds.
    #[test]
    fn a_returned_map_charge_ignores_a_record_that_reused_the_address() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        let ptr = 0x1000;
        assert!(ledger.reserve_map(2, false, 0, 40, 40));
        assert!(ledger.reserve(16, false, false, 0, 40, 40));
        let old = ledger.insert(&mut slots, ptr, 16, 16, 2, false).unwrap();
        let taken = ledger
            .charge_map(&mut slots, old, 2, false, 0, 40, 40)
            .unwrap();
        assert_eq!(taken, 2);
        // the record goes, and the next one is allocated at the same address
        let released = ledger.mark_freed_and_put(&mut slots, old);
        assert!(released.destroy);
        ledger.release_charge(released.charge, false);
        assert!(ledger.reserve_map(2, false, 0, 40, 40));
        assert!(ledger.reserve(16, false, false, 0, 40, 40));
        let new = ledger.insert(&mut slots, ptr, 16, 16, 2, false).unwrap();
        assert_ne!(new, old);
        // the old map's own two pages are still charged detached
        assert_eq!(ledger.total_pages(), 20);
        // given up now, they return to the budget: the new record at the same address is not touched
        ledger.return_map_charge(&mut slots, old, taken, false);
        assert_eq!(ledger.total_pages(), 18);
        // the new record still holds the reservation for its own first map
        assert_eq!(
            ledger.charge_map(&mut slots, new, 2, false, 0, 40, 40),
            Some(2)
        );
        assert_eq!(ledger.total_pages(), 18);
    }

    /// CodeRabbit on #566 (round 12): trimming the pool to the cap is not enough - a pool at `mem_max` with a record
    /// admitted against it leaves the driver side at `mem_max`, and the fresh page the record's map needs is refused
    /// all the same. The trim target is therefore `mem_max` minus the map charge, which is the arithmetic pinned here
    /// (nv_rs_rmapi_pool_fit_memory_max on the C side).
    #[test]
    fn a_pool_at_the_cap_leaves_no_room_for_a_records_map() {
        // 64 pages pooled against a cap of 64: the record takes its page from the pool and is admitted
        let mut at_cap = AllocLedger::new();
        assert!(at_cap.reserve(1, false, true, 64, 1000, 64));
        assert_eq!(at_cap.pool_claim(), 1);
        // its map is a fresh page, and the driver side already sits at the cap
        assert!(!at_cap.reserve_map(1, false, 64, 1000, 64));
        // one page of headroom - the target mem_max - map_pages - admits the record and its map
        let mut trimmed = AllocLedger::new();
        assert!(trimmed.reserve(1, false, true, 63, 1000, 64));
        assert!(trimmed.reserve_map(1, false, 63, 1000, 64));
    }

    /// CodeRabbit on #566 (round 12 follow-up 4814349882): the trim target must account for live driver charges,
    /// not just subtract the map pages from `mem_max`. With 20 charged driver pages, 44 pooled and `mem_max` 64, a
    /// one-page allocation claims a pooled page and its one-page map then fails (the driver side is still 64); the
    /// target `mem_max - map_pages` = 63 leaves the 44-page pool untrimmed. The ledger trims to `mem_max - map_pages
    /// - live_driver_pages` = 43, so both the record and its map fit.
    #[test]
    fn the_trim_target_leaves_room_for_live_driver_charges() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 20 charged driver pages
        ledger.insert(&mut slots, 0x1000, 20, 20, 0, false).unwrap();
        // 44 pooled against mem_max 64: the one-page allocation claims one and the map cannot fit
        assert!(!ledger.reserve_map(1, false, 44, 1000, 64));
        // the target is mem_max - map_pages(1) - live_driver_pages(20) = 43, not 63
        assert_eq!(ledger.pool_trim_target(1, 1, 44, 1000, 64), Some(43));
        // after the trim the record and its map both admit
        let mut trimmed = AllocLedger::new();
        trimmed
            .insert(&mut slots, 0x1000, 20, 20, 0, false)
            .unwrap();
        assert!(trimmed.reserve(1, false, true, 43, 1000, 64));
        assert!(trimmed.reserve_map(1, false, 43, 1000, 64));
    }

    /// CodeRabbit on #566 (quick win 4814325992): when the request cannot fit even with an empty pool - the charged
    /// driver pages alone leave no room - the pool must not be trimmed for nothing.
    #[test]
    fn no_trim_target_when_an_empty_pool_cannot_admit_the_request() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 62 charged driver pages against mem_max 64: a 3-page request cannot fit even with the pool gone
        ledger.insert(&mut slots, 0x1000, 62, 62, 0, false).unwrap();
        assert_eq!(ledger.pool_trim_target(3, 1, 40, 1000, 64), None);
        // the same request with headroom trims instead
        assert_eq!(ledger.pool_trim_target(1, 1, 40, 1000, 64), Some(1));
    }

    /// CodeRabbit on #566: the total ceiling also bounds the trim. Even when `mem_max` has room, the pool must come
    /// down so `footprint + unclaimed_pool + map_pages` stays under `total_max`.
    #[test]
    fn the_trim_target_respects_the_total_ceiling() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 90 charged, 10 pooled, total_max 100: a 5-page map needs the pool below total - footprint - map = 5
        ledger.insert(&mut slots, 0x1000, 90, 90, 0, false).unwrap();
        assert_eq!(ledger.pool_trim_target(5, 5, 10, 100, 1000), Some(5));
        // a request that overruns total_max even with the pool empty is refused
        assert_eq!(ledger.pool_trim_target(11, 5, 10, 100, 1000), None);
    }

    /// CodeRabbit on #1559 (finding 2): a second-device DMA map fails `charge_map` when live driver
    /// charges leave 32 pages of headroom under `mem_max` and one idle 32-page PAT chunk occupies it.
    /// `map_fresh_need` + `pool_trim_target_fresh` computes the trim target so reclaiming the idle
    /// PAT chunk lets the second-device DMA map succeed.
    #[test]
    fn pool_trim_target_fresh_reclaims_for_second_device_driver_dma_map() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        // Live driver record: 64 pages + 2-page map reservation (first map consumes map_charge).
        assert!(ledger.reserve(64, false, false, 0, 1000, 98));
        assert!(ledger.reserve_map(2, false, 0, 1000, 98));
        let tok = ledger.insert(&mut slots, 0x1000, 64, 64, 2, false).unwrap();
        assert_eq!(
            ledger.charge_map(&mut slots, tok, 2, false, 0, 1000, 98),
            Some(2)
        );
        // Live driver charges = 66, mem_max = 98 (32 pages of headroom), one 32-page idle PAT chunk.
        assert_eq!(
            ledger.charge_map(&mut slots, tok, 2, false, 32, 1000, 98),
            None
        );
        let fresh_need = ledger.map_fresh_need(&slots, tok, 2);
        assert_eq!(fresh_need, 2);
        assert_eq!(
            ledger.pool_trim_target_fresh(fresh_need, false, 32, 1000, 98),
            Some(30)
        );
        // After detaching the 32-page PAT chunk (pool = 0), second-device DMA map succeeds.
        assert_eq!(
            ledger.charge_map(&mut slots, tok, 2, false, 0, 1000, 98),
            Some(0)
        );
        assert_eq!(ledger.total_pages(), 68);
    }

    /// When a record still holds a partial `map_charge` (e.g., returned `sg_pages`), `map_fresh_need`
    /// reports only the unreserved remainder so trimming still runs even when full `pages` would not
    /// fit an empty pool.
    #[test]
    fn pool_trim_target_fresh_handles_partial_record_map_charge() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        // Record holds 60 pages + 4 map_charge; total driver = 64, mem_max = 70 (6 headroom).
        let tok = ledger.insert(&mut slots, 0x2000, 60, 60, 4, false).unwrap();
        // Second map needs 10 pages total (4 from record, 6 fresh); 32 pooled blocks it.
        assert_eq!(
            ledger.charge_map(&mut slots, tok, 10, false, 32, 1000, 70),
            None
        );
        let fresh_need = ledger.map_fresh_need(&slots, tok, 10);
        assert_eq!(fresh_need, 6);
        // Full 10 would be refused as unfittable, whereas exact fresh_need 6 trims to 0 and fits.
        assert_eq!(ledger.pool_trim_target_fresh(10, false, 32, 1000, 70), None);
        assert_eq!(
            ledger.pool_trim_target_fresh(fresh_need, false, 32, 1000, 70),
            Some(0)
        );
        assert_eq!(
            ledger.charge_map(&mut slots, tok, 10, false, 0, 1000, 70),
            Some(4)
        );
    }

    /// CodeRabbit on #1559 (finding 2): user-pinned charges (private/shared pin, external DMA, KMS)
    /// are bounded by `total_max`, not `mem_max`, so `pool_trim_target_fresh(..., true, ...)` must
    /// still reclaim idle pool pages even when `need > mem_max`, and refuse when even an empty pool
    /// would exceed `total_max`.
    #[test]
    fn pool_trim_target_fresh_for_user_pinned_ignores_mem_max_and_respects_total_max() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        // 40 driver pages live, 32 pooled, mem_max = 80, total_max = 200.
        ledger.insert(&mut slots, 0x3000, 40, 40, 0, false).unwrap();
        // A 150-page user-pinned request exceeds mem_max (80) and is blocked at total_max (40+32+150=222 > 200).
        assert!(!ledger.reserve(150, true, false, 32, 200, 80));
        assert_eq!(
            ledger.pool_trim_target_fresh(150, true, 32, 200, 80),
            Some(10)
        );
        // After trimming the 32-page chunk (pool = 0), 40 + 150 = 190 <= 200 succeeds.
        assert!(ledger.reserve(150, true, false, 0, 200, 80));
        ledger.unreserve(150, true);
        // A 161-page request exceeds total_max even with an empty pool -> do not trim.
        assert_eq!(ledger.pool_trim_target_fresh(161, true, 32, 200, 80), None);
    }

    /// In-flight reuse claims (`pool_claim`) remain accounted when computing fresh trim targets:
    /// trimming stops at `pool_claim + slack` rather than evicting claimed pages, and refuses when
    /// `driver_base + pages > mem_max`.
    #[test]
    fn pool_trim_target_fresh_preserves_in_flight_pool_claims() {
        let mut ledger = AllocLedger::new();
        // 64-page reuse reservation claims 64 out of 96 pooled pages; mem_max = 100, total_max = 1000.
        assert!(ledger.reserve(64, false, true, 96, 1000, 100));
        assert_eq!(ledger.pool_claim(), 64);
        // 30 fresh pages do not fit while 32 unclaimed pages sit in pool (64 + 32 + 30 = 126 > 100),
        // but trimming only 26 unclaimed pages to target = 70 lets 30 fit without evicting the claim.
        assert!(!ledger.admits_fresh(30, false, 96, 1000, 100));
        assert_eq!(
            ledger.pool_trim_target_fresh(30, false, 96, 1000, 100),
            Some(70)
        );
        assert!(ledger.admits_fresh(30, false, 70, 1000, 100));
        // 40 fresh pages cannot fit even at pool = 0 (64 + 40 = 104 > 100) -> None.
        assert_eq!(
            ledger.pool_trim_target_fresh(40, false, 96, 1000, 100),
            None
        );
    }

    /// CodeRabbit on #1559 (finding 3): when admission counted pooled PAT pages as reuse but pop
    /// returns fewer pages (worker took a dirty chunk, or clean-first pop left an oversized dirty
    /// chunk), converting the unpopped shortfall to a fresh reservation enforces `mem_max`, trims
    /// reclaimable pool chunks when possible, and cleanly unwinds on refusal with zero leaked
    /// reservations.
    #[test]
    fn shortfall_after_pool_pop_requires_fresh_reservation_before_alloc() {
        // Case A: clean-first pop took 32 of 64, leaving a 64-page dirty chunk in the pool.
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        assert!(ledger.reserve(64, false, true, 96, 1000, 98));
        assert!(ledger.reserve_map(2, false, 96, 1000, 98));
        // 32 pages popped from pool -> pool drops 96 -> 64, pool_claim drops 64 -> 32.
        ledger.pool_popped(32);
        // Shortfall = 32: release reuse reservation for 32, then try fresh reserve against pool=64.
        ledger.unreserve(32, false);
        assert_eq!(ledger.pool_claim(), 0);
        assert_eq!(ledger.reserved_pages(), 34);
        assert!(!ledger.reserve(32, false, false, 64, 1000, 98));
        // Trim target for 32 fresh pages is 98 - 34 - 32 = 32 < 64; detaching 64-page chunk leaves 0.
        assert_eq!(
            ledger.pool_trim_target_fresh(32, false, 64, 1000, 98),
            Some(32)
        );
        assert!(ledger.reserve(32, false, false, 0, 1000, 98));
        assert_eq!(ledger.reserved_pages(), 66);
        let tok = ledger.insert(&mut slots, 0x4000, 64, 64, 2, false).unwrap();
        assert_ne!(tok, 0);
        assert_eq!(ledger.reserved_pages(), 0);
        assert_eq!(ledger.total_pages(), 66);

        // Case B: worker path where fresh reservation still fails (e.g. concurrent live charge ate
        // headroom): unwinding `count - shortfall` + `map_pages` leaves zero leaked reservations.
        let mut fail_ledger = AllocLedger::new();
        assert!(fail_ledger.reserve(64, false, true, 64, 1000, 66));
        assert!(fail_ledger.reserve_map(2, false, 64, 1000, 66));
        // Pop returned 0 (worker took the dirty 64-page chunk): shortfall = 64.
        fail_ledger.unreserve(64, false);
        assert!(!fail_ledger.reserve(64, false, false, 64, 1000, 66));
        // Unwind remaining `count - shortfall` (0) + `map_pages` (2).
        fail_ledger.unreserve_map(2, false);
        assert_eq!(fail_ledger.reserved_pages(), 0);
        assert_eq!(fail_ledger.pool_claim(), 0);
    }

    /// CodeRabbit on #1559 (finding 4): when attempt-0 reuse trim drops a 64-page chunk from a
    /// 96-page pool (64 + 32) leaving 32 pooled pages, the retry falls back to fresh admission and
    /// fails the 2-page map check at `mem_max = 96`; a bounded fresh-allocation trim pass targets
    /// `96 - 66 = 30`, reclaims the remaining 32-page chunk, and lets admission succeed.
    #[test]
    fn retry_after_reuse_trim_recomputes_fresh_trim_target() {
        let mut ledger = AllocLedger::new();
        // Attempt 0: can_reuse = true with 96 pooled (64 + 32) at mem_max = 96.
        assert!(ledger.reserve(64, false, true, 96, 1000, 96));
        assert!(!ledger.reserve_map(2, false, 96, 1000, 96));
        ledger.unreserve(64, false);
        // Reuse trim target = 94; chunk detach removes 64-page chunk -> 32 pages remain pooled.
        assert_eq!(ledger.pool_trim_target(64, 2, 96, 1000, 96), Some(94));
        // Attempt 1: can_reuse = false (only 32 pooled < 64); fresh 64 fits, 2-page map fails.
        assert!(ledger.reserve(64, false, false, 32, 1000, 96));
        assert!(!ledger.reserve_map(2, false, 32, 1000, 96));
        ledger.unreserve(64, false);
        // Fresh trim recomputes target for 64 + 2 = 66 fresh pages -> target = 30 < 32.
        assert_eq!(
            ledger.pool_trim_target_fresh(66, false, 32, 1000, 96),
            Some(30)
        );
        // Detaching the remaining 32-page chunk leaves 0 pooled -> attempt 2 succeeds.
        assert!(ledger.reserve(64, false, false, 0, 1000, 96));
        assert!(ledger.reserve_map(2, false, 0, 1000, 96));
    }

    /// CodeRabbit on #566 (round 10): a record leaves the registry before its pages are back in the pool, so its
    /// charge stays counted until the caller releases it after pooling. Counting the page as neither charged nor
    /// pooled would let an admission pass the ceiling; counting it both ways until it lands can only refuse work the
    /// budget has room for, which is the safe side.
    #[test]
    fn a_removed_record_keeps_its_charge_until_its_pages_are_pooled() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 224 pages charged against a ceiling of 224: nothing more is admitted
        let token = ledger
            .insert(&mut slots, 0x1000, 224, 224, 0, false)
            .unwrap();
        assert!(!ledger.can_admit(1, true, false, 0, 224, 1000));
        // the record is removed and its pages are on their way into the pool: the charge still counts, so the
        // admission a snapshot of the empty pool would allow is refused
        let released = ledger.mark_freed_and_put(&mut slots, token);
        assert!(released.destroy);
        assert_eq!(released.charge, 224);
        assert_eq!(ledger.total_pages(), 224);
        assert!(!ledger.can_admit(1, true, false, 32, 224, 1000));
        // once the pages are pooled and the charge released, the pool is the headroom they left
        ledger.release_charge(released.charge, false);
        assert_eq!(ledger.total_pages(), 0);
        assert!(ledger.can_admit(32, true, false, 32, 224, 1000));
    }

    /// CodeRabbit on #566 (round 9): the pool and the claim an in-flight reservation holds on it must move together.
    /// The C side calls `pool_popped` in the same critical section as the pop for that reason: a snapshot of the
    /// smaller pool with the larger claim understates the budget by the page in flight, and an admission taken on it
    /// can put the footprint over the ceiling. This pins the arithmetic of both the consistent and the stale state.
    #[test]
    fn the_pool_and_the_claim_a_reservation_holds_move_together() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 160 charged, 32 pooled, ceiling 224; a 16-page pool-reusing reservation claims 16
        ledger
            .insert(&mut slots, 0x1000, 160, 160, 0, true)
            .unwrap();
        assert!(ledger.reserve(16, false, true, 32, 224, 1000));
        assert_eq!(ledger.pool_claim(), 16);
        // the pool and the claim move together: 31 pooled, 15 claimed, so 160 + 16 + 16 = 192 and 32 pages fit
        ledger.pool_popped(1);
        assert_eq!(ledger.pool_claim(), 15);
        assert!(ledger.can_admit(32, true, false, 31, 224, 1000));
        assert!(!ledger.can_admit(33, true, false, 31, 224, 1000));
        // the stale pair - 31 pooled, 16 still claimed - is what the atomic pop prevents: it admits one page too
        // many, because it counts the page that left the pool as neither pooled nor the reservation's
        let mut stale = AllocLedger::new();
        let mut stale_slots = [None; 2];
        stale
            .insert(&mut stale_slots, 0x1000, 160, 160, 0, true)
            .unwrap();
        assert!(stale.reserve(16, false, true, 32, 224, 1000));
        assert!(stale.can_admit(33, true, false, 31, 224, 1000));
    }

    #[test]
    fn fresh_trim_plan_distinguishes_already_fits_from_cannot_fit() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        ledger.insert(&mut slots, 0x1000, 68, 68, 0, false).unwrap();
        // With 32 idle PAT pages pooled and total_max=100, a 2-page private pin cannot fit yet.
        assert_eq!(
            ledger.fresh_trim_plan(2, true, 32, 100, 100),
            FreshTrimPlan::TrimTo(30)
        );
        // If a concurrent shrinker frees the 32 idle PAT pages before the trim helper runs,
        // the charge already fits and the caller must still run its bounded retry.
        assert_eq!(
            ledger.fresh_trim_plan(2, true, 0, 100, 100),
            FreshTrimPlan::AlreadyFits
        );
        // Even with an empty pool, 33 pages exceeds total_max=100 -> CannotFit (no retry).
        assert_eq!(
            ledger.fresh_trim_plan(33, true, 0, 100, 100),
            FreshTrimPlan::CannotFit
        );
        assert_eq!(
            ledger.fresh_trim_plan(0, true, 0, 100, 100),
            FreshTrimPlan::CannotFit
        );
    }

    #[test]
    fn unreserve_and_insert_with_claim_zero_preserve_sibling_pool_claim() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        // PAT alloc reserves 32 pooled pages and WB alloc reserves 32 pooled pages (pool = 64).
        assert!(ledger.reserve(32, false, true, 64, 1000, 100));
        assert!(ledger.reserve(32, false, true, 64, 1000, 100));
        assert_eq!(ledger.pool_claim(), 64);

        // Shrinker detaches the 32 PAT pages: per-pool tracker retires PAT's 32-page credit once.
        ledger.pool_popped(32);
        assert_eq!(ledger.pool_claim(), 32);

        // PAT alloc resumes with a 32-page shortfall and converts it with claim_release=0:
        // WB's 32-page claim must stay intact.
        ledger.unreserve_with_claim(32, false, 0);
        assert_eq!(ledger.pool_claim(), 32);
        assert_eq!(ledger.reserved_pages(), 32);

        // A concurrent fresh driver alloc reserves and inserts with claim_release=0:
        // WB's 32-page claim still stays intact.
        assert!(ledger.reserve(10, false, false, 32, 1000, 100));
        assert!(ledger
            .insert_with_claim(&mut slots, 0x2000, 10, 10, 0, false, 0)
            .is_some());
        assert_eq!(ledger.pool_claim(), 32);

        // WB alloc pops its 32 pages and inserts with claim_release=0 -> claim reaches 0 cleanly.
        ledger.pool_popped(32);
        assert!(ledger
            .insert_with_claim(&mut slots, 0x3000, 32, 32, 0, false, 0)
            .is_some());
        assert_eq!(ledger.pool_claim(), 0);
        assert_eq!(ledger.reserved_pages(), 0);
    }

    /// CodeRabbit on #566 (round 8): a map this call created and mapped no page for is taken out of the registry
    /// again, and one that carries entries stays.
    #[test]
    fn an_empty_map_can_be_removed_again() {
        let mut slots = [None; 4];
        assert!(DmaMapLedger::insert(&mut slots, 0x1000, 0, 0x2000, 0x3000));
        assert!(DmaMapLedger::insert(&mut slots, 0x1000, 1, 0x4000, 0x5000));
        // the other GPU's map is not touched
        assert_eq!(DmaMapLedger::remove(&mut slots, 0x1000, 0, 0x2000), 0x3000);
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 0, 0x2000), 0);
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 1, 0x4000), 0x5000);
        // a second removal of the same entry finds nothing
        assert_eq!(DmaMapLedger::remove(&mut slots, 0x1000, 0, 0x2000), 0);
    }

    /// CodeRabbit on #566: a DMA map's arrays are fresh memory - they never come from the pool - so the pool is
    /// counted beside them and the combined usage cannot pass the ceiling.
    #[test]
    fn fresh_metadata_counts_the_pool() {
        let ledger = {
            let mut l = AllocLedger::new();
            let mut slots = [None; 2];
            l.insert(&mut slots, 0x1000, 90, 90, 0, true).unwrap();
            l
        };
        // 90 charged, 10 pooled, ceiling 100: one page of metadata would make 101
        assert!(!ledger.can_admit(1, true, false, 10, 100, 50));
        assert!(!ledger.admits_fresh(1, true, 10, 100, 50));
        // with 9 pooled it still fits
        assert!(ledger.can_admit(1, true, false, 9, 100, 50));
    }

    #[test]
    fn a_driver_reservation_claims_the_pool_pages_it_will_take() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        // 160 pages charged, 32 pooled, ceiling 224
        ledger
            .insert(&mut slots, 0x1000, 160, 160, 0, true)
            .unwrap();
        assert!(ledger.reserve(16, false, true, 32, 224, 1000));
        // the 16 reserved pages are counted once: 32 more pages still fit, as they would after the allocation
        assert!(ledger.can_admit(32, true, false, 32, 224, 1000));
        assert!(!ledger.can_admit(33, true, false, 32, 224, 1000));
        // once the reservation is gone the whole pool is headroom again
        ledger.unreserve(16, false);
        assert!(ledger.can_admit(32, true, false, 32, 224, 1000));
        assert!(!ledger.can_admit(33, true, false, 32, 224, 1000));
        // a reservation bigger than the pool claims the pool and no more
        assert!(ledger.reserve(64, false, true, 32, 224, 1000));
        assert_eq!(ledger.reserved_pages(), 64);
    }

    /// CodeRabbit on #566: admission and insertion are not one lock hold - the pages are pinned in between - so a
    /// charge that is only checked is spent twice by two callers in flight. A reservation holds it from the admission
    /// until the record takes it over, and is returned when the attempt fails.
    #[test]
    fn a_reservation_holds_the_budget_until_the_record_takes_it_over() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        // 60 of 100 pages admitted and reserved: a second caller can no longer have 60
        assert!(ledger.reserve(60, true, false, 0, 100, 50));
        assert!(!ledger.can_admit(60, true, false, 0, 100, 50));
        assert!(ledger.can_admit(40, true, false, 0, 100, 50));
        assert_eq!(ledger.total_pages(), 0);
        assert_eq!(ledger.reserved_pages(), 60);
        // the record takes the reservation over: charged once, not twice, and nothing stays reserved
        ledger.insert(&mut slots, 0x1000, 60, 60, 0, true).unwrap();
        assert_eq!(ledger.total_pages(), 60);
        assert_eq!(ledger.user_pinned_pages(), 60);
        assert_eq!(ledger.reserved_pages(), 0);
        assert!(!ledger.can_admit(41, true, false, 0, 100, 50));
        // an attempt that fails returns its reservation
        assert!(ledger.reserve(40, true, false, 0, 100, 50));
        assert!(!ledger.can_admit(1, true, false, 0, 100, 50));
        ledger.unreserve(40, true);
        assert_eq!(ledger.reserved_pages(), 0);
        assert!(ledger.can_admit(40, true, false, 0, 100, 50));
        // the driver-side budget counts reservations too
        let mut driver = AllocLedger::new();
        assert!(driver.reserve(30, false, true, 0, 100, 50));
        assert!(!driver.can_admit(21, false, true, 0, 100, 50));
        driver.unreserve(30, false);
        assert!(driver.can_admit(21, false, true, 0, 100, 50));
    }

    #[test]
    fn shared_extent_charge_outlives_its_records() {
        // The extent owns the charge and the records covering it carry none, so releasing them out of order never
        // credits budget for pages that are still pinned elsewhere.
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        assert!(ledger.can_admit(16, true, false, 0, 100, 50));
        ledger.charge_shared(16, 0, 100, 50);
        assert_eq!(ledger.total_pages(), 16);
        assert_eq!(ledger.user_pinned_pages(), 16);
        let a = ledger.insert(&mut slots, 0x1000, 16, 0, 0, true).unwrap();
        let b = ledger.insert(&mut slots, 0x2000, 16, 0, 0, true).unwrap();
        assert_ne!(a, b);
        assert_eq!(ledger.total_pages(), 16);
        assert!(ledger.mark_freed_and_put(&mut slots, a).destroy);
        assert_eq!(ledger.total_pages(), 16);
        assert!(ledger.put_ptr(&mut slots, 0x2000).is_some());
        assert_eq!(ledger.total_pages(), 16);
        ledger.uncharge_shared(16);
        assert_eq!(ledger.total_pages(), 0);
        assert_eq!(ledger.user_pinned_pages(), 0);
    }

    #[test]
    fn lifecycle_double_free_and_file_ref_retention() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 8];

        // 1. Insert user-pinned allocation (class 0x71): token=1, users=1.
        assert!(ledger.can_admit(16, true, false, 0, 100, 50));
        let tok = ledger.insert(&mut slots, 0x1000, 16, 16, 0, true).unwrap();
        assert_eq!(tok, 1);
        assert_eq!(ledger.total_pages(), 16);
        assert_eq!(ledger.user_pinned_pages(), 16);
        assert_eq!(ledger.find_live(&slots, tok), 0x1000);

        // 2. File context retains a second reference (users=2).
        assert_eq!(ledger.retain_live(&mut slots, tok), 0x1000);

        // 3. RM object frees the token: hidden from find_live, NOT destroyed yet (users=1).
        assert_eq!(
            ledger.mark_freed_and_put(&mut slots, tok),
            ReleaseResult {
                ptr: 0x1000,
                destroy: false,
                charge: 0
            }
        );
        assert_eq!(ledger.find_live(&slots, tok), 0);
        assert_eq!(ledger.retain_live(&mut slots, tok), 0);
        assert_eq!(ledger.total_pages(), 16);

        // 4. Double free of same token is a safe no-op (never double-unlinks / LIST_POISON).
        assert_eq!(
            ledger.mark_freed_and_put(&mut slots, tok),
            ReleaseResult {
                ptr: 0,
                destroy: false,
                charge: 0
            }
        );

        // 5. File context closes: users hits 0 -> destroy, and the charge comes back for the caller to release.
        let charge = ledger
            .put_ptr(&mut slots, 0x1000)
            .expect("the last reference destroys the record");
        // second put_ptr is a safe no-op
        assert!(ledger.put_ptr(&mut slots, 0x1000).is_none());
        // The pages are not pooled or freed yet: the charge still counts, so no admission can spend them.
        assert_eq!(ledger.total_pages(), 16);
        ledger.release_charge(charge, true);
        assert_eq!(ledger.total_pages(), 0);
        assert_eq!(ledger.user_pinned_pages(), 0);
    }

    #[test]
    fn retain_any_keeps_freed_but_retained_record_alive_until_last_put() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];

        // 1. Live allocation with RM ref (users=1) plus a file-mapping ref (users=2).
        let tok = ledger.insert(&mut slots, 0x2000, 8, 8, 0, false).unwrap();
        assert_eq!(ledger.retain_live(&mut slots, tok), 0x2000);

        // 2. RM object frees the token: record is now freed=true, users=1.
        assert_eq!(
            ledger.mark_freed_and_put(&mut slots, tok),
            ReleaseResult {
                ptr: 0x2000,
                destroy: false,
                charge: 0,
            }
        );
        assert_eq!(ledger.find_live(&slots, tok), 0);
        assert_eq!(ledger.retain_live(&mut slots, tok), 0);

        // 3. GPU-removal DMA unmap retains the freed-but-retained record via `retain_any` (users=2).
        assert_eq!(ledger.retain_any(&mut slots, tok), 0x2000);

        // 4. File mapping closes concurrently: `put_ptr` drops users 2 -> 1 and must NOT destroy!
        assert!(ledger.put_ptr(&mut slots, 0x2000).is_none());
        assert_eq!(ledger.total_pages(), 8);

        // 5. Refcount saturation is rejected safely without wrapping.
        slots[0].as_mut().unwrap().users = u32::MAX;
        assert_eq!(ledger.retain_any(&mut slots, tok), 0);
        slots[0].as_mut().unwrap().users = 1;

        // 6. Unlocked DMA unmap finishes and releases its ref: users 1 -> 0 destroys the record.
        let charge = ledger
            .put_ptr(&mut slots, 0x2000)
            .expect("last reference must destroy the freed record");
        assert_eq!(charge, 8);
        assert_eq!(ledger.retain_any(&mut slots, tok), 0);
        ledger.release_charge(charge, false);
        assert_eq!(ledger.total_pages(), 0);
    }

    /// CodeRabbit on #388: a range pinned (class 0x71) through a user mapping of an allocation holds a use of it, so
    /// releasing the allocation's RM object and then its mapping file does not destroy it (restore write-back, pool or
    /// free its pages) while the pinned record still maps and pins them. It goes when the pinned record does.
    #[test]
    fn pinned_record_keeps_the_allocation_it_was_pinned_through() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];
        let (source, pinned) = (0x1000, 0x2000);

        // class 0x3e allocation (RM object), mapped through a file context
        let source_token = ledger.insert(&mut slots, source, 16, 16, 0, false).unwrap();
        assert_eq!(ledger.retain_live(&mut slots, source_token), source);
        // class 0x71 record pinned through that mapping: it holds the allocation
        let pinned_token = ledger.insert(&mut slots, pinned, 16, 16, 0, true).unwrap();
        assert!(ledger.retain_ptr(&mut slots, source));

        // RM object freed, then the mapping's file released: the allocation stays
        assert!(!ledger.mark_freed_and_put(&mut slots, source_token).destroy);
        assert!(ledger.put_ptr(&mut slots, source).is_none());
        assert_eq!(ledger.total_pages(), 32);
        assert_eq!(ledger.find_live(&slots, source_token), 0);

        // the pinned record goes (unpin first), then it drops its use: the allocation is destroyed now
        let released = ledger.mark_freed_and_put(&mut slots, pinned_token);
        assert_eq!(
            released,
            ReleaseResult {
                ptr: pinned,
                destroy: true,
                charge: 16
            }
        );
        let source_charge = ledger
            .put_ptr(&mut slots, source)
            .expect("both records are destroyed");
        // Both charges stay counted until the caller has pooled or freed the pages they paid for.
        assert_eq!(ledger.total_pages(), 32);
        ledger.release_charge(released.charge, true);
        ledger.release_charge(source_charge, false);
        assert_eq!(ledger.total_pages(), 0);
        assert_eq!(ledger.user_pinned_pages(), 0);
    }

    #[test]
    fn retain_ptr_needs_a_record_and_a_free_count() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        assert!(!ledger.retain_ptr(&mut slots, 0));
        assert!(!ledger.retain_ptr(&mut slots, 0x1000));
        ledger.insert(&mut slots, 0x1000, 1, 1, 0, false).unwrap();
        if let Some(rec) = slots.iter_mut().flatten().next() {
            rec.users = u32::MAX;
        }
        assert!(!ledger.retain_ptr(&mut slots, 0x1000));
        assert_eq!(
            slots.iter().flatten().next().map(|rec| rec.users),
            Some(u32::MAX)
        );
    }

    #[test]
    fn concurrent_unlocked_release_window_preserves_production_alloc_lifetime() {
        extern crate std;
        use std::boxed::Box;
        use std::cell::Cell;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier, Mutex};

        const LIVE_SENTINEL: u64 = 0xA110_5AFE_1234_5678;

        std::thread_local! {
            static RM_LOCK_HELD: Cell<bool> = const { Cell::new(false) };
        }

        struct AllocBacking {
            sentinel: AtomicU64,
            drops: Arc<AtomicUsize>,
            drops_while_rm_held: Arc<AtomicUsize>,
        }

        impl Drop for AllocBacking {
            fn drop(&mut self) {
                assert_eq!(self.sentinel.load(Ordering::Acquire), LIVE_SENTINEL);
                if RM_LOCK_HELD.with(Cell::get) {
                    self.drops_while_rm_held.fetch_add(1, Ordering::Relaxed);
                }
                self.drops.fetch_add(1, Ordering::AcqRel);
            }
        }

        struct SharedState {
            ledger: AllocLedger,
            slots: [Option<AllocRecord>; 4],
            file_maps: [Option<FileMappingRecord>; 4],
        }

        let put_ptr_and_destroy = |alloc_lock: &Mutex<SharedState>,
                                   storage: &Mutex<Option<Box<AllocBacking>>>,
                                   ptr: usize| {
            let charge = {
                let mut st = alloc_lock.lock().unwrap();
                let SharedState { ledger, slots, .. } = &mut *st;
                ledger.put_ptr(slots, ptr)
            };
            if let Some(charge) = charge {
                // Actually drop the heap-allocated backing outside `alloc_lock` and `rm_lock`.
                let backing = storage
                    .lock()
                    .unwrap()
                    .take()
                    .expect("backing must still exist on final put_ptr");
                drop(backing);
                let mut st = alloc_lock.lock().unwrap();
                st.ledger.release_charge(charge, false);
            }
        };

        let run_case = |mode: u8| {
            let drops = Arc::new(AtomicUsize::new(0));
            let drops_while_rm_held = Arc::new(AtomicUsize::new(0));
            let storage = Mutex::new(Some(Box::new(AllocBacking {
                sentinel: AtomicU64::new(LIVE_SENTINEL),
                drops: Arc::clone(&drops),
                drops_while_rm_held: Arc::clone(&drops_while_rm_held),
            })));
            let ptr = 0x1000_0000usize + (mode as usize) * 0x1000;

            let rm_lock = Mutex::new(());
            let alloc_lock = Mutex::new(SharedState {
                ledger: AllocLedger::new(),
                slots: [None; 4],
                file_maps: [None; 4],
            });
            let owner = 0x55AA_0001u64;
            let token = {
                let mut st = alloc_lock.lock().unwrap();
                let SharedState {
                    ledger,
                    slots,
                    file_maps,
                } = &mut *st;
                let tok = ledger.insert(slots, ptr, 16, 16, 0, false).unwrap();
                // Attach file mapping context (taking a 2nd ref via production `retain_live`).
                assert_eq!(ledger.retain_live(slots, tok), ptr);
                FileMappingLedger::insert_alloc(file_maps, owner, ptr, 0, 0, 0, 0x1000).unwrap();
                if mode == 2 {
                    // Already freed by RM object before file release: file map holds the last ref.
                    let rel = ledger.mark_freed_and_put(slots, tok);
                    assert_eq!(rel.ptr, ptr);
                    assert!(!rel.destroy);
                }
                tok
            };

            let bar = Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    bar.wait();
                    let _rm = rm_lock.lock().unwrap();
                    RM_LOCK_HELD.with(|c| c.set(true));
                    let (rm_destroyed_charge, got_by_token, got_any, got_ptr) = {
                        let mut st = alloc_lock.lock().unwrap();
                        let SharedState { ledger, slots, .. } = &mut *st;
                        let mut rm_charge = None;
                        if mode == 1 {
                            let rel = ledger.mark_freed_and_put(slots, token);
                            assert_eq!(rel.ptr, ptr);
                            if rel.destroy {
                                rm_charge = Some(rel.charge);
                            }
                        }
                        let by_tok = ledger.retain_live(slots, token);
                        let by_any = ledger.retain_any(slots, token);
                        let by_ptr = ledger.retain_ptr(slots, ptr);
                        (rm_charge, by_tok, by_any, by_ptr)
                    };
                    RM_LOCK_HELD.with(|c| c.set(false));
                    drop(_rm);

                    if let Some(charge) = rm_destroyed_charge {
                        // Releaser's `put_ptr` beat peer's `mark_freed_and_put`; slot was removed
                        // under `alloc_lock`, so all three retains must have been refused.
                        assert_eq!(got_by_token, 0);
                        assert_eq!(got_any, 0);
                        assert!(!got_ptr);
                        let backing = storage
                            .lock()
                            .unwrap()
                            .take()
                            .expect("backing must still exist on final mark_freed_and_put");
                        drop(backing);
                        alloc_lock
                            .lock()
                            .unwrap()
                            .ledger
                            .release_charge(charge, false);
                        return;
                    }

                    if mode == 1 || mode == 2 {
                        // Production `retain_live` MUST reject a freed record even before last put_ptr.
                        assert_eq!(got_by_token, 0);
                    } else {
                        assert_eq!(got_by_token, ptr);
                    }
                    // Every retained handle must observe live heap backing until dropped.
                    for retained in [got_by_token != 0, got_any != 0, got_ptr] {
                        if retained {
                            {
                                let guard = storage.lock().unwrap();
                                let backing = guard
                                    .as_ref()
                                    .expect("heap backing freed while peer held a reference");
                                assert_eq!(backing.sentinel.load(Ordering::Acquire), LIVE_SENTINEL);
                            }
                            assert_eq!(drops.load(Ordering::Acquire), 0);
                            put_ptr_and_destroy(&alloc_lock, &storage, ptr);
                        }
                    }
                });

                // Releaser matches `nv_rs_rmapi_release`: detach map under rm_lock -> alloc_lock,
                // release both locks, then drop reference via `put_ptr` outside `rm_lock`.
                let removed = {
                    let _rm = rm_lock.lock().unwrap();
                    RM_LOCK_HELD.with(|c| c.set(true));
                    let rec = {
                        let mut st = alloc_lock.lock().unwrap();
                        FileMappingLedger::remove(&mut st.file_maps, owner)
                    };
                    RM_LOCK_HELD.with(|c| c.set(false));
                    rec
                };
                let removed = removed.expect("file map record present");
                assert_eq!(removed.alloc_ptr, ptr);

                bar.wait();
                put_ptr_and_destroy(&alloc_lock, &storage, removed.alloc_ptr);
            });

            if mode == 0 {
                // RM-object hold still keeps the allocation live until RM releases its ref.
                assert_eq!(drops.load(Ordering::Acquire), 0);
                let rel = {
                    let mut st = alloc_lock.lock().unwrap();
                    let SharedState { ledger, slots, .. } = &mut *st;
                    ledger.mark_freed_and_put(slots, token)
                };
                assert!(rel.destroy);
                drop(
                    storage
                        .lock()
                        .unwrap()
                        .take()
                        .expect("backing must still exist on final mark_freed_and_put"),
                );
                alloc_lock
                    .lock()
                    .unwrap()
                    .ledger
                    .release_charge(rel.charge, false);
            }

            // Once last ref is dropped, every production retain API must refuse the stale token/ptr.
            {
                let mut st = alloc_lock.lock().unwrap();
                let SharedState { ledger, slots, .. } = &mut *st;
                assert_eq!(ledger.retain_live(slots, token), 0);
                assert_eq!(ledger.retain_any(slots, token), 0);
                assert!(!ledger.retain_ptr(slots, ptr));
                assert_eq!(ledger.total_pages(), 0);
            }
            assert!(storage.lock().unwrap().is_none());
            assert_eq!(drops.load(Ordering::Acquire), 1);
            assert_eq!(drops_while_rm_held.load(Ordering::Acquire), 0);
        };

        for _ in 0..100 {
            run_case(0);
            run_case(1);
            run_case(2);
        }
    }

    #[test]
    fn budget_and_drain_enforce_limits() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 4];

        // Driver allocation respects both mem_max and total_max.
        assert!(ledger.can_admit(40, false, true, 10, 100, 50));
        assert!(!ledger.can_admit(51, false, true, 0, 100, 50));
        let t1 = ledger.insert(&mut slots, 0x2000, 40, 40, 0, false).unwrap();
        assert_eq!(ledger.total_pages(), 40);
        assert_eq!(ledger.user_pinned_pages(), 0);

        // User-pinned allocation bypasses mem_max (50) while staying under total_max (100).
        assert!(ledger.can_admit(55, true, false, 5, 100, 50));
        assert!(!ledger.can_admit(56, true, false, 5, 100, 50));
        let t2 = ledger.insert(&mut slots, 0x3000, 55, 55, 0, true).unwrap();
        assert_ne!(t1, t2);
        assert_eq!(ledger.total_pages(), 95);
        assert_eq!(ledger.user_pinned_pages(), 55);

        // Module-exit drain pops every remaining record cleanly.
        assert_eq!(ledger.pop_any(&mut slots), Some((0x2000, 40)));
        assert_eq!(ledger.pop_any(&mut slots), Some((0x3000, 55)));
        assert_eq!(ledger.pop_any(&mut slots), None);
        // Each drained record hands its charge back instead of dropping it; the caller frees the pages, then releases.
        assert_eq!(ledger.total_pages(), 95);
        ledger.release_charge(40, false);
        ledger.release_charge(55, true);
        assert_eq!(ledger.total_pages(), 0);
        assert_eq!(ledger.user_pinned_pages(), 0);
    }

    #[test]
    fn dma_map_ledger_tracks_per_alloc_and_hot_unplug_dev_teardown() {
        let mut slots = [None; 8];
        assert!(DmaMapLedger::insert(&mut slots, 0x1000, 1, 0xd1, 0xa1));
        assert!(DmaMapLedger::insert(&mut slots, 0x1000, 2, 0xd2, 0xa2));
        assert!(DmaMapLedger::insert(&mut slots, 0x2000, 1, 0xd1, 0xb1));
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 1, 0xd1), 0xa1);
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 2, 0xd2), 0xa2);

        // Hot-unplug of device 0xd1 drains both allocations' maps for 0xd1 without touching 0xd2.
        // The order is the table's; the caller drains until 0.
        let mut popped = [
            DmaMapLedger::pop_for_dev(&mut slots, 0xd1),
            DmaMapLedger::pop_for_dev(&mut slots, 0xd1),
        ];
        popped.sort_unstable();
        assert_eq!(popped, [0xa1, 0xb1]);
        assert_eq!(DmaMapLedger::pop_for_dev(&mut slots, 0xd1), 0);
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 1, 0xd1), 0);
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 2, 0xd2), 0xa2);

        // Allocation destroy drains remaining map for 0x1000 (0xd2).
        assert_eq!(DmaMapLedger::pop_for_alloc(&mut slots, 0x1000), 0xa2);
        assert_eq!(DmaMapLedger::pop_for_alloc(&mut slots, 0x1000), 0);
    }

    #[test]
    fn file_mapping_ledger_enforces_one_shot_publish_and_clean_release() {
        let mut slots = [None; 4];
        assert!(FileMappingLedger::insert_alloc(&mut slots, 0x10, 0xaa00, 3, 1, 0, 0x1000).is_ok());
        // Second publish on same file owner is rejected as already-in-use (Err(true)).
        assert_eq!(
            FileMappingLedger::insert_io(&mut slots, 0x10, 0xf000, 0x1000, 3, 2),
            Err(true)
        );
        let rec = FileMappingLedger::get(&slots, 0x10).unwrap();
        assert!(!rec.is_io);
        assert_eq!(rec.alloc_ptr, 0xaa00);
        assert_eq!(rec.page_index, 3);
        assert_eq!(rec.io_bytes, 0x1000);

        // IO mapping on a different file owner succeeds.
        assert!(FileMappingLedger::insert_io(&mut slots, 0x20, 0xe000_0000, 0x2000, 2, 6).is_ok());
        let io = FileMappingLedger::get(&slots, 0x20).unwrap();
        assert!(io.is_io);
        assert_eq!(io.io_phys, 0xe000_0000);
        assert_eq!(io.io_bytes, 0x2000);

        // Remove returns the record once and clears the slot.
        assert_eq!(FileMappingLedger::remove(&mut slots, 0x10), Some(rec));
        assert_eq!(FileMappingLedger::remove(&mut slots, 0x10), None);
        assert_eq!(FileMappingLedger::get(&slots, 0x10), None);

        // Scatter IO mapping attaches a non-zero C scatter pointer with is_io=true and io_phys=0.
        assert!(
            FileMappingLedger::insert_io_scatter(&mut slots, 0x30, 0xbb00, 0x6000, 3, 2).is_ok()
        );
        assert_eq!(
            FileMappingLedger::insert_io_scatter(&mut slots, 0x30, 0xcc00, 0x2000, 3, 2),
            Err(true)
        );
        let sc = FileMappingLedger::get(&slots, 0x30).unwrap();
        assert!(sc.is_io);
        assert_eq!(sc.alloc_ptr, 0xbb00);
        assert_eq!(sc.io_phys, 0);
        assert_eq!(sc.io_bytes, 0x6000);
        assert_eq!(FileMappingLedger::remove(&mut slots, 0x30), Some(sc));
    }

    #[test]
    fn gpu_slot_ledger_tracks_generation_hot_unplug_bar_bounds_and_numa() {
        let mut ledger = GpuSlotLedger::new();
        let gen0 = ledger
            .activate(
                0,
                0x0000_b300,
                0xc000_0000,
                0x100_0000,
                0x20_0000_0000,
                0x4_0000_0000,
            )
            .unwrap();
        assert!(ledger.is_live_gen(0, gen0));
        assert!(!ledger.is_live_gen(0, gen0 + 1));
        assert_eq!(
            ledger.validate_bar0_map(0, gen0, 0x1000, 0x2000),
            Some(0xc000_1000)
        );
        assert_eq!(ledger.validate_bar0_map(0, gen0, 0x100_0000, 0x1000), None);
        assert_eq!(
            ledger.validate_bar1_map(0, gen0, 0x2000, 0x1000, 0x2200),
            Some((0x20_0000_2000, 0x20_0000_2200))
        );
        assert!(ledger.set_numa_status(0, 2));
        assert_eq!(ledger.numa_status(0), 2);

        // Deactivate bumps generation so stale files with gen0 cannot match after reuse.
        let gen1 = ledger.deactivate(0).unwrap();
        assert_eq!(gen1, gen0 + 1);
        assert!(!ledger.is_live_gen(0, gen0));
        assert_eq!(ledger.validate_bar0_map(0, gen0, 0x1000, 0x1000), None);
        let gen_reused = ledger
            .activate(0, 0x0000_b400, 0xd000_0000, 0x100_0000, 0, 0)
            .unwrap();
        assert_eq!(gen_reused, gen1);
        assert!(!ledger.is_live_gen(0, gen0));
        assert!(ledger.is_live_gen(0, gen_reused));
    }

    #[test]
    fn sysmem_batch_matches_single_pop_across_wrap_and_partial_batches() {
        // Non-power-of-two capacity exercises both wrap directions.
        let mut a = SysmemPagePool::new();
        let mut b = SysmemPagePool::new();
        let mut sa = [0usize; 7];
        let mut sb = [0usize; 7];
        for page in 1..=7 {
            assert_eq!(a.push(&mut sa, page), b.push(&mut sb, page));
        }
        for _ in 0..3 {
            assert_eq!(
                a.pop_cold_for_trim(&mut sa, 0),
                b.pop_cold_for_trim(&mut sb, 0)
            );
        }
        for page in 8..=10 {
            assert_eq!(a.push(&mut sa, page), b.push(&mut sb, page));
        }
        assert_eq!(b.pop_hot_batch(&mut sb, 0, |_| panic!("empty batch")), 0);
        for limit in [1usize, 3, 32, 1] {
            let mut taken = 0;
            let count = b.pop_hot_batch(&mut sb, limit, |page| {
                assert_eq!(a.pop_hot(&mut sa), Some(page));
                taken += 1;
            });
            assert_eq!(count, taken);
            assert_eq!(a.len(), b.len());
            assert_eq!(sa, sb);
        }
        assert_eq!(a.len(), 0);
        assert_eq!(a, b);
        assert_eq!(b.push(&mut sb, 11), Ok(()));
        assert_eq!(b.pop_hot_batch(&mut sb, 32, |page| assert_eq!(page, 11)), 1);
        assert_eq!(b.len(), 0);
        assert_eq!(b.pop_hot_batch(&mut [], 32, |_| panic!("empty pool")), 0);
    }

    #[test]
    fn sysmem_page_pool_preserves_lifo_hot_pop_fifo_cold_trim_and_repack() {
        let mut pool = SysmemPagePool::new();
        let mut slots = [0usize; 4];

        // Reject null page pointer.
        assert_eq!(pool.push(&mut slots, 0), Err(false));
        assert_eq!(pool.len(), 0);

        // Push 4 pages: [10, 20, 30, 40].
        for p in [10, 20, 30, 40] {
            assert_eq!(pool.push(&mut slots, p), Ok(()));
        }
        assert_eq!(pool.len(), 4);
        // Full -> Err(true) signals caller to grow & repack.
        assert_eq!(pool.push(&mut slots, 50), Err(true));

        // Hot pop is LIFO (returns 40).
        assert_eq!(pool.pop_hot(&mut slots), Some(40));
        assert_eq!(pool.len(), 3);

        // Cold trim evicts oldest (10), advancing head -> wraparound on next pushes.
        assert_eq!(pool.pop_cold_for_trim(&mut slots, 2), Some(10));
        assert_eq!(pool.pop_cold_for_trim(&mut slots, 2), None);
        assert_eq!(pool.len(), 2); // logical order: [20, 30]

        // Push across wraparound boundary: logical order [20, 30, 50, 60].
        assert_eq!(pool.push(&mut slots, 50), Ok(()));
        assert_eq!(pool.push(&mut slots, 60), Ok(()));
        assert_eq!(pool.push(&mut slots, 70), Err(true));

        // Repack wrapped ring into larger slice preserving exact logical order.
        let mut grown = [0usize; 8];
        assert!(pool.repack(&slots, &mut grown));
        assert_eq!(pool.push(&mut grown, 70), Ok(()));
        assert_eq!(pool.len(), 5); // [20, 30, 50, 60, 70]

        // Hot pop returns 70; cold trim to 1 evicts 20, 30, 50, leaving [60].
        assert_eq!(pool.pop_hot(&mut grown), Some(70));
        assert_eq!(pool.pop_cold_for_trim(&mut grown, 1), Some(20));
        assert_eq!(pool.pop_cold_for_trim(&mut grown, 1), Some(30));
        assert_eq!(pool.pop_cold_for_trim(&mut grown, 1), Some(50));
        assert_eq!(pool.pop_cold_for_trim(&mut grown, 1), None);
        assert_eq!(pool.pop_cold_for_trim(&mut grown, 0), Some(60));
        assert_eq!(pool.pop_hot(&mut grown), None);
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn uvm_batch_empty_bucket_groups_preserve_order_and_reuse() {
        extern crate alloc;
        use alloc::vec::Vec;
        let mut single = UvmCpuDmaLedger::new();
        let mut batch = UvmCpuDmaLedger::new();
        let mut a = Vec::new();
        let mut b = Vec::new();
        let insert = |l: &mut UvmCpuDmaLedger, slots: &mut Vec<UvmCpuDmaSlot>, r| match l
            .insert_reusing(slots, r)
        {
            Ok(()) => {}
            Err(None) => {
                let idx = slots.len();
                slots.push(UvmCpuDmaSlot::new_pending(r));
                assert!(l.link_appended(slots, idx));
            }
            Err(Some(_)) => panic!("duplicate"),
        };
        for pass in 0..64usize {
            for i in 1..=97usize {
                let ptr = (pass * 1000 + i) * 4096;
                let bucket = UvmCpuDmaLedger::bucket_index(ptr, 1024);
                if pass % 2 == 0 && bucket % 8 != 7 {
                    continue;
                }
                let r = UvmCpuDmaRecord {
                    cpu_ptr: ptr,
                    page: i,
                    gpu_id: (i % 3) as u32,
                    dev: i % 3 + 1,
                    dma: ptr as u64,
                };
                insert(&mut single, &mut a, r);
                insert(&mut batch, &mut b, r);
            }
            let mut out = [UvmCpuDmaRecord::default(); 33];
            loop {
                let n = batch.pop_batch(&mut b, &mut out[..1 + pass % 33]);
                for r in &out[..n] {
                    assert_eq!(single.pop_any(&mut a), Some(*r));
                }
                assert_eq!(batch.live_count(), single.live_count());
                assert_eq!(a, b);
                if n == 0 {
                    assert_eq!(single.pop_any(&mut a), None);
                    break;
                }
            }
        }
        assert_eq!(batch.live_count(), 0);
    }

    #[test]
    fn detached_batch_preserves_order_and_interleaved_reuse() {
        extern crate alloc;
        use alloc::vec::Vec;
        let insert =
            |l: &mut UvmCpuDmaLedger, s: &mut Vec<UvmCpuDmaSlot>, r| match l.insert_reusing(s, r) {
                Ok(()) => {}
                Err(None) => {
                    let idx = s.len();
                    s.push(UvmCpuDmaSlot::new_pending(r));
                    assert!(l.link_appended(s, idx));
                }
                Err(Some(_)) => panic!("duplicate"),
            };
        let rec = |i: usize, dev: usize| UvmCpuDmaRecord {
            cpu_ptr: i * 4096,
            page: i,
            gpu_id: dev as u32,
            dev,
            dma: i as u64 * 4096,
        };
        for capacity in [1usize, 2, 7, 16] {
            let mut a = UvmCpuDmaLedger::new();
            let mut b = UvmCpuDmaLedger::new();
            let mut sa = Vec::new();
            let mut sb = Vec::new();
            for i in 1..=257 {
                let r = rec(i, i % 3 + 1);
                insert(&mut a, &mut sa, r);
                insert(&mut b, &mut sb, r);
            }
            let mut da = a.detach_for_dev(&mut sa, 2);
            let mut db = b.detach_for_dev(&mut sb, 2);
            assert_eq!(da, db);
            assert_eq!(b.pop_detached_batch(&mut sb, &mut db, &mut []), 0);
            assert_eq!(da, db);
            let mut out = [UvmCpuDmaRecord::default(); 16];
            let mut count = 0;
            loop {
                let n = b.pop_detached_batch(&mut sb, &mut db, &mut out[..capacity]);
                if n == 0 {
                    break;
                }
                for r in &out[..n] {
                    assert_eq!(a.pop_detached(&mut sa, &mut da), Some(*r));
                    assert_eq!(r.dev, 2);
                    count += 1;
                }
                assert_eq!(da, db);
                assert_eq!(sa, sb);
                let r = rec(1000 + count, 3);
                insert(&mut a, &mut sa, r);
                insert(&mut b, &mut sb, r);
                assert_eq!(a.find(&sa, r.cpu_ptr, r.gpu_id), Some(r.dma));
                assert_eq!(b.find(&sb, r.cpu_ptr, r.gpu_id), Some(r.dma));
            }
            assert_eq!(count, 86);
            assert_eq!(a.pop_detached(&mut sa, &mut da), None);
            assert_eq!(a.live_count(), b.live_count());
            assert_eq!(sa, sb);
        }
    }

    #[test]
    fn uvm_batch_drain_matches_single_drain_with_detached_records_and_reuse() {
        extern crate alloc;
        use alloc::vec::Vec;
        let mut single = UvmCpuDmaLedger::new();
        let mut batch = UvmCpuDmaLedger::new();
        let mut a = Vec::new();
        let mut b = Vec::new();
        let insert = |l: &mut UvmCpuDmaLedger, slots: &mut Vec<UvmCpuDmaSlot>, r| match l
            .insert_reusing(slots, r)
        {
            Ok(()) => {}
            Err(None) => {
                let idx = slots.len();
                slots.push(UvmCpuDmaSlot::new_pending(r));
                assert!(l.link_appended(slots, idx));
            }
            Err(Some(_)) => panic!("unexpected duplicate"),
        };
        for i in 1..=1031usize {
            let r = UvmCpuDmaRecord {
                cpu_ptr: i * 4096,
                page: i,
                gpu_id: (i % 3) as u32,
                dev: i % 3 + 1,
                dma: (i as u64) * 4096,
            };
            insert(&mut single, &mut a, r);
            insert(&mut batch, &mut b, r);
        }
        let mut dead_a = single.detach_for_dev(&mut a, 2);
        let mut dead_b = batch.detach_for_dev(&mut b, 2);
        assert_eq!(batch.pop_batch(&mut b, &mut []), 0);
        let mut out = [UvmCpuDmaRecord::default(); 16];
        for pass in 0.. {
            let count = batch.pop_batch(&mut b, &mut out);
            if count == 0 {
                assert_eq!(single.pop_any(&mut a), None);
                break;
            }
            for r in &out[..count] {
                assert_eq!(single.pop_any(&mut a), Some(*r));
                assert_ne!(r.dev, 2);
            }
            assert_eq!(single.live_count(), batch.live_count());
            if pass == 0 {
                // An insertion between batches can land in an earlier bucket.
                let r = UvmCpuDmaRecord {
                    cpu_ptr: 0x9000_0000,
                    page: 0x9000,
                    gpu_id: 4,
                    dev: 4,
                    dma: 0x9000_0000,
                };
                insert(&mut single, &mut a, r);
                insert(&mut batch, &mut b, r);
            }
        }
        assert_eq!(batch.live_count(), 0);
        loop {
            let x = single.pop_detached(&mut a, &mut dead_a);
            let y = batch.pop_detached(&mut b, &mut dead_b);
            assert_eq!(x, y);
            if x.is_none() {
                break;
            }
        }
        assert_eq!(dead_b, 0);
    }

    #[test]
    fn cached_dma_contiguity_falls_back_in_order_and_bounds_batches() {
        extern crate alloc;
        use alloc::vec::Vec;
        let base = 0x200000;
        for miss in 1..=512usize {
            let mut probe_calls = 0;
            let mut translated = Vec::new();
            assert!(check_cached_dma_contiguity(
                base,
                512,
                true,
                |start, expected, count| {
                    probe_calls += 1;
                    assert_eq!(expected, base + start as u64 * 4096);
                    assert!(count <= 32);
                    Some(miss.saturating_sub(start).min(count))
                },
                |i| {
                    translated.push(i);
                    Some(base + i as u64 * 4096)
                }
            ));
            let mut expected = alloc::vec![1];
            expected.extend(miss.max(2)..512);
            assert_eq!(translated, expected);
            assert!(probe_calls <= 16);
        }
        for bad in 1..512usize {
            assert!(!check_cached_dma_contiguity(
                base,
                512,
                true,
                |start, _, count| {
                    if (start..start + count).contains(&bad) {
                        None
                    } else {
                        Some(count)
                    }
                },
                |i| {
                    assert_eq!(i, 1);
                    (bad != 1).then_some(base + i as u64 * 4096)
                }
            ));
            assert!(!check_cached_dma_contiguity(
                base,
                512,
                false,
                |_, _, _| panic!("disabled"),
                |i| {
                    if i == bad {
                        None
                    } else {
                        Some(base + i as u64 * 4096)
                    }
                }
            ));
        }
        assert!(!check_cached_dma_contiguity(
            base,
            512,
            true,
            |_, _, count| Some(count + 1),
            |i| Some(base + i as u64 * 4096)
        ));
    }

    #[test]
    fn uvm_cached_contiguous_prefix_is_read_only_bounded_and_gpu_specific() {
        extern crate alloc;
        use alloc::vec::Vec;
        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots = Vec::new();
        for i in 0..64usize {
            for gpu in [1, 2] {
                let rec = UvmCpuDmaRecord {
                    cpu_ptr: 0x1000 * (i + 1),
                    page: i + 1,
                    gpu_id: gpu,
                    dev: gpu as usize,
                    dma: 0x200000 * u64::from(gpu) + 4096 * i as u64,
                };
                slots.push(UvmCpuDmaSlot::new_pending(rec));
                let idx = slots.len() - 1;
                assert!(ledger.link_appended(&mut slots, idx));
            }
        }
        let cpu = |i| 0x1000 * (i + 1);
        for n in 0..=64 {
            assert_eq!(
                ledger.cached_contiguous_prefix(&slots, 1, 0x200000, n, cpu),
                Ok(n.min(32))
            );
            assert_eq!(
                ledger.cached_contiguous_prefix(&slots, 2, 0x200000, n, cpu),
                if n == 0 { Ok(0) } else { Err(0) }
            );
        }
        for missing in 0..32 {
            assert_eq!(
                ledger.cached_contiguous_prefix(&slots, 1, 0x200000, 32, |i| if i == missing {
                    0
                } else {
                    cpu(i)
                }),
                Err(missing)
            );
            assert_eq!(
                ledger.cached_contiguous_prefix(&slots, 1, 0x200000, 32, |i| if i == missing {
                    cpu(i + 1)
                } else {
                    cpu(i)
                }),
                Err(missing)
            );
            assert_eq!(
                ledger.cached_contiguous_prefix(&slots, 1, 0x200000, 32, |i| if i == missing {
                    0x1000000
                } else {
                    cpu(i)
                }),
                Ok(missing)
            );
        }
        assert_eq!(
            ledger.cached_contiguous_prefix(&slots, 1, 0, 32, cpu),
            Err(0)
        );
        assert_eq!(
            ledger.cached_contiguous_prefix(&slots, 1, u64::MAX - 1, 32, cpu),
            Err(0)
        );
        assert_eq!(ledger.live_count(), 128);
        let dead = ledger.detach_for_dev(&mut slots, 1);
        assert_ne!(dead, 0);
        assert_eq!(
            ledger.cached_contiguous_prefix(&slots, 1, 0x200000, 32, cpu),
            Ok(0)
        );
        assert_eq!(
            ledger.cached_contiguous_prefix(&slots, 2, 0x400000, 32, cpu),
            Ok(32)
        );
    }

    #[test]
    fn uvm_cpu_dma_ledger_handles_races_page_free_hot_unplug_and_drain() {
        extern crate alloc;
        use alloc::vec::Vec;
        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots = Vec::new();
        let insert_rec = |ledger: &mut UvmCpuDmaLedger,
                          slots: &mut Vec<UvmCpuDmaSlot>,
                          rec: UvmCpuDmaRecord|
         -> Result<(), Option<u64>> {
            match ledger.insert_reusing(slots.as_mut_slice(), rec) {
                Ok(()) => Ok(()),
                Err(Some(existing)) => Err(Some(existing)),
                Err(None) => {
                    if rec.cpu_ptr == 0 || rec.page == 0 || rec.dev == 0 {
                        return Err(None);
                    }
                    let idx = slots.len();
                    slots.push(UvmCpuDmaSlot::new_pending(rec));
                    assert!(ledger.link_appended(slots.as_mut_slice(), idx));
                    Ok(())
                }
            }
        };

        let r1 = UvmCpuDmaRecord {
            cpu_ptr: 0x1000,
            page: 0xaa01,
            gpu_id: 1,
            dev: 0xd1,
            dma: 0x5000_0000,
        };
        let r2 = UvmCpuDmaRecord {
            cpu_ptr: 0x1000,
            page: 0xaa01,
            gpu_id: 2,
            dev: 0xd2,
            dma: 0x6000_0000,
        };
        let r3 = UvmCpuDmaRecord {
            cpu_ptr: 0x2000,
            page: 0xaa02,
            gpu_id: 1,
            dev: 0xd1,
            dma: 0x5000_1000,
        };

        // Invalid zero pointers rejected.
        assert_eq!(
            insert_rec(
                &mut ledger,
                &mut slots,
                UvmCpuDmaRecord { cpu_ptr: 0, ..r1 }
            ),
            Err(None)
        );
        assert_eq!(insert_rec(&mut ledger, &mut slots, r1), Ok(()));
        assert_eq!(insert_rec(&mut ledger, &mut slots, r2), Ok(()));
        assert_eq!(insert_rec(&mut ledger, &mut slots, r3), Ok(()));
        assert_eq!(ledger.live_count(), 3);
        assert_eq!(slots.len(), 3);

        // Duplicate (cpu_ptr, gpu_id) insert race returns existing DMA address.
        let r1_dup = UvmCpuDmaRecord {
            dma: 0x9999_0000,
            ..r1
        };
        assert_eq!(
            insert_rec(&mut ledger, &mut slots, r1_dup),
            Err(Some(0x5000_0000))
        );
        assert_eq!(ledger.find(&slots, 0x1000, 1), Some(0x5000_0000));
        assert_eq!(ledger.find(&slots, 0x1000, 2), Some(0x6000_0000));

        // Hot-unplug of device 0xd1 detaches both r1 and r3 in one single pass without touching 0xd2.
        let mut dead = ledger.detach_for_dev(&mut slots, 0xd1);
        assert_eq!(ledger.detached_count(), 2);
        assert_eq!(ledger.shrink_target(1024 * 1024), None);
        let mut drained = Vec::new();
        while let Some(rec) = ledger.pop_detached(&mut slots, &mut dead) {
            drained.push(rec);
        }
        assert_eq!(dead, 0);
        assert_eq!(ledger.detached_count(), 0);
        assert_eq!(drained.len(), 2);
        assert!(drained.contains(&r1));
        assert!(drained.contains(&r3));
        assert_eq!(ledger.find(&slots, 0x1000, 1), None);
        assert_eq!(ledger.find(&slots, 0x1000, 2), Some(0x6000_0000));

        // Page-free drains remaining r2 on 0x1000.
        assert_eq!(ledger.pop_for_cpu(&mut slots, 0x1000), Some(r2));
        assert_eq!(ledger.pop_for_cpu(&mut slots, 0x1000), None);
        assert_eq!(ledger.live_count(), 0);

        // O(1) free-slot reuse: re-inserting 3 records grows `slots` by 0.
        let cap_before = slots.len();
        assert_eq!(insert_rec(&mut ledger, &mut slots, r1), Ok(()));
        assert_eq!(insert_rec(&mut ledger, &mut slots, r2), Ok(()));
        assert_eq!(insert_rec(&mut ledger, &mut slots, r3), Ok(()));
        assert_eq!(slots.len(), cap_before);

        // Scale test: 16,384 distinct pages insert/lookup/free without quadratic blowup.
        ledger.reset();
        slots.clear();
        for i in 1usize..=16_384 {
            let rec = UvmCpuDmaRecord {
                cpu_ptr: i * 0x1000,
                page: 0x1000_0000 + i,
                gpu_id: 1,
                dev: 0xd1,
                dma: (i as u64) << 12,
            };
            assert_eq!(insert_rec(&mut ledger, &mut slots, rec), Ok(()));
        }
        assert_eq!(ledger.live_count(), 16_384);
        assert_eq!(
            ledger.find(&slots, 16_384 * 0x1000, 1),
            Some(16_384u64 << 12)
        );
        assert_eq!(ledger.find(&slots, 0x1000, 1), Some(1u64 << 12));
        for i in 1usize..=16_384 {
            let popped = ledger.pop_for_cpu(&mut slots, i * 0x1000);
            assert!(popped.is_some());
            assert_eq!(popped.unwrap().dma, (i as u64) << 12);
        }
        assert_eq!(ledger.live_count(), 0);
        assert_eq!(ledger.pop_any(&mut slots), None);

        // Module-exit drain (`pop_any`) across multiple buckets including both same-page
        // multi-GPU and distinct-address hash-bucket collisions.
        ledger.reset();
        slots.clear();
        let target_bkt = UvmCpuDmaLedger::bucket_index(0x1000, 4);
        let colliding_ptr = (2usize..100_000)
            .map(|i| i * 0x1000)
            .find(|&p| UvmCpuDmaLedger::bucket_index(p, 4) == target_bkt)
            .expect("must find hash collision in 4-bucket table");
        let other_ptr_a = (2usize..100_000)
            .map(|i| i * 0x1000)
            .find(|&p| UvmCpuDmaLedger::bucket_index(p, 4) != target_bkt)
            .unwrap();
        let other_bkt_a = UvmCpuDmaLedger::bucket_index(other_ptr_a, 4);
        let other_ptr_b = (2usize..100_000)
            .map(|i| i * 0x1000)
            .find(|&p| {
                let b = UvmCpuDmaLedger::bucket_index(p, 4);
                b != target_bkt && b != other_bkt_a
            })
            .unwrap();
        let exit_recs = [
            UvmCpuDmaRecord {
                cpu_ptr: 0x1000,
                page: 0xbb01,
                gpu_id: 1,
                dev: 0xd1,
                dma: 0x7000_0000,
            },
            UvmCpuDmaRecord {
                cpu_ptr: 0x1000,
                page: 0xbb01,
                gpu_id: 2,
                dev: 0xd2,
                dma: 0x7000_1000,
            },
            UvmCpuDmaRecord {
                cpu_ptr: colliding_ptr,
                page: 0xbb02,
                gpu_id: 1,
                dev: 0xd1,
                dma: 0x7000_2000,
            },
            UvmCpuDmaRecord {
                cpu_ptr: other_ptr_a,
                page: 0xbb03,
                gpu_id: 1,
                dev: 0xd1,
                dma: 0x7000_3000,
            },
            UvmCpuDmaRecord {
                cpu_ptr: other_ptr_b,
                page: 0xbb04,
                gpu_id: 3,
                dev: 0xd3,
                dma: 0x7000_4000,
            },
        ];
        for rec in exit_recs {
            assert_eq!(insert_rec(&mut ledger, &mut slots, rec), Ok(()));
        }
        assert_eq!(ledger.live_count(), exit_recs.len());
        assert_eq!(ledger.bucket_count, 4);
        let mut exit_drained = Vec::new();
        while let Some(rec) = ledger.pop_any(&mut slots) {
            exit_drained.push(rec);
        }
        assert_eq!(ledger.live_count(), 0);
        assert_eq!(ledger.pop_any(&mut slots), None);
        assert_eq!(exit_drained.len(), exit_recs.len());
        for rec in exit_recs {
            assert_eq!(exit_drained.iter().filter(|&&r| r == rec).count(), 1);
            assert_eq!(ledger.find(&slots, rec.cpu_ptr, rec.gpu_id), None);
        }
    }

    fn test_push_uvm_dma_rec(
        ledger: &mut UvmCpuDmaLedger,
        slots: &mut alloc::vec::Vec<UvmCpuDmaSlot>,
        rec: UvmCpuDmaRecord,
    ) {
        match ledger.insert_reusing(slots.as_mut_slice(), rec) {
            Ok(()) => {}
            Err(None) => {
                let idx = slots.len();
                slots.push(UvmCpuDmaSlot::new_pending(rec));
                assert!(ledger.link_appended(slots.as_mut_slice(), idx));
            }
            Err(Some(_)) => panic!("unexpected duplicate"),
        }
    }

    /// Longest bucket chain, after checking that every live record is in the bucket `find` reads.
    fn longest_uvm_dma_chain(ledger: &UvmCpuDmaLedger, slots: &[UvmCpuDmaSlot]) -> usize {
        let (mut longest, mut linked) = (0, 0);
        for bucket in 0..ledger.bucket_count {
            let mut len = 0;
            let mut cur = UvmCpuDmaLedger::head(slots, bucket);
            while cur != 0 {
                let slot = slots[(cur - 1) as usize];
                assert!(slot.occupied);
                assert_eq!(
                    UvmCpuDmaLedger::bucket_index(slot.rec.cpu_ptr, ledger.bucket_count),
                    bucket
                );
                len += 1;
                cur = slot.next;
            }
            longest = longest.max(len);
            linked += len;
        }
        assert_eq!(linked, ledger.live_count());
        longest
    }

    #[test]
    fn uvm_cpu_dma_ledger_chains_stay_short_as_it_grows_and_shrinks() {
        extern crate alloc;
        use alloc::vec;
        use alloc::vec::Vec;
        let rec = |i: usize, dev: usize| UvmCpuDmaRecord {
            cpu_ptr: 0xffff_8880_0000_0000 + i * 0x1000,
            page: i,
            gpu_id: dev as u32,
            dev,
            dma: (i as u64) << 12,
        };
        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots: Vec<UvmCpuDmaSlot> = Vec::new();
        assert_eq!(ledger.find(&slots, 0x1000, 1), None);

        // 512 MiB of managed pages. With 1,024 fixed buckets the chains reached 128 records.
        const PAGES: usize = 131_072;
        for i in 1..=PAGES {
            test_push_uvm_dma_rec(&mut ledger, &mut slots, rec(i, 1 + i % 2));
            if i.is_power_of_two() {
                assert!(longest_uvm_dma_chain(&ledger, &slots) <= 8, "{i} records");
            }
        }
        assert_eq!(ledger.bucket_count, PAGES);

        // Growing while a detached chain is in flight leaves that chain alone.
        let mut dead = ledger.detach_for_dev(&mut slots, 1);
        assert_eq!(ledger.detached_count(), PAGES / 2);
        for i in PAGES + 1..=2 * PAGES {
            test_push_uvm_dma_rec(&mut ledger, &mut slots, rec(i, 2));
        }
        assert_eq!(ledger.bucket_count, 2 * PAGES);
        assert!(longest_uvm_dma_chain(&ledger, &slots) <= 8);
        let mut detached = 0;
        while let Some(r) = ledger.pop_detached(&mut slots, &mut dead) {
            assert_eq!(r.dev, 1);
            detached += 1;
        }
        assert_eq!(detached, PAGES / 2);

        // Compaction leaves buckets for the records that are left, and they grow again from there.
        for i in 1..=2 * PAGES - 100 {
            let gone = ledger.pop_for_cpu(&mut slots, rec(i, 2).cpu_ptr);
            assert_eq!(gone, (i > PAGES || i % 2 == 1).then(|| rec(i, 2)));
        }
        let mut small = vec![UvmCpuDmaSlot::default(); UVM_DMA_SHRINK_FLOOR_CAP];
        assert_eq!(ledger.compact_into(&slots, &mut small), Some(100));
        small.truncate(100);
        assert_eq!(ledger.bucket_count, 64);
        assert!(longest_uvm_dma_chain(&ledger, &small) <= 8);
        for i in 1..=1000 {
            test_push_uvm_dma_rec(&mut ledger, &mut small, rec(i, 2));
        }
        assert_eq!(ledger.bucket_count, 1024);
        assert!(longest_uvm_dma_chain(&ledger, &small) <= 8);

        // A record that lands below the drain's position is still drained.
        let mut out = [UvmCpuDmaRecord::default(); 16];
        let mut drained = 0;
        while ledger.live_count() > 50 {
            drained += ledger.pop_batch(&mut small, &mut out);
        }
        assert!(ledger.first_bucket > 512);
        let low = (5000..)
            .find(|&i| UvmCpuDmaLedger::bucket_index(rec(i, 2).cpu_ptr, 1024) < 8)
            .unwrap();
        test_push_uvm_dma_rec(&mut ledger, &mut small, rec(low, 2));
        assert_eq!(ledger.pop_any(&mut small), Some(rec(low, 2)));
        loop {
            match ledger.pop_batch(&mut small, &mut out) {
                0 => break,
                n => drained += n,
            }
        }
        assert_eq!(drained, 1100);
        assert_eq!(ledger.live_count(), 0);
    }

    #[test]
    fn uvm_cpu_dma_ledger_spreads_sparse_pages_and_keeps_neighbours_together() {
        extern crate alloc;
        const BASE: usize = 0xffff_8880_0000_0000;
        for buckets in [64usize, 4096, 65_536] {
            for stride in [1usize, 2, 16, 64, 512, 4096] {
                let mut counts = alloc::vec![0u32; buckets];
                for i in 0..buckets {
                    counts[UvmCpuDmaLedger::bucket_index(BASE + i * stride * 0x1000, buckets)] += 1;
                }
                let longest = counts.iter().max().unwrap();
                assert!(
                    *longest <= 12,
                    "{buckets} buckets, stride {stride}: {longest}"
                );
            }
        }
        // The 64 pages of a block fill one run of buckets, each once.
        for block in 0..1000usize {
            let at =
                |i: usize| UvmCpuDmaLedger::bucket_index(BASE + (block * 64 + i) * 0x1000, 65_536);
            let mut seen = 0u64;
            for i in 0..64 {
                assert_eq!(at(i) / 64, at(0) / 64);
                seen |= 1 << (at(i) % 64);
            }
            assert_eq!(seen, u64::MAX);
        }
    }

    #[test]
    fn uvm_cpu_dma_ledger_shrink_target_and_compact_into() {
        extern crate alloc;
        use alloc::vec;
        use alloc::vec::Vec;

        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots: Vec<UvmCpuDmaSlot> = Vec::new();

        // Empty thresholds: <= UVM_DMA_EMPTY_KEEP_CAP stays warm; > frees to 0.
        assert_eq!(ledger.shrink_target(0), None);
        assert_eq!(ledger.shrink_target(UVM_DMA_EMPTY_KEEP_CAP), None);
        assert_eq!(ledger.shrink_target(UVM_DMA_EMPTY_KEEP_CAP + 1), Some(0));
        assert_eq!(ledger.shrink_target(1_048_576), Some(0));

        // 8x hysteresis at 56 MiB (1,048,576 x 56 B) peak capacity.
        let rec = |i: usize, dev: usize| UvmCpuDmaRecord {
            cpu_ptr: i * 0x1000,
            page: 0x2000_0000 + i,
            gpu_id: 1,
            dev,
            dma: (i as u64) << 12,
        };
        for i in 1..=2048usize {
            test_push_uvm_dma_rec(
                &mut ledger,
                &mut slots,
                rec(i, if i <= 4 { 0xd2 } else { 0xd1 }),
            );
        }
        assert_eq!(ledger.live_count(), 2048);
        // Above cap/8 -> no shrink.
        assert_eq!(ledger.shrink_target(2048), None);
        assert_eq!(ledger.shrink_target(4096), None);
        assert_eq!(ledger.shrink_target(8192), None);
        // At 1/8 of 16384 -> shrink target is 4096 (2x live_count).
        assert_eq!(ledger.shrink_target(16_384), Some(4096));

        // Backoff on failed shrink allocation suppresses retries until occupancy halves.
        ledger.note_shrink_failed();
        assert_eq!(ledger.shrink_target(16_384), None);
        ledger.clear_shrink_backoff();
        assert_eq!(ledger.shrink_target(16_384), Some(4096));

        // Drain 2044 entries, leaving 4 entries (including hash collisions if any) in a 2048-slot slab.
        for i in 5..=2048usize {
            assert_eq!(
                ledger.pop_for_cpu(&mut slots, i * 0x1000),
                Some(rec(i, 0xd1))
            );
        }
        assert_eq!(ledger.live_count(), 4);
        assert_eq!(ledger.shrink_target(2048), Some(UVM_DMA_SHRINK_FLOOR_CAP));
        assert_eq!(
            ledger.shrink_target(1_048_576),
            Some(UVM_DMA_SHRINK_FLOOR_CAP)
        );

        // Undersized target buffer is refused without mutating ledger.
        let mut too_small = vec![UvmCpuDmaSlot::default(); 3];
        assert_eq!(ledger.compact_into(&slots, &mut too_small), None);
        assert_eq!(ledger.live_count(), 4);

        // Compact into floor-sized buffer and verify all 4 entries survive with exact DMAs.
        let mut compacted = vec![UvmCpuDmaSlot::default(); UVM_DMA_SHRINK_FLOOR_CAP];
        let new_len = ledger
            .compact_into(&slots, &mut compacted)
            .expect("compaction succeeds");
        assert_eq!(new_len, 4);
        compacted.truncate(new_len);
        assert_eq!(ledger.live_count(), 4);
        for i in 1..=4usize {
            assert_eq!(
                ledger.find(&compacted, i * 0x1000, 1),
                Some((i as u64) << 12)
            );
        }

        // Inserts and pops continue working seamlessly after compaction.
        test_push_uvm_dma_rec(&mut ledger, &mut compacted, rec(99, 0xd1));
        assert_eq!(ledger.find(&compacted, 99 * 0x1000, 1), Some(99u64 << 12));
        assert_eq!(
            ledger.pop_for_cpu(&mut compacted, 99 * 0x1000),
            Some(rec(99, 0xd1))
        );

        // Detached chain blocks both shrink_target and compact_into until fully drained.
        let mut dead = ledger.detach_for_dev(&mut compacted, 0xd2);
        assert_eq!(ledger.live_count(), 0);
        assert_eq!(ledger.detached_count(), 4);
        assert_eq!(ledger.shrink_target(1_048_576), None);
        let mut scratch = vec![UvmCpuDmaSlot::default(); 8];
        assert_eq!(ledger.compact_into(&compacted, &mut scratch), None);
        let mut popped = 0usize;
        while ledger.pop_detached(&mut compacted, &mut dead).is_some() {
            popped += 1;
        }
        assert_eq!(popped, 4);
        assert_eq!(ledger.detached_count(), 0);
        // An empty slab at the floor stays warm now that the keep cap is 1,024;
        // one record above it still releases to 0.
        assert_eq!(ledger.shrink_target(UVM_DMA_SHRINK_FLOOR_CAP), None);
        assert_eq!(ledger.shrink_target(UVM_DMA_EMPTY_KEEP_CAP + 1), Some(0));
    }

    #[test]
    fn uvm_cpu_dma_ledger_compact_is_transactional_and_preserves_chain_order() {
        extern crate alloc;
        use alloc::vec;
        use alloc::vec::Vec;

        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots: Vec<UvmCpuDmaSlot> = Vec::new();

        // Pick a target bucket and find distinct cpu_ptrs that collide into the same bucket,
        // plus three multi-GPU entries sharing the exact same cpu_ptr.
        let shared_cpu = 0x10_0000usize;
        let target_bucket = UvmCpuDmaLedger::bucket_index(shared_cpu, 4);
        let mut colliding_cpus = Vec::new();
        let mut cand = shared_cpu + 0x1000;
        while colliding_cpus.len() < 2 {
            if UvmCpuDmaLedger::bucket_index(cand, 4) == target_bucket {
                colliding_cpus.push(cand);
            }
            cand += 0x1000;
        }

        // Insert order into `target_bucket` (prepended at head):
        // gpu 1 (shared), colliding[0], gpu 2 (shared), colliding[1], gpu 3 (shared).
        // Resulting bucket chain order: gpu 3 -> colliding[1] -> gpu 2 -> colliding[0] -> gpu 1.
        let r_g1 = UvmCpuDmaRecord {
            cpu_ptr: shared_cpu,
            page: 1,
            gpu_id: 1,
            dev: 0xd1,
            dma: 0x1000,
        };
        let r_c0 = UvmCpuDmaRecord {
            cpu_ptr: colliding_cpus[0],
            page: 2,
            gpu_id: 1,
            dev: 0xd1,
            dma: 0x2000,
        };
        let r_g2 = UvmCpuDmaRecord {
            cpu_ptr: shared_cpu,
            page: 3,
            gpu_id: 2,
            dev: 0xd2,
            dma: 0x3000,
        };
        let r_c1 = UvmCpuDmaRecord {
            cpu_ptr: colliding_cpus[1],
            page: 4,
            gpu_id: 1,
            dev: 0xd1,
            dma: 0x4000,
        };
        let r_g3 = UvmCpuDmaRecord {
            cpu_ptr: shared_cpu,
            page: 5,
            gpu_id: 3,
            dev: 0xd3,
            dma: 0x5000,
        };
        let r_other = UvmCpuDmaRecord {
            cpu_ptr: 0x7777_0000,
            page: 6,
            gpu_id: 1,
            dev: 0xd1,
            dma: 0x6000,
        };
        for r in [r_g1, r_c0, r_g2, r_c1, r_g3, r_other] {
            test_push_uvm_dma_rec(&mut ledger, &mut slots, r);
        }
        assert_eq!(ledger.live_count(), 6);
        assert_eq!(ledger.bucket_count, 4);

        // 1. Transactional rejection: passing a truncated `old_slots` slice (omitting later
        //    live slot indices) must return None and leave `ledger` completely untouched.
        let mut dst = vec![UvmCpuDmaSlot::default(); 8];
        assert_eq!(ledger.compact_into(&slots[..3], &mut dst), None);
        assert_eq!(ledger.live_count(), 6);
        for r in [r_g1, r_c0, r_g2, r_c1, r_g3, r_other] {
            assert_eq!(ledger.find(&slots, r.cpu_ptr, r.gpu_id), Some(r.dma));
        }

        // 2. Transactional rejection on corrupted cycle in `old_slots`.
        let mut cyclic = slots.clone();
        cyclic[0].next = 1; // self-loop at slot 0
        assert_eq!(ledger.compact_into(&cyclic, &mut dst), None);
        assert_eq!(ledger.live_count(), 6);

        // 3. Successful compaction preserves exact bucket chain and pop_for_cpu removal order.
        let mut compacted = vec![UvmCpuDmaSlot::default(); 8];
        assert_eq!(ledger.compact_into(&slots, &mut compacted), Some(6));
        compacted.truncate(6);
        assert_eq!(ledger.live_count(), 6);

        // Removing shared_cpu repeatedly must yield gpu 3 -> gpu 2 -> gpu 1 (exact pre-compact order).
        assert_eq!(ledger.pop_for_cpu(&mut compacted, shared_cpu), Some(r_g3));
        assert_eq!(ledger.pop_for_cpu(&mut compacted, shared_cpu), Some(r_g2));
        assert_eq!(ledger.pop_for_cpu(&mut compacted, shared_cpu), Some(r_g1));
        assert_eq!(ledger.pop_for_cpu(&mut compacted, shared_cpu), None);
        // Remaining colliding entries stay intact in exact chain order: colliding[1] then colliding[0].
        assert_eq!(
            ledger.find(&compacted, r_c1.cpu_ptr, r_c1.gpu_id),
            Some(r_c1.dma)
        );
        assert_eq!(
            ledger.find(&compacted, r_c0.cpu_ptr, r_c0.gpu_id),
            Some(r_c0.dma)
        );
        assert_eq!(
            ledger.find(&compacted, r_other.cpu_ptr, r_other.gpu_id),
            Some(r_other.dma)
        );
    }

    #[test]
    fn uvm_cpu_dma_ledger_two_independent_detached_chains_block_shrink_until_both_drain() {
        extern crate alloc;
        use alloc::vec;
        use alloc::vec::Vec;

        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots: Vec<UvmCpuDmaSlot> = Vec::new();
        for (i, dev) in [(1usize, 0xda), (2, 0xda), (3, 0xdb), (4, 0xdb), (5, 0xdc)] {
            let rec = UvmCpuDmaRecord {
                cpu_ptr: i * 0x1000,
                page: 0x1000 + i,
                gpu_id: 1,
                dev,
                dma: (i as u64) << 12,
            };
            test_push_uvm_dma_rec(&mut ledger, &mut slots, rec);
        }

        // Detach two independent device chains (`0xda` and `0xdb`), leaving `0xdc` live.
        let mut dead_a = ledger.detach_for_dev(&mut slots, 0xda);
        let mut dead_b = ledger.detach_for_dev(&mut slots, 0xdb);
        assert_ne!(dead_a, 0);
        assert_ne!(dead_b, 0);
        assert_eq!(ledger.live_count(), 1);
        assert_eq!(ledger.detached_count(), 4);

        // Fully drain chain A: chain B is still in flight, so both shrink_target and compact_into
        // must remain blocked.
        let mut drained_a = 0usize;
        while ledger.pop_detached(&mut slots, &mut dead_a).is_some() {
            drained_a += 1;
        }
        assert_eq!(drained_a, 2);
        assert_eq!(dead_a, 0);
        assert_eq!(ledger.detached_count(), 2);
        assert_eq!(ledger.shrink_target(1_048_576), None);
        let mut scratch = vec![UvmCpuDmaSlot::default(); 8];
        assert_eq!(ledger.compact_into(&slots, &mut scratch), None);

        // Pop the first element of chain B: still 1 detached entry in flight -> still blocked.
        assert!(ledger.pop_detached(&mut slots, &mut dead_b).is_some());
        assert_ne!(dead_b, 0);
        assert_eq!(ledger.detached_count(), 1);
        assert_eq!(ledger.shrink_target(1_048_576), None);
        assert_eq!(ledger.compact_into(&slots, &mut scratch), None);

        // Drain final element of chain B -> detached_count hits 0 and compaction/shrink unlock.
        assert!(ledger.pop_detached(&mut slots, &mut dead_b).is_some());
        assert_eq!(dead_b, 0);
        assert_eq!(ledger.detached_count(), 0);
        assert_eq!(
            ledger.shrink_target(1_048_576),
            Some(UVM_DMA_SHRINK_FLOOR_CAP)
        );
        assert_eq!(ledger.compact_into(&slots, &mut scratch), Some(1));
        assert_eq!(ledger.find(&scratch[..1], 5 * 0x1000, 1), Some(5u64 << 12));
    }

    #[test]
    fn uvm_cpu_dma_ledger_backoff_recovers_after_bounded_insert_cycle_and_caps_streak() {
        extern crate alloc;
        use alloc::vec::Vec;

        let mut ledger = UvmCpuDmaLedger::new();
        let mut slots: Vec<UvmCpuDmaSlot> = Vec::new();
        let make_rec = |i: usize| UvmCpuDmaRecord {
            cpu_ptr: i * 0x1000,
            page: 0x5000 + i,
            gpu_id: 1,
            dev: 0xdd,
            dma: (i as u64) << 12,
        };
        // Persistent entry at index 1 keeps `live_count >= 1`.
        test_push_uvm_dma_rec(&mut ledger, &mut slots, make_rec(1));
        assert_eq!(ledger.live_count(), 1);
        assert_eq!(
            ledger.shrink_target(1_048_576),
            Some(UVM_DMA_SHRINK_FLOOR_CAP)
        );

        // Consecutive OOM failures at `live_count == 1` exponentially scale the insert
        // cooldown (64, 128, 256, 512, 1024, capped at 1024) while re-arming shrink
        // strictly once each insert cycle completes without requiring slab growth or
        // `live_count == 0`.
        let mut next_id = 2usize;
        for expected_inserts in [64usize, 128, 256, 512, 1024, 1024] {
            ledger.note_shrink_failed();
            assert_eq!(ledger.shrink_target(1_048_576), None);
            for step in 0..expected_inserts {
                let id = next_id;
                next_id += 1;
                test_push_uvm_dma_rec(&mut ledger, &mut slots, make_rec(id));
                assert_eq!(
                    ledger.pop_for_cpu(&mut slots, id * 0x1000),
                    Some(make_rec(id))
                );
                if step + 1 < expected_inserts {
                    assert_eq!(ledger.shrink_target(1_048_576), None);
                } else {
                    assert_eq!(
                        ledger.shrink_target(1_048_576),
                        Some(UVM_DMA_SHRINK_FLOOR_CAP)
                    );
                }
            }
        }

        // Successful compaction clears the failure streak back to the base 64-insert cooldown.
        let mut compacted = alloc::vec![UvmCpuDmaSlot::default(); UVM_DMA_SHRINK_FLOOR_CAP];
        assert_eq!(ledger.compact_into(&slots, &mut compacted), Some(1));
        compacted.truncate(1);
        ledger.note_shrink_failed();
        assert_eq!(ledger.shrink_target(1_048_576), None);
        for step in 0..UVM_DMA_SHRINK_RETRY_BASE_INSERTS {
            let id = next_id;
            next_id += 1;
            test_push_uvm_dma_rec(&mut ledger, &mut compacted, make_rec(id));
            assert_eq!(
                ledger.pop_for_cpu(&mut compacted, id * 0x1000),
                Some(make_rec(id))
            );
            if step + 1 < UVM_DMA_SHRINK_RETRY_BASE_INSERTS {
                assert_eq!(ledger.shrink_target(1_048_576), None);
            } else {
                assert_eq!(
                    ledger.shrink_target(1_048_576),
                    Some(UVM_DMA_SHRINK_FLOOR_CAP)
                );
            }
        }
    }

    #[test]
    fn bar_validation_and_ledgers_reject_oob_overflow_and_duplicates() {
        let mut ledger = GpuSlotLedger::new();
        let gen0 = ledger
            .activate(
                0,
                0x0000_b300,
                u64::MAX - 0xfff,
                0x2000,
                0x20_0000_0000,
                0x1_0000,
            )
            .unwrap();
        // BAR0 physical address overflow and zero-length are rejected.
        assert_eq!(ledger.validate_bar0_map(0, gen0, 0, 0), None);
        assert_eq!(ledger.validate_bar0_map(0, gen0, 0x1000, 0x1000), None);

        // BAR1 raw_off must lie within [aligned_off, aligned_off + aligned_len).
        assert_eq!(
            ledger.validate_bar1_map(0, gen0, 0x2000, 0x1000, 0x1fff),
            None
        );
        assert_eq!(
            ledger.validate_bar1_map(0, gen0, 0x2000, 0x1000, 0x3000),
            None
        );
        assert_eq!(ledger.validate_bar1_map(0, gen0, 0x2000, 0, 0x2000), None);

        // FileMappingLedger rejects physical address overflow.
        let mut fm = [None; 2];
        assert_eq!(
            FileMappingLedger::insert_io(&mut fm, 0x10, u64::MAX - 0x10, 0x100, 1, 6),
            Err(false)
        );

        // DmaMapLedger rejects duplicate (alloc_ptr, gpu_id, dev_ptr).
        let mut dm = [None; 4];
        assert!(DmaMapLedger::insert(&mut dm, 0x1000, 1, 0xd1, 0xa1));
        assert!(!DmaMapLedger::insert(&mut dm, 0x1000, 1, 0xd1, 0xa2));

        // AllocLedger skips live tokens on u64 wrap and never returns 0.
        let mut alloc = AllocLedger::new();
        let mut slots = [None; 4];
        let t1 = alloc.insert(&mut slots, 0x1000, 1, 1, 0, false).unwrap();
        assert_eq!(t1, 1);
        alloc.next_token = u64::MAX;
        let t2 = alloc.insert(&mut slots, 0x2000, 1, 1, 0, false).unwrap();
        assert!(t2 != 0 && t2 != t1);
        assert_eq!(alloc.find_live(&slots, t1), 0x1000);
        assert_eq!(alloc.find_live(&slots, t2), 0x2000);
    }

    #[test]
    fn indexed_map_charge_checks_identity_and_preserves_retained_reservations() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 8];
        let a = ledger.insert(&mut slots, 0x1000, 4, 4, 2, true).unwrap();
        let b = ledger.insert(&mut slots, 0x2000, 8, 8, 3, false).unwrap();
        assert_eq!(ledger.retain_live(&mut slots, a), 0x1000);
        assert!(!ledger.mark_freed_and_put(&mut slots, a).destroy);
        let state = (ledger, slots);
        for invalid in [0, u64::MAX, b ^ (1 << 32), 8] {
            assert_eq!(
                ledger.charge_map(&mut slots, invalid, 1, false, 0, 100, 100),
                None
            );
            assert_eq!((ledger, slots), state);
        }
        assert_eq!(ledger.charge_map(&mut slots, b, 4, false, 0, 17, 100), None);
        assert_eq!((ledger, slots), state);
        // A retained freed record still owns its reservation until the last reference drops.
        assert_eq!(
            ledger.charge_map(&mut slots, a, 2, true, 0, 100, 100),
            Some(2)
        );
        ledger.return_map_charge(&mut slots, a, 2, true);
        assert_eq!((ledger, slots), state);
        assert_eq!(ledger.put_token(&mut slots, a).charge, 6);
        ledger.release_charge(6, true);
        let c = ledger.insert(&mut slots, 0x1000, 4, 4, 2, true).unwrap();
        assert_ne!(a, c);
        let state = (ledger, slots);
        assert_eq!(ledger.charge_map(&mut slots, a, 1, true, 0, 100, 100), None);
        assert_eq!((ledger, slots), state);
        assert_eq!(
            ledger.charge_map(&mut slots, c, 3, true, 0, 100, 100),
            Some(2)
        );
        ledger.return_map_charge(&mut slots, c, 2, true);
        ledger.uncharge_detached(1, true);
        assert_eq!((ledger, slots), state);
    }

    #[test]
    fn stale_token_never_names_the_record_that_reuses_its_slot() {
        let mut ledger = AllocLedger::new();
        let mut slots = [None; 2];
        let old = ledger.insert(&mut slots, 0x1000, 1, 1, 0, false).unwrap();
        assert!(ledger.mark_freed_and_put(&mut slots, old).destroy);
        let new = ledger.insert(&mut slots, 0x2000, 1, 1, 0, false).unwrap();
        assert!(new != 0 && new != old);
        assert_eq!(ledger.find_live(&slots, old), 0);
        assert_eq!(ledger.retain_live(&mut slots, old), 0);
        assert_eq!(ledger.mark_freed_and_put(&mut slots, old).ptr, 0);
        assert_eq!(ledger.find_live(&slots, new), 0x2000);
        // Tokens that name no slot are refused.
        assert_eq!(ledger.find_live(&slots, 0), 0);
        assert_eq!(ledger.find_live(&slots, u64::MAX), 0);
    }

    #[test]
    fn dma_maps_of_one_allocation_stay_reachable_after_removals() {
        let mut slots = [None; 8];
        for gpu in 1..=4 {
            assert!(DmaMapLedger::insert(
                &mut slots,
                0x1000,
                gpu,
                0xd0 + gpu as usize,
                0xa0 + gpu as usize
            ));
        }
        assert!(DmaMapLedger::insert(&mut slots, 0x2000, 1, 0xd1, 0xb1));
        assert_eq!(DmaMapLedger::pop_for_dev(&mut slots, 0xd2), 0xa2);
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 3, 0xd3), 0xa3);
        assert_eq!(DmaMapLedger::find(&slots, 0x1000, 4, 0xd4), 0xa4);
        assert_eq!(DmaMapLedger::find(&slots, 0x2000, 1, 0xd1), 0xb1);
        let mut popped = [0; 3];
        for p in &mut popped {
            *p = DmaMapLedger::pop_for_alloc(&mut slots, 0x1000);
        }
        popped.sort_unstable();
        assert_eq!(popped, [0xa1, 0xa3, 0xa4]);
        assert_eq!(DmaMapLedger::pop_for_alloc(&mut slots, 0x1000), 0);
        assert_eq!(DmaMapLedger::find(&slots, 0x2000, 1, 0xd1), 0xb1);
    }

    #[test]
    fn dma_map_visit_matches_physical_slot_order_after_collisions_and_removal() {
        extern crate std;
        use std::vec::Vec;
        fn compare(slots: &[Option<DmaMapRecord>], ptr: usize) {
            let expected: Vec<_> = slots
                .iter()
                .flatten()
                .filter(|r| r.alloc_ptr == ptr && r.dm_ptr != 0)
                .map(|r| r.dm_ptr)
                .collect();
            let mut actual = Vec::new();
            DmaMapLedger::for_each_for_alloc(slots, ptr, |dm| actual.push(dm));
            assert_eq!(actual, expected);
        }
        compare(&[], 0x1000);
        for len in [1, 2, 3, 7, 16, 31] {
            let mut slots = std::vec![None; len];
            let ptr = (1..10000)
                .map(|i| i * 4096)
                .find(|&p| DmaMapLedger::home(len, p) == len - 1)
                .unwrap();
            for i in 0..len {
                let a = if i % 2 == 0 {
                    ptr
                } else {
                    (i + 1) * 8192 + ptr
                };
                assert!(DmaMapLedger::insert(
                    &mut slots,
                    a,
                    i as u32,
                    i + 1,
                    100 + i
                ));
                compare(&slots, ptr);
                compare(&slots, a);
                compare(&slots, usize::MAX);
            }
            let mut grown = std::vec![None; len*2+1];
            assert!(DmaMapLedger::rehash(&slots, &mut grown));
            compare(&grown, ptr);
            while DmaMapLedger::pop_for_alloc(&mut slots, ptr) != 0 {
                compare(&slots, ptr);
                for r in slots.iter().flatten() {
                    compare(&slots, r.alloc_ptr);
                }
            }
            compare(&slots, ptr);
        }
    }

    #[test]
    fn dma_map_rehash_into_a_doubled_table_keeps_every_record() {
        // Fill a 64-slot table past half (the kernel wrapper grows at half), then double it.
        let ptr = |i: usize| 0x1000 * (i + 1);
        let mut old = [None; 64];
        for i in 0..40 {
            assert!(DmaMapLedger::insert(
                &mut old,
                ptr(i),
                (i % 3) as u32,
                0xd1,
                ptr(i) + 1
            ));
        }
        let mut new = [None; 128];
        assert!(DmaMapLedger::rehash(&old, &mut new));
        assert_eq!(new.iter().flatten().count(), 40);
        for i in 0..40 {
            assert_eq!(
                DmaMapLedger::find(&new, ptr(i), (i % 3) as u32, 0xd1),
                ptr(i) + 1
            );
        }
        assert_eq!(DmaMapLedger::find(&new, ptr(40), 0, 0xd1), 0);
        // A table too small for the records is refused.
        let mut small = [None; 32];
        assert!(!DmaMapLedger::rehash(&old, &mut small));
    }

    #[test]
    fn dma_map_full_table_refuses_insert_and_every_walk_ends() {
        // No empty slot: insert must refuse, and find, pop_for_alloc and remove_at must end.
        let ptr = |i: usize| 0x1000 * (i + 1);
        let mut slots = [None; 8];
        for i in 0..8 {
            assert!(DmaMapLedger::insert(
                &mut slots,
                ptr(i),
                1,
                0xd1,
                ptr(i) + 1
            ));
        }
        assert!(!DmaMapLedger::insert(
            &mut slots,
            ptr(8),
            1,
            0xd1,
            ptr(8) + 1
        ));
        assert_eq!(DmaMapLedger::find(&slots, ptr(8), 1, 0xd1), 0);
        assert_eq!(DmaMapLedger::pop_for_alloc(&mut slots, ptr(8)), 0);
        for i in 0..8 {
            assert_eq!(DmaMapLedger::find(&slots, ptr(i), 1, 0xd1), ptr(i) + 1);
        }
        assert_eq!(DmaMapLedger::pop_for_alloc(&mut slots, ptr(3)), ptr(3) + 1);
        for i in (0..8).filter(|&i| i != 3) {
            assert_eq!(DmaMapLedger::find(&slots, ptr(i), 1, 0xd1), ptr(i) + 1);
        }
        assert_ne!(DmaMapLedger::pop_for_dev(&mut slots, 0xd1), 0);
        assert_eq!(slots.iter().flatten().count(), 6);
    }

    /// Issue #412: one RM host allocation and one DMA map per 1 MiB buffer, 9,000 of them. A lookup
    /// must not walk every record, so 10x the records may not cost 4x the time per insert or find.
    /// Wall-clock timing is not reliable on a loaded runner, so run it on its own:
    /// `cargo test -p nv-rs-core --release --lib insert_and_find_cost -- --ignored`.
    #[test]
    #[ignore = "wall-clock timing; run with --ignored"]
    fn insert_and_find_cost_does_not_grow_with_the_record_count() {
        extern crate std;
        use std::time::{Duration, Instant};
        use std::vec;
        use std::vec::Vec;
        const OPS: usize = 1000;
        fn best(mut f: impl FnMut()) -> Duration {
            (0..5)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed()
                })
                .min()
                .unwrap()
        }
        let ptr = |i: usize| 0x1_0000_0000 + i * 0x40;
        let measure = |n: usize| {
            let mut ledger = AllocLedger::new();
            let mut slots = vec![None; n + OPS];
            let mut dmas = vec![None; 2 * (n + OPS)];
            let tokens: Vec<u64> = (0..n)
                .map(|i| {
                    assert!(DmaMapLedger::insert(&mut dmas, ptr(i), 1, 0xd1, ptr(i) + 1));
                    ledger
                        .insert(&mut slots, ptr(i), 256, 256, 0, false)
                        .unwrap()
                })
                .collect();
            // Copies are made and dropped outside the timed part, which is O(n) by itself.
            let mut copies: Vec<_> = (0..5)
                .map(|_| (ledger, slots.clone(), dmas.clone()))
                .collect();
            let mut used = Vec::new();
            let insert = best(|| {
                let (mut l, mut s, mut d) = copies.pop().unwrap();
                for i in n..n + OPS {
                    assert!(l.insert(&mut s, ptr(i), 256, 256, 0, false).is_some());
                    assert!(DmaMapLedger::insert(&mut d, ptr(i), 1, 0xd1, ptr(i) + 1));
                }
                used.push((s, d));
            });
            let find = best(|| {
                for k in 0..OPS {
                    let i = k * 7919 % n;
                    assert_eq!(ledger.find_live(&slots, tokens[i]), ptr(i));
                    assert_eq!(DmaMapLedger::find(&dmas, ptr(i), 1, 0xd1), ptr(i) + 1);
                    assert_eq!(DmaMapLedger::find(&dmas, ptr(n + k), 1, 0xd1), 0);
                }
            });
            (insert, find)
        };
        let (small_insert, small_find) = measure(1000);
        let (large_insert, large_find) = measure(10_000);
        let ratio = |large: Duration, small: Duration| large.as_secs_f64() / small.as_secs_f64();
        let (ri, rf) = (
            ratio(large_insert, small_insert),
            ratio(large_find, small_find),
        );
        std::println!("1,000 -> 10,000 records: insert x{ri:.2} ({small_insert:?} -> {large_insert:?}), find x{rf:.2} ({small_find:?} -> {large_find:?})");
        assert!(ri < 4.0 && rf < 4.0, "insert x{ri:.2}, find x{rf:.2}");
    }

    #[test]
    fn dma_map_ledger_enforces_non_coherent_bounced_exclusivity() {
        let mut slots = [None; 16];
        let alloc_a = 0x1000usize;
        let alloc_b = 0x2000usize;

        // Multi-GPU coherent/direct mappings (`needs_sync = false`) share freely.
        assert!(DmaMapLedger::can_admit(&slots, alloc_a, 0, false));
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_a, 1, 0xd1, 0xa1, false),
            Ok(())
        );
        assert!(DmaMapLedger::can_admit(&slots, alloc_a, 0, false));
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_a, 2, 0xd2, 0xa2, false),
            Ok(())
        );

        // With coherent mappings present, a non-coherent/bounced mapping is rejected.
        assert!(!DmaMapLedger::can_admit(&slots, alloc_a, 0, true));
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_a, 3, 0xd3, 0xa3, true),
            Err(DmaMapInsertError::Conflict)
        );
        // Upgrading an existing mapping to `needs_sync` also fails while another GPU is mapped.
        assert!(!DmaMapLedger::can_admit(&slots, alloc_a, 0xa1, true));
        assert!(!DmaMapLedger::mark_needs_sync(&mut slots, alloc_a, 1, 0xd1));

        // Removing the second GPU leaves a single mapping, which can now transition to bounced.
        assert_eq!(DmaMapLedger::remove(&mut slots, alloc_a, 2, 0xd2), 0xa2);
        assert!(DmaMapLedger::can_admit(&slots, alloc_a, 0xa1, true));
        assert!(DmaMapLedger::mark_needs_sync(&mut slots, alloc_a, 1, 0xd1));

        // Once a bounced mapping is active, neither coherent nor bounced peers may join.
        assert!(!DmaMapLedger::can_admit(&slots, alloc_a, 0, false));
        assert!(!DmaMapLedger::can_admit(&slots, alloc_a, 0, true));
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_a, 2, 0xd2, 0xa2, false),
            Err(DmaMapInsertError::Conflict)
        );
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_a, 3, 0xd3, 0xa3, true),
            Err(DmaMapInsertError::Conflict)
        );
        // The same sole bounced mapping may re-confirm `mark_needs_sync` for additional pages.
        assert!(DmaMapLedger::mark_needs_sync(&mut slots, alloc_a, 1, 0xd1));

        // An unrelated allocation is unaffected and can admit its own bounced mapping.
        assert!(DmaMapLedger::can_admit(&slots, alloc_b, 0, true));
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_b, 2, 0xd2, 0xb2, true),
            Ok(())
        );

        // Rehash preserves `needs_sync`, so exclusivity holds after growth.
        let mut grown = [None; 32];
        assert!(DmaMapLedger::rehash(&slots, &mut grown));
        assert!(!DmaMapLedger::can_admit(&grown, alloc_a, 0, false));
        assert!(!DmaMapLedger::can_admit(&grown, alloc_b, 0, false));
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut grown, alloc_b, 1, 0xd1, 0xb1, false),
            Err(DmaMapInsertError::Conflict)
        );

        // Removing the bounced mapping restores multi-GPU coherent admissibility.
        assert_eq!(DmaMapLedger::pop_for_dev(&mut grown, 0xd1), 0xa1);
        assert!(DmaMapLedger::can_admit(&grown, alloc_a, 0, false));
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut grown, alloc_a, 2, 0xd2, 0xa2, false),
            Ok(())
        );
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut grown, alloc_a, 3, 0xd3, 0xa3, false),
            Ok(())
        );
    }

    #[test]
    fn dma_map_ledger_tracks_has_any_needs_sync_entry_at_and_record_pops() {
        let mut slots = [None; 16];
        let alloc_a = 0x1000usize;
        let alloc_b = 0x2000usize;

        assert!(!DmaMapLedger::has_any_needs_sync(&slots));
        assert_eq!(DmaMapLedger::entry_at(&slots, 0), None);
        assert_eq!(DmaMapLedger::entry_at(&slots, 999), None);

        // Coherent mappings leave `has_any_needs_sync` false.
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_a, 1, 0xd1, 0xa1, false),
            Ok(())
        );
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_b, 2, 0xd2, 0xb2, false),
            Ok(())
        );
        assert!(!DmaMapLedger::has_any_needs_sync(&slots));

        // Active entries are discoverable via `entry_at` over `0..slots.len()`.
        let mut seen = [0usize; 2];
        let mut n_seen = 0usize;
        for i in 0..slots.len() {
            if let Some(rec) = DmaMapLedger::entry_at(&slots, i) {
                assert!(!rec.needs_sync);
                seen[n_seen] = rec.dm_ptr;
                n_seen += 1;
            }
        }
        assert_eq!(n_seen, 2);
        assert!(seen.contains(&0xa1) && seen.contains(&0xb2));

        // Upgrading `alloc_b` transitions `false -> true` once; repeat call is idempotent (`Some(false)`).
        assert_eq!(
            DmaMapLedger::mark_needs_sync_checked(&mut slots, alloc_b, 2, 0xd2),
            Some(true)
        );
        assert!(DmaMapLedger::has_any_needs_sync(&slots));
        assert_eq!(
            DmaMapLedger::mark_needs_sync_checked(&mut slots, alloc_b, 2, 0xd2),
            Some(false)
        );

        // Unwinding `needs_sync` transitions `true -> false` once, restores coherent sharing,
        // and is idempotent (`Some(false)`) when already false (`None` when absent).
        assert_eq!(
            DmaMapLedger::clear_needs_sync_checked(&mut slots, alloc_b, 2, 0xd2),
            Some(true)
        );
        assert!(!DmaMapLedger::has_any_needs_sync(&slots));
        assert_eq!(
            DmaMapLedger::clear_needs_sync_checked(&mut slots, alloc_b, 2, 0xd2),
            Some(false)
        );
        assert_eq!(
            DmaMapLedger::clear_needs_sync_checked(&mut slots, alloc_b, 99, 0xd9),
            None
        );
        assert!(DmaMapLedger::can_admit(&slots, alloc_b, 0, false));
        // Re-mark `needs_sync` to continue testing removal of a bounced record below.
        assert_eq!(
            DmaMapLedger::mark_needs_sync_checked(&mut slots, alloc_b, 2, 0xd2),
            Some(true)
        );
        assert!(DmaMapLedger::has_any_needs_sync(&slots));

        // Removing the bounced record via `pop_for_dev_record` reports `needs_sync == true`
        // and clears `has_any_needs_sync`.
        let popped = DmaMapLedger::pop_for_dev_record(&mut slots, 0xd2).unwrap();
        assert_eq!(popped.alloc_ptr, alloc_b);
        assert_eq!(popped.dm_ptr, 0xb2);
        assert!(popped.needs_sync);
        assert!(!DmaMapLedger::has_any_needs_sync(&slots));

        // Insert another bounced mapping and verify `remove_record` and `pop_for_alloc_record`.
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_b, 2, 0xd2, 0xb3, true),
            Ok(())
        );
        assert!(DmaMapLedger::has_any_needs_sync(&slots));
        let rem = DmaMapLedger::remove_record(&mut slots, alloc_b, 2, 0xd2).unwrap();
        assert_eq!(rem.dm_ptr, 0xb3);
        assert!(rem.needs_sync);
        assert!(!DmaMapLedger::has_any_needs_sync(&slots));

        let rem_a = DmaMapLedger::pop_for_alloc_record(&mut slots, alloc_a).unwrap();
        assert_eq!(rem_a.dm_ptr, 0xa1);
        assert!(!rem_a.needs_sync);
        assert!(!DmaMapLedger::has_any_needs_sync(&slots));

        // Exercise `pop_for_alloc_record` on a sync-required record and verify it preserves
        // `needs_sync == true` while clearing `has_any_needs_sync`.
        assert_eq!(
            DmaMapLedger::insert_with_sync(&mut slots, alloc_b, 3, 0xd3, 0xb4, true),
            Ok(())
        );
        assert!(DmaMapLedger::has_any_needs_sync(&slots));
        let rem_b_sync = DmaMapLedger::pop_for_alloc_record(&mut slots, alloc_b).unwrap();
        assert_eq!(rem_b_sync.dm_ptr, 0xb4);
        assert!(rem_b_sync.needs_sync);
        assert!(!DmaMapLedger::has_any_needs_sync(&slots));
    }
}

/// One-shot per-file mmap context record owned by [`FileMappingLedger`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileMappingRecord {
    pub owner: u64,
    pub alloc_ptr: usize,
    pub page_index: u64,
    pub io_phys: u64,
    pub io_bytes: u64,
    pub protection: u32,
    pub caching: u32,
    pub is_io: bool,
}

/// Pure `#![no_std]` one-shot per-file mapping context ledger replacing
/// `struct nv_rs_rmapi_mapping` inside `struct nv_rs_rmapi_file` in `rmapi_node.c`.
pub struct FileMappingLedger;

impl FileMappingLedger {
    /// Attaches a system-memory allocation mapping context to `owner`.
    /// Returns `Err(true)` if `owner` already has a mapping context (`STATE_IN_USE`),
    /// or `Err(false)` if `slots` is full and must be grown.
    pub fn insert_alloc(
        slots: &mut [Option<FileMappingRecord>],
        owner: u64,
        alloc_ptr: usize,
        page_index: u64,
        protection: u32,
        caching: u32,
        area_size: u64,
    ) -> Result<(), bool> {
        if owner == 0 || alloc_ptr == 0 {
            return Err(false);
        }
        if slots.iter().flatten().any(|r| r.owner == owner) {
            return Err(true);
        }
        let slot = slots.iter_mut().find(|s| s.is_none()).ok_or(false)?;
        *slot = Some(FileMappingRecord {
            owner,
            alloc_ptr,
            page_index,
            io_phys: 0,
            io_bytes: area_size,
            protection,
            caching,
            is_io: false,
        });
        Ok(())
    }

    /// Attaches a BAR0/BAR1 IO mapping context to `owner`.
    /// Returns `Err(true)` if `owner` already has a mapping context (`STATE_IN_USE`),
    /// or `Err(false)` if `slots` is full and must be grown.
    pub fn insert_io(
        slots: &mut [Option<FileMappingRecord>],
        owner: u64,
        io_phys: u64,
        io_bytes: u64,
        protection: u32,
        caching: u32,
    ) -> Result<(), bool> {
        if owner == 0 || io_bytes == 0 || io_phys.checked_add(io_bytes).is_none() {
            return Err(false);
        }
        if slots.iter().flatten().any(|r| r.owner == owner) {
            return Err(true);
        }
        let slot = slots.iter_mut().find(|s| s.is_none()).ok_or(false)?;
        *slot = Some(FileMappingRecord {
            owner,
            alloc_ptr: 0,
            page_index: 0,
            io_phys,
            io_bytes,
            protection,
            caching,
            is_io: true,
        });
        Ok(())
    }

    /// Attaches a scatter-gather BAR1 IO mapping context (`scatter_ptr` owned by C,
    /// `io_bytes` total aligned span) to `owner`.
    /// Returns `Err(true)` if `owner` already has a mapping context (`STATE_IN_USE`),
    /// or `Err(false)` if `slots` is full and must be grown.
    pub fn insert_io_scatter(
        slots: &mut [Option<FileMappingRecord>],
        owner: u64,
        scatter_ptr: usize,
        io_bytes: u64,
        protection: u32,
        caching: u32,
    ) -> Result<(), bool> {
        if owner == 0 || scatter_ptr == 0 || io_bytes == 0 {
            return Err(false);
        }
        if slots.iter().flatten().any(|r| r.owner == owner) {
            return Err(true);
        }
        let slot = slots.iter_mut().find(|s| s.is_none()).ok_or(false)?;
        *slot = Some(FileMappingRecord {
            owner,
            alloc_ptr: scatter_ptr,
            page_index: 0,
            io_phys: 0,
            io_bytes,
            protection,
            caching,
            is_io: true,
        });
        Ok(())
    }

    pub fn get(slots: &[Option<FileMappingRecord>], owner: u64) -> Option<FileMappingRecord> {
        slots.iter().flatten().find(|r| r.owner == owner).copied()
    }

    pub fn remove(
        slots: &mut [Option<FileMappingRecord>],
        owner: u64,
    ) -> Option<FileMappingRecord> {
        for slot in slots.iter_mut() {
            if let Some(rec) = *slot {
                if rec.owner == owner {
                    *slot = None;
                    return Some(rec);
                }
            }
        }
        None
    }
}

/// Maximum RMAPI GPU minor slots (matching `NV_RS_RMAPI_MAX_GPUS`).
pub const MAX_GPU_SLOTS: usize = 32;

/// Pure `#![no_std]` per-minor GPU slot lifecycle, generation, BAR bounds, and NUMA state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuSlotState {
    pub live: bool,
    pub generation: u32,
    pub gpu_id: u32,
    pub bar0: u64,
    pub bar0_size: u64,
    pub bar1: u64,
    pub bar1_size: u64,
    pub numa_status: i32,
}

pub struct GpuSlotLedger {
    slots: [GpuSlotState; MAX_GPU_SLOTS],
}

impl Default for GpuSlotLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuSlotLedger {
    pub const fn new() -> Self {
        const EMPTY: GpuSlotState = GpuSlotState {
            live: false,
            generation: 0,
            gpu_id: 0,
            bar0: 0,
            bar0_size: 0,
            bar1: 0,
            bar1_size: 0,
            numa_status: 0,
        };
        Self {
            slots: [EMPTY; MAX_GPU_SLOTS],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn activate(
        &mut self,
        minor: usize,
        gpu_id: u32,
        bar0: u64,
        bar0_size: u64,
        bar1: u64,
        bar1_size: u64,
    ) -> Option<u32> {
        let s = self.slots.get_mut(minor)?;
        s.gpu_id = gpu_id;
        s.bar0 = bar0;
        s.bar0_size = bar0_size;
        s.bar1 = bar1;
        s.bar1_size = bar1_size;
        s.numa_status = 0;
        s.live = true;
        Some(s.generation)
    }

    pub fn deactivate(&mut self, minor: usize) -> Option<u32> {
        let s = self.slots.get_mut(minor)?;
        if !s.live {
            return None;
        }
        s.live = false;
        s.generation = s.generation.wrapping_add(1);
        Some(s.generation)
    }

    #[inline]
    pub fn is_live_gen(&self, minor: usize, generation: u32) -> bool {
        self.slots
            .get(minor)
            .is_some_and(|s| s.live && s.generation == generation)
    }

    #[inline]
    pub fn generation(&self, minor: usize) -> u32 {
        self.slots.get(minor).map_or(0, |s| s.generation)
    }

    pub fn set_numa_status(&mut self, minor: usize, status: i32) -> bool {
        let Some(s) = self.slots.get_mut(minor) else {
            return false;
        };
        if !s.live {
            return false;
        }
        s.numa_status = status;
        true
    }

    pub fn numa_status(&self, minor: usize) -> i32 {
        self.slots
            .get(minor)
            .filter(|s| s.live)
            .map_or(0, |s| s.numa_status)
    }

    pub fn validate_bar0_map(
        &self,
        minor: usize,
        generation: u32,
        offset: u64,
        length: u64,
    ) -> Option<u64> {
        let s = self.slots.get(minor)?;
        if !s.live
            || s.generation != generation
            || s.bar0 == 0
            || length == 0
            || offset > s.bar0_size
            || length > s.bar0_size - offset
        {
            return None;
        }
        let start = s.bar0.checked_add(offset)?;
        start.checked_add(length)?;
        Some(start)
    }

    pub fn validate_bar1_map(
        &self,
        minor: usize,
        generation: u32,
        aligned_off: u64,
        aligned_len: u64,
        raw_off: u64,
    ) -> Option<(u64, u64)> {
        let s = self.slots.get(minor)?;
        if !s.live
            || s.generation != generation
            || s.bar1 == 0
            || aligned_len == 0
            || aligned_off > s.bar1_size
            || aligned_len > s.bar1_size - aligned_off
            || raw_off < aligned_off
            || raw_off - aligned_off >= aligned_len
        {
            return None;
        }
        let aligned_phys = s.bar1.checked_add(aligned_off)?;
        aligned_phys.checked_add(aligned_len)?;
        let raw_phys = s.bar1.checked_add(raw_off)?;
        Some((aligned_phys, raw_phys))
    }
}

/// Pure `#![no_std]` ring-deque page-pool ledger replacing `LIST_HEAD(nv_rs_sysmem_pool)`,
/// `nv_rs_sysmem_pool_pages`, and `LIST_HEAD(reclaim)` in `kernel-open/nvidia/rmapi_node.c` (#142).
///
/// Preserves O(1) LIFO hot-cache pops (`pop_hot`) and O(1) FIFO oldest-page trims
/// (`pop_cold_for_trim`) without any Linux `struct list_head` manipulation in C.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SysmemPagePool {
    head: usize,
    count: usize,
}

impl SysmemPagePool {
    pub const fn new() -> Self {
        Self { head: 0, count: 0 }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn reset(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    /// Pushes `page` to the hot (tail) end of the pool.
    /// Returns `Err(false)` if `page == 0`, or `Err(true)` if `slots` is full and must grow.
    pub fn push(&mut self, slots: &mut [usize], page: usize) -> Result<(), bool> {
        if page == 0 {
            return Err(false);
        }
        let cap = slots.len();
        if cap == 0 || self.count >= cap {
            return Err(true);
        }
        let idx = (self.head + self.count) % cap;
        slots[idx] = page;
        self.count += 1;
        Ok(())
    }

    /// Linearizes active ring entries from `old` into `new[0..count]` and resets `head = 0`.
    pub fn repack(&mut self, old: &[usize], new: &mut [usize]) -> bool {
        if new.len() < self.count {
            return false;
        }
        let old_cap = old.len();
        if self.count > 0 && old_cap == 0 {
            return false;
        }
        for (dst_idx, dst) in new.iter_mut().take(self.count).enumerate() {
            let src_idx = (self.head + dst_idx) % old_cap;
            *dst = core::hint::black_box(old[src_idx]);
        }
        self.head = 0;
        true
    }

    /// Pops the most recently pushed (hot-cache) page from the tail.
    pub fn pop_hot(&mut self, slots: &mut [usize]) -> Option<usize> {
        let cap = slots.len();
        if self.count == 0 || cap == 0 {
            return None;
        }
        self.count -= 1;
        let idx = (self.head + self.count) % cap;
        let page = slots[idx];
        slots[idx] = 0;
        if self.count == 0 {
            self.head = 0;
        }
        Some(page)
    }

    /// Takes at most limit hot pages, in the same LIFO order as pop_hot.
    /// The callback consumes each owned page exactly once. The caller holds
    /// the pool lock and clears the pages before exposing them to users.
    pub fn pop_hot_batch(
        &mut self,
        slots: &mut [usize],
        limit: usize,
        mut take: impl FnMut(usize),
    ) -> usize {
        let n = self.count.min(limit);
        let cap = slots.len();
        if n == 0 || cap == 0 {
            return 0;
        }
        let mut idx = (self.head + self.count - 1) % cap;
        for _ in 0..n {
            let page = slots[idx];
            slots[idx] = 0;
            take(page);
            idx = if idx == 0 { cap - 1 } else { idx - 1 };
        }
        self.count -= n;
        if self.count == 0 {
            self.head = 0;
        }
        n
    }

    /// Evicts one oldest (cold) page from the head while `self.count > retain`.
    pub fn pop_cold_for_trim(&mut self, slots: &mut [usize], retain: usize) -> Option<usize> {
        let cap = slots.len();
        if self.count <= retain || cap == 0 {
            return None;
        }
        let page = slots[self.head];
        slots[self.head] = 0;
        self.head = (self.head + 1) % cap;
        self.count -= 1;
        if self.count == 0 {
            self.head = 0;
        }
        Some(page)
    }
}

/// The two attribute changes `rmapi_node.c` makes to the kernel mapping of one allocation's pages
/// (`set_pages_array_uc` or `set_pages_array_wc` / `set_pages_array_wb` on x86). Each returns
/// `false` when it failed.
pub trait SysmemPageAttrs {
    fn set_uncached(&mut self) -> bool;
    fn set_write_back(&mut self) -> bool;
}

/// What became of the kernel mapping of a new allocation RM does not want cached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysmemUncached {
    /// The kernel mapping is uncached; user and kernel mappings carry the allocation's cache type.
    Uncached,
    /// The change failed and was undone: the allocation stays cached everywhere.
    Cached,
    /// The change failed and could not be undone, so part of the pages may still be uncached:
    /// they are never mapped cached, pooled or freed.
    Leak,
}

/// `nv_set_memory_type(at, NV_MEMORY_UNCACHED)`, which the original's `nv_alloc_system_pages`
/// applies to every allocation that is not `NV_MEMORY_CACHED` (580.178.04 nv-vm.c:583-584,
/// nv-vm.c:106-128). The original ignores the result. Here a failure is undone, because
/// `set_pages_array_uc` can fail after it changed the attribute of some pages (it releases only
/// the memtype reservations), and a cached user mapping must not alias an uncached page.
pub fn sysmem_make_uncached(attrs: &mut impl SysmemPageAttrs) -> SysmemUncached {
    if attrs.set_uncached() {
        SysmemUncached::Uncached
    } else if attrs.set_write_back() {
        SysmemUncached::Cached
    } else {
        SysmemUncached::Leak
    }
}

/// `nv_set_memory_type(at, NV_MEMORY_WRITEBACK)` before the original frees the pages of an
/// allocation that is not cached (580.178.04 nv-vm.c:619-620). `true`: the pages may go back to
/// the page pool or the page allocator. `false`: their attribute could not be restored and they
/// are leaked.
pub fn sysmem_may_release(kernel_uc: bool, attrs: &mut impl SysmemPageAttrs) -> bool {
    !kernel_uc || attrs.set_write_back()
}

/// The memory type the class 0x71 ioctl pre-pin uses for kernel and user mappings of a range.
/// It comes from the user mappings of this driver's system memory that contain the range.
///
/// The original pins the range (os_lock_user_pages, 580.178.04 os-mlock.c:216-309) without looking at what maps it,
/// and gives every pinned range `NV_MEMORY_UNCACHED` (nv_register_user_pages, nv.c:3390), so its kernel mapping is
/// `PAGE_KERNEL_NOCACHE` (nv_alloc_kernel_mapping, nv.c:3762-3763) even over write-back pages. Here a range gets the
/// memory type of the user mappings it was pinned through, and a range whose pages are not all mapped with one type
/// is refused.
///
/// The pages' attribute in the kernel's linear mapping stays their allocation's: write-combined (WC) for a
/// write-combined allocation when x86 PAT is active (`set_pages_array_wc`), or uncached (UC-) for an uncached
/// allocation (and for write-combined when PAT is unavailable, as the original's
/// `nv_set_memory_type(at, NV_MEMORY_UNCACHED)` makes it for every type but `NV_MEMORY_CACHED`, 580.178.04
/// nv-vm.c:583-584; 620.73.04 nv-vm.c:1056-1058). The pinned record changes only its own mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinnedRangeCache {
    /// No byte lies in a user mapping of an allocation whose kernel mapping was made uncached: cached mappings.
    Cached,
    /// Every byte lies in uncached (UC-) user mappings: uncached kernel and user mappings.
    Uncached,
    /// Every byte lies in write-combined user mappings: write-combined kernel and user mappings, the type of the user
    /// mappings the range was pinned through.
    WriteCombined,
    /// Any other mix of write-back, uncached and write-combined memory: one mapping type for the range would alias
    /// some of its pages with a second type. The import is refused with NV_ERR_INVALID_ADDRESS, the status of a range
    /// os_lock_user_pages cannot pin (os-mlock.c:298-304).
    Mixed,
}

impl PinnedRangeCache {
    /// From the length of the pinned range and the bytes of it inside uncached (`uncached_bytes`) and write-combined
    /// (`write_combined_bytes`) user mappings of this driver's allocations ([`pinned_area_bytes`] summed over the
    /// areas of the range, which do not overlap).
    pub const fn of(range_bytes: u64, uncached_bytes: u64, write_combined_bytes: u64) -> Self {
        match (uncached_bytes, write_combined_bytes) {
            (0, 0) => Self::Cached,
            (uncached, 0) if uncached == range_bytes => Self::Uncached,
            (0, write_combined) if write_combined == range_bytes => Self::WriteCombined,
            _ => Self::Mixed,
        }
    }

    /// The `NV_MEMORY_*` cache type the pinned record keeps (`os/nv_memory_type.h:30-32`: `CACHED` 0, `UNCACHED` 1,
    /// `WRITECOMBINED` 2); `None` for a refused range.
    pub const fn memory_type(self) -> Option<u32> {
        match self {
            Self::Cached => Some(0),
            Self::Uncached => Some(1),
            Self::WriteCombined => Some(2),
            Self::Mixed => None,
        }
    }
}

/// The bytes of the pinned range `[start, end)` inside the user area `[vm_start, vm_end)`.
pub const fn pinned_area_bytes(start: u64, end: u64, vm_start: u64, vm_end: u64) -> u64 {
    let low = if start > vm_start { start } else { vm_start };
    let high = if end < vm_end { end } else { vm_end };
    high.saturating_sub(low)
}

/// The allocations of this driver held by the class 0x71 ioctl pre-pin.
/// `nv_rs_rmapi_pin_scan` gathers them from the user mappings in the range.
/// The record takes one reference to each allocation and drops it when the record is destroyed.
///
/// The original keeps no such list: its record holds only the page references (os_lock_user_pages, 580.178.04
/// os-mlock.c:216-309; 620.73.04 os-mlock.c:231-322). Here the record holds the allocations it was pinned through, so
/// none restores write-back, pools or frees its pages while the record maps them, and it holds each of them once:
///
/// - an allocation whose user mapping is split into several areas (`mprotect` of part of it, a second `mmap` of it
///   next to it) counts once, however many of its areas the range covers;
/// - a user mapping of pinned user pages counts for the allocations that record holds, never for the record itself, so
///   a record never holds another record and teardown never recurses. An allocation reached through several such
///   mappings, or through one of them and a mapping of its own, counts once.
///
/// Counting every area of every mapping instead held an allocation once per area: a range across two areas of one
/// mapping held it twice, and a record pinned through two areas of a mapping of that record held it four times, the
/// list doubling with every level while the pinned pages stayed few.
///
/// Both sets are sorted and live in the caller's storage, whose length is the bound: a range that lies in user mappings
/// of more allocations than that, or would hold more than that, is refused ([`PinnedSourcesFull`]). The list a record
/// keeps, the uses it takes and the work to gather them stay bounded by it.
pub struct PinnedSources<'a> {
    /// The allocations whose user mappings the range lies in, pinned records included: an allocation seen again is
    /// not looked at twice.
    owners: &'a mut [usize],
    owner_count: usize,
    /// What the record holds: allocations, never pinned records.
    sources: &'a mut [usize],
    source_count: usize,
}

/// A pinned range would lie in user mappings of more allocations, or hold more, than [`PinnedSources`] has room for.
/// The ioctl pre-pin refuses it with NV_ERR_INSUFFICIENT_RESOURCES (0x1a, "Ran out of a critical
/// resource, other than memory", nvstatuscodes.h:55 in 580.178.04 and 620.73.04).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedSourcesFull;

impl<'a> PinnedSources<'a> {
    /// The sets `owners[..owner_count]` and `sources[..source_count]` as earlier calls left them (both empty at
    /// first). `None` if a count exceeds its storage.
    pub fn new(
        owners: &'a mut [usize],
        owner_count: usize,
        sources: &'a mut [usize],
        source_count: usize,
    ) -> Option<Self> {
        if owner_count > owners.len() || source_count > sources.len() {
            return None;
        }
        Some(Self {
            owners,
            owner_count,
            sources,
            source_count,
        })
    }

    /// One user area of the range, which maps the allocation `owner`. `held`: what a record pinned through the area
    /// holds for it, `[owner]` for an allocation, or the allocations a pinned record holds for a mapping of that
    /// record. An owner already seen adds nothing.
    pub fn add_area(&mut self, owner: usize, held: &[usize]) -> Result<(), PinnedSourcesFull> {
        if !sorted_insert(self.owners, &mut self.owner_count, owner)? {
            return Ok(());
        }
        for &source in held {
            sorted_insert(self.sources, &mut self.source_count, source)?;
        }
        Ok(())
    }

    /// How many allocations the range lies in user mappings of.
    pub fn owner_count(&self) -> usize {
        self.owner_count
    }

    /// What the record holds, each allocation once.
    pub fn sources(&self) -> &[usize] {
        &self.sources[..self.source_count]
    }
}

/// Inserts `value` into the sorted set `set[..*len]`: `Ok(true)` if it was added, `Ok(false)` if it was there already.
fn sorted_insert(
    set: &mut [usize],
    len: &mut usize,
    value: usize,
) -> Result<bool, PinnedSourcesFull> {
    let position = match set[..*len].binary_search(&value) {
        Ok(_) => return Ok(false),
        Err(position) => position,
    };
    if *len == set.len() {
        return Err(PinnedSourcesFull);
    }
    let mut index = *len;
    while index > position {
        // `black_box` keeps LLVM from turning the shift into a `memmove` call (tools/check_kernel_module.py).
        set[index] = core::hint::black_box(set[index - 1]);
        index -= 1;
    }
    set[position] = value;
    *len += 1;
    Ok(true)
}

#[cfg(test)]
mod pinned_range_tests {
    use super::*;

    const PAGE: u64 = 4096;

    /// What a user area of the range maps: memory that is no user mapping of an allocation of this node with an
    /// uncached kernel mapping (anonymous memory, a cached allocation), or an uncached or write-combined user mapping
    /// of one.
    #[derive(Clone, Copy, Debug)]
    enum Area {
        WriteBack,
        Uncached,
        WriteCombined,
    }
    use Area::{Uncached as Uc, WriteBack as Wb, WriteCombined as Wc};

    /// The decision for the range of `pages` from `start`, over `areas` laid end to end from `start`, each
    /// (pages, what it maps), summed per type as `nv_rs_rmapi_pin_scan` sums them.
    fn decide(start: u64, pages: u64, areas: &[(u64, Area)]) -> PinnedRangeCache {
        let end = start + pages * PAGE;
        let (mut vm_start, mut uncached, mut write_combined) = (start, 0, 0);
        for &(area_pages, area) in areas {
            let vm_end = vm_start + area_pages * PAGE;
            let bytes = pinned_area_bytes(start, end, vm_start, vm_end);
            match area {
                Wb => {}
                Uc => uncached += bytes,
                Wc => write_combined += bytes,
            }
            vm_start = vm_end;
        }
        PinnedRangeCache::of(pages * PAGE, uncached, write_combined)
    }

    #[test]
    fn range_inside_one_uncached_mapping_is_mapped_uncached() {
        assert_eq!(
            decide(0x10_0000, 16, &[(16, Uc)]),
            PinnedRangeCache::Uncached
        );
        // a range inside a larger mapping counts only its own pages
        assert_eq!(
            pinned_area_bytes(
                0x10_0000 + PAGE,
                0x10_0000 + 3 * PAGE,
                0x10_0000,
                0x10_0000 + 16 * PAGE
            ),
            2 * PAGE
        );
        // two uncached allocations side by side
        assert_eq!(
            decide(0x10_0000, 32, &[(16, Uc), (16, Uc)]),
            PinnedRangeCache::Uncached
        );
    }

    /// CodeRabbit on #388: a range pinned through write-combined user mappings gets write-combined mappings, the type
    /// of those source mappings, not uncached ones.
    #[test]
    fn range_inside_write_combined_mappings_is_mapped_write_combined() {
        assert_eq!(
            decide(0x10_0000, 16, &[(16, Wc)]),
            PinnedRangeCache::WriteCombined
        );
        assert_eq!(
            decide(0x10_0000, 1, &[(1, Wc)]),
            PinnedRangeCache::WriteCombined
        );
        // two write-combined allocations side by side
        assert_eq!(
            decide(0x10_0000, 32, &[(16, Wc), (16, Wc)]),
            PinnedRangeCache::WriteCombined
        );
    }

    #[test]
    fn range_of_write_back_memory_stays_cached() {
        assert_eq!(
            decide(0x10_0000, 16, &[(8, Wb), (8, Wb)]),
            PinnedRangeCache::Cached
        );
    }

    /// CodeRabbit on #388: a range across an uncached mapping and ordinary write-back memory must not get one
    /// mapping type for the whole range. Either order, one page of overlap or many.
    #[test]
    fn range_across_uncached_and_write_back_memory_is_refused() {
        for areas in [
            &[(16, Wb), (16, Uc)][..],
            &[(16, Uc), (16, Wb)][..],
            &[(31, Wb), (1, Uc)][..],
            &[(1, Uc), (30, Wb), (1, Uc)][..],
        ] {
            assert_eq!(
                decide(0x10_0000, 32, areas),
                PinnedRangeCache::Mixed,
                "{areas:?}"
            );
        }
    }

    /// CodeRabbit on #388: write-combined memory shares a pinned range with neither write-back nor uncached memory.
    /// Either order, one page of overlap or many, and all three types in one range.
    #[test]
    fn range_across_write_combined_and_other_memory_is_refused() {
        for areas in [
            &[(16, Wb), (16, Wc)][..],
            &[(16, Wc), (16, Wb)][..],
            &[(31, Wb), (1, Wc)][..],
            &[(16, Uc), (16, Wc)][..],
            &[(16, Wc), (16, Uc)][..],
            &[(31, Wc), (1, Uc)][..],
            &[(1, Uc), (30, Wc), (1, Uc)][..],
            &[(10, Wb), (11, Uc), (11, Wc)][..],
        ] {
            assert_eq!(
                decide(0x10_0000, 32, areas),
                PinnedRangeCache::Mixed,
                "{areas:?}"
            );
        }
    }

    #[test]
    fn areas_outside_the_range_do_not_count() {
        let (start, end) = (0x10_0000, 0x10_0000 + 4 * PAGE);
        assert_eq!(pinned_area_bytes(start, end, 0, start), 0);
        assert_eq!(pinned_area_bytes(start, end, end, end + PAGE), 0);
        assert_eq!(
            pinned_area_bytes(start, end, start - PAGE, start + PAGE),
            PAGE
        );
        assert_eq!(pinned_area_bytes(start, end, end - PAGE, u64::MAX), PAGE);
        // an area of the other type just past the range does not make it mixed
        assert_eq!(
            decide(start, 4, &[(4, Uc), (4, Wc)]),
            PinnedRangeCache::Uncached
        );
        assert_eq!(
            decide(start, 4, &[(4, Wc), (4, Uc)]),
            PinnedRangeCache::WriteCombined
        );
        // more bytes of one type than the range has cannot be mapped consistently either
        assert_eq!(
            PinnedRangeCache::of(4 * PAGE, 5 * PAGE, 0),
            PinnedRangeCache::Mixed
        );
        assert_eq!(
            PinnedRangeCache::of(4 * PAGE, 0, 5 * PAGE),
            PinnedRangeCache::Mixed
        );
    }

    /// The record stores the `NV_MEMORY_*` cache type used by the ioctl pre-pin.
    #[test]
    fn memory_types_are_the_nv_memory_values() {
        assert_eq!(PinnedRangeCache::Cached.memory_type(), Some(0));
        assert_eq!(PinnedRangeCache::Uncached.memory_type(), Some(1));
        assert_eq!(PinnedRangeCache::WriteCombined.memory_type(), Some(2));
        assert_eq!(PinnedRangeCache::Mixed.memory_type(), None);
    }
}

#[cfg(test)]
mod pinned_sources_tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    /// What `nv_rs_rmapi_pin_scan` gathers for a range over `areas`, each (the allocation the area maps, what a record
    /// pinned through it holds), with one `nv_rs_pinned_sources_add` call per area as the C side makes them: a new
    /// [`PinnedSources`] over the same storage each time. Room for `ROOM` allocations in each set. Returns the sources
    /// storage, how many it holds and how many allocations the range lies in mappings of.
    fn gather<const ROOM: usize>(
        areas: &[(usize, &[usize])],
    ) -> Result<([usize; ROOM], usize, usize), PinnedSourcesFull> {
        let (mut owners, mut sources) = ([0usize; ROOM], [0usize; ROOM]);
        let (mut owner_count, mut source_count) = (0, 0);
        for &(owner, held) in areas {
            let mut set =
                PinnedSources::new(&mut owners, owner_count, &mut sources, source_count).unwrap();
            set.add_area(owner, held)?;
            owner_count = set.owner_count();
            source_count = set.sources().len();
        }
        Ok((sources, source_count, owner_count))
    }

    /// CodeRabbit on #388: an allocation whose user mapping was split in two areas (mprotect of half of it), pinned
    /// across both, is held once; a user mapping of that record split the same way and pinned across both areas again
    /// holds it once, at any depth. Counting every area held it 2, 4, ... 2^depth times.
    #[test]
    fn split_mapping_pinned_twice_holds_each_allocation_once() {
        const A: usize = 0xffff_8880_0001_0000;
        let (sources, count, owners) = gather::<4>(&[(A, &[A]), (A, &[A])]).unwrap();
        assert_eq!((&sources[..count], owners), (&[A][..], 1));
        // each level: a record pinned through two areas of a mapping of the record before it
        let mut held = [A];
        for depth in 1..=40usize {
            let record = 0xffff_8880_1000_0000 + depth * 0x1000;
            let (sources, count, owners) =
                gather::<4>(&[(record, &held[..]), (record, &held[..])]).unwrap();
            assert_eq!((&sources[..count], owners), (&[A][..], 1), "depth {depth}");
            held = [sources[0]];
        }
    }

    /// Two records holding the same allocation, mapped side by side, and the allocation's own mapping between their
    /// areas: each allocation once, whatever the order of the areas.
    #[test]
    fn allocation_reached_through_several_mappings_is_held_once() {
        const A: usize = 0x1000;
        const B: usize = 0x2000;
        const C: usize = 0x3000;
        const R1: usize = 0x10_0000;
        const R2: usize = 0x20_0000;
        let (sources, count, owners) = gather::<8>(&[
            (R1, &[A, C]),
            (B, &[B]),
            (R2, &[C, A, B]),
            (A, &[A]),
            (R1, &[A, C]),
            (B, &[B]),
        ])
        .unwrap();
        // sorted, each once; four allocations mapped (A, B, R1, R2)
        assert_eq!((&sources[..count], owners), (&[A, B, C][..], 4));
    }

    /// A record pinned through anonymous memory holds nothing; a range pinned through a mapping of it holds nothing
    /// either, as before.
    #[test]
    fn mapping_of_record_holding_nothing_adds_nothing() {
        let (_, count, owners) = gather::<4>(&[(0x10_0000, &[]), (0x10_0000, &[])]).unwrap();
        assert_eq!((count, owners), (0, 1));
    }

    /// The bound: a range that would hold more allocations than there is room for, or lies in mappings of more
    /// allocations than that, is refused; one that fills the room exactly is not, and an allocation already held
    /// still fits a full set.
    #[test]
    fn range_past_the_bound_is_refused() {
        let four: [(usize, &[usize]); 4] = [
            (0x1000, &[0x1000]),
            (0x2000, &[0x2000]),
            (0x3000, &[0x3000]),
            (0x4000, &[0x4000]),
        ];
        let (sources, count, _) = gather::<4>(&four).unwrap();
        assert_eq!(&sources[..count], &[0x1000, 0x2000, 0x3000, 0x4000]);
        let mut again: Vec<(usize, &[usize])> = four.to_vec();
        again.push((0x2000, &[0x2000]));
        assert!(gather::<4>(&again).is_ok());
        again.push((0x5000, &[0x5000]));
        assert_eq!(gather::<4>(&again), Err(PinnedSourcesFull));
        // one record holding more than the room
        assert_eq!(
            gather::<4>(&[(0x10_0000, &[1, 2, 3, 4, 5])]),
            Err(PinnedSourcesFull)
        );
        // mappings of more records than the room, all holding the same allocation
        let records: [(usize, &[usize]); 5] = [
            (0x10_0000, &[0x1000]),
            (0x20_0000, &[0x1000]),
            (0x30_0000, &[0x1000]),
            (0x40_0000, &[0x1000]),
            (0x50_0000, &[0x1000]),
        ];
        assert!(gather::<4>(&records[..4]).is_ok());
        assert_eq!(gather::<4>(&records), Err(PinnedSourcesFull));
    }

    #[test]
    fn counts_past_the_storage_are_rejected() {
        let (mut owners, mut sources) = ([0usize; 2], [0usize; 2]);
        assert!(PinnedSources::new(&mut owners, 3, &mut sources, 0).is_none());
        assert!(PinnedSources::new(&mut owners, 0, &mut sources, 3).is_none());
        assert!(PinnedSources::new(&mut owners, 2, &mut sources, 2).is_some());
    }
}

#[cfg(test)]
mod sysmem_memtype_tests {
    use super::*;

    /// Page attributes as the x86 calls leave them: `set_uncached` may fail after it changed
    /// some pages, which then stay uncached until a successful `set_write_back`.
    struct Pages {
        uncached: [bool; 4],
        uc_fails_after: Option<usize>,
        wb_fails: bool,
        uc_calls: u32,
        wb_calls: u32,
    }

    impl Pages {
        fn new(uc_fails_after: Option<usize>, wb_fails: bool) -> Self {
            Self {
                uncached: [false; 4],
                uc_fails_after,
                wb_fails,
                uc_calls: 0,
                wb_calls: 0,
            }
        }
        fn any_uncached(&self) -> bool {
            self.uncached.iter().any(|&page| page)
        }
    }

    impl SysmemPageAttrs for Pages {
        fn set_uncached(&mut self) -> bool {
            self.uc_calls += 1;
            let changed = self.uc_fails_after.unwrap_or(self.uncached.len());
            for page in self.uncached.iter_mut().take(changed) {
                *page = true;
            }
            self.uc_fails_after.is_none()
        }
        fn set_write_back(&mut self) -> bool {
            self.wb_calls += 1;
            if self.wb_fails {
                return false;
            }
            self.uncached = [false; 4];
            true
        }
    }

    #[test]
    fn conversion_that_succeeds_is_kept() {
        let mut pages = Pages::new(None, false);
        assert_eq!(sysmem_make_uncached(&mut pages), SysmemUncached::Uncached);
        assert_eq!((pages.uc_calls, pages.wb_calls), (1, 0));
        assert!(pages.uncached.iter().all(|&page| page));
        // free: write-back first, then the pages may be released
        assert!(sysmem_may_release(true, &mut pages));
        assert_eq!(pages.wb_calls, 1);
        assert!(!pages.any_uncached());
    }

    #[test]
    fn failed_conversion_is_undone_before_the_cached_fallback() {
        // two of four pages changed before the failure
        let mut pages = Pages::new(Some(2), false);
        assert_eq!(sysmem_make_uncached(&mut pages), SysmemUncached::Cached);
        assert_eq!((pages.uc_calls, pages.wb_calls), (1, 1));
        assert!(!pages.any_uncached());
        // a cached allocation is released without another attribute change
        assert!(sysmem_may_release(false, &mut pages));
        assert_eq!(pages.wb_calls, 1);
    }

    #[test]
    fn failed_conversion_that_cannot_be_undone_leaks_the_pages() {
        let mut pages = Pages::new(Some(2), true);
        assert_eq!(sysmem_make_uncached(&mut pages), SysmemUncached::Leak);
        assert!(pages.any_uncached());
    }

    #[test]
    fn pages_whose_write_back_fails_on_free_are_leaked() {
        let mut pages = Pages::new(None, true);
        assert_eq!(sysmem_make_uncached(&mut pages), SysmemUncached::Uncached);
        assert!(!sysmem_may_release(true, &mut pages));
        assert!(pages.any_uncached());
    }
}

/// Maximum slab capacity kept without freeing when completely idle
/// (`1,024 * 56 B = 56 KiB`). A 2 MiB mapping is 512 records, so a repeated
/// allocate/free cycle refills the kept slab instead of re-growing from zero
/// and rehashing at every doubling step; idle cost rises to 56 KiB.
pub const UVM_DMA_EMPTY_KEEP_CAP: usize = 1024;

/// Minimum slab capacity before low-occupancy compaction triggers
/// (`2,048 * 56 B = 112 KiB`). Leaves a slab sized by a recent 512-record
/// burst (1,024 slots) untouched when a few records stay behind, so the next
/// burst inserts without growing and rehashing again.
pub const UVM_DMA_SHRINK_MIN_CAP: usize = 2048;

/// Floor capacity retained after low-occupancy compaction while live entries exist
/// (`256 * 56 B = 14 KiB`, `kmalloc-16k`, zero `vmalloc` pages).
pub const UVM_DMA_SHRINK_FLOOR_CAP: usize = 256;

/// Initial insert-count cooldown before retrying a failed non-empty shrink after a
/// subsequent workload cycle within existing capacity.
pub const UVM_DMA_SHRINK_RETRY_BASE_INSERTS: usize = 64;

/// Maximum exponent shift for exponential insert-count backoff (`64 << 4 = 1,024` inserts).
const UVM_DMA_SHRINK_RETRY_MAX_SHIFT: u32 = 4;

/// Check a large mapping using at most 32 cached lookups per lock acquisition.
/// `probe` returns a matching prefix, or `None` for a definite mismatch.
/// A short prefix resumes the original single-page translation in order.
/// No mapping survives this check; lifetime and synchronization remain the
/// caller's responsibility. The first page was already translated by caller.
#[inline]
pub fn check_cached_dma_contiguity(
    base_dma: u64,
    pages: usize,
    use_cached: bool,
    mut probe: impl FnMut(usize, u64, usize) -> Option<usize>,
    mut translate: impl FnMut(usize) -> Option<u64>,
) -> bool {
    if base_dma == 0 || pages == 0 {
        return false;
    }
    let mut start = 1;
    if use_cached && start < pages {
        // Preserve the first scalar translation (including its miss path).
        // A cold first page need not disable batching of the warm suffix.
        let Some(expected) = base_dma.checked_add(4096) else {
            return false;
        };
        if translate(start) != Some(expected) {
            return false;
        }
        start += 1;
        while start < pages {
            let count = (pages - start).min(32);
            let Some(expected) = (start as u64)
                .checked_mul(4096)
                .and_then(|v| base_dma.checked_add(v))
            else {
                return false;
            };
            let Some(matched) = probe(start, expected, count) else {
                return false;
            };
            if matched > count {
                return false;
            }
            start += matched;
            if matched != count {
                break;
            }
        }
    }
    for i in start..pages {
        let Some(expected) = (i as u64)
            .checked_mul(4096)
            .and_then(|v| base_dma.checked_add(v))
        else {
            return false;
        };
        if translate(i) != Some(expected) {
            return false;
        }
    }
    true
}

/// One UVM CPU-page-to-GPU-DMA mapping record owned by [`UvmCpuDmaLedger`] (#142).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UvmCpuDmaRecord {
    pub cpu_ptr: usize,
    pub page: usize,
    pub gpu_id: u32,
    pub dev: usize,
    pub dma: u64,
}

/// Slot backing [`UvmCpuDmaLedger`], storing an intrusive 1-based next link for either
/// the active hash-bucket chain (when `occupied`) or the free-slot stack (when `!occupied`).
///
/// Slot `b` also holds the chain head of hash bucket `b`, whatever its own record is, so the
/// bucket table grows and shrinks with the slab and needs no allocation of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UvmCpuDmaSlot {
    rec: UvmCpuDmaRecord,
    next: u32,
    head: u32,
    occupied: bool,
}

impl UvmCpuDmaSlot {
    /// Builds a slot ready to be appended and linked via [`UvmCpuDmaLedger::link_appended`].
    pub const fn new_pending(rec: UvmCpuDmaRecord) -> Self {
        Self {
            rec,
            next: 0,
            head: 0,
            occupied: false,
        }
    }
}

/// Pure `#![no_std]` O(1) hashed UVM CPU-to-DMA mapping registry replacing
/// `DEFINE_HASHTABLE(nv_rs_uvm_cpu_dma_ht, 10)` and `HLIST_HEAD(dead)` lists in
/// `kernel-open/nvidia/uvm_node.c` (#142).
///
/// Bucket heads and free-slot links use 1-based indices (`0` = empty) so an all-zero
/// instance in `.bss` is immediately valid with zero `.data` or stack footprint.
///
/// The bucket count follows the slab length (the largest power of two within it), so chains
/// stay short at any size: a managed range holds one record per 4 KiB page, about a million
/// for 4 GiB.
pub struct UvmCpuDmaLedger {
    /// Buckets in use, heads in `slots[..bucket_count]`: a power of two, or 0 with no slab.
    bucket_count: usize,
    /// Every bucket below this one is empty, so a drain does not rescan them.
    first_bucket: usize,
    free_head: u32,
    live_count: usize,
    detached_count: usize,
    /// Occupancy watermark encoded as `limit + 1` (`0` = no backoff active, so an all-zero
    /// instance in `.bss` remains valid). After a failed shrink allocation at `live_count`,
    /// set to `(live_count / 2) + 1` so non-empty shrink retries are bounded to `O(log N)`
    /// during sustained drainage until occupancy halves, a bounded subsequent insert cycle
    /// completes (`shrink_retry_inserts_rem` hits `0`), the slab grows, or `live_count` hits `0`.
    shrink_retry_limit_plus_one: usize,
    /// Remaining successful inserts before lifting `shrink_retry_limit_plus_one`, allowing
    /// recovery after a transient OOM even while persistent mappings keep `live_count > 0`
    /// and subsequent workload bursts stay within the existing slab capacity.
    shrink_retry_inserts_rem: usize,
    /// Consecutive failed shrink attempts since the last successful shrink, slab growth, or
    /// reset; exponentially scales `shrink_retry_inserts_rem` up to
    /// `UVM_DMA_SHRINK_RETRY_BASE_INSERTS << UVM_DMA_SHRINK_RETRY_MAX_SHIFT`.
    shrink_fail_streak: u8,
}

impl Default for UvmCpuDmaLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl UvmCpuDmaLedger {
    pub const fn new() -> Self {
        Self {
            bucket_count: 0,
            first_bucket: 0,
            free_head: 0,
            live_count: 0,
            detached_count: 0,
            shrink_retry_limit_plus_one: 0,
            shrink_retry_inserts_rem: 0,
            shrink_fail_streak: 0,
        }
    }

    pub const fn live_count(&self) -> usize {
        self.live_count
    }

    pub const fn detached_count(&self) -> usize {
        self.detached_count
    }

    /// Records that an allocating shrink attempt failed (e.g. OOM), suppressing immediate
    /// non-empty shrink retries until either:
    /// - `live_count` drops to at most half its current value (`O(log N)` retries during
    ///   sustained drainage), or
    /// - a bounded number of new inserts occur (`UVM_DMA_SHRINK_RETRY_BASE_INSERTS << shift`,
    ///   exponentially backed off up to `1,024` inserts on consecutive failures), allowing
    ///   recovery after transient OOM without requiring slab growth or `live_count == 0`.
    pub fn note_shrink_failed(&mut self) {
        self.shrink_retry_limit_plus_one = (self.live_count / 2) + 1;
        let shift = u32::from(self.shrink_fail_streak).min(UVM_DMA_SHRINK_RETRY_MAX_SHIFT);
        self.shrink_retry_inserts_rem = UVM_DMA_SHRINK_RETRY_BASE_INSERTS << shift;
        self.shrink_fail_streak = self
            .shrink_fail_streak
            .saturating_add(1)
            .min(UVM_DMA_SHRINK_RETRY_MAX_SHIFT as u8);
    }

    /// Clears any active shrink-allocation backoff (e.g. after slab growth, compaction, or reset).
    pub fn clear_shrink_backoff(&mut self) {
        self.shrink_retry_limit_plus_one = 0;
        self.shrink_retry_inserts_rem = 0;
        self.shrink_fail_streak = 0;
    }

    #[inline]
    fn note_insert(&mut self) {
        self.live_count += 1;
        if self.shrink_retry_limit_plus_one != 0 {
            self.shrink_retry_inserts_rem = self.shrink_retry_inserts_rem.saturating_sub(1);
            if self.shrink_retry_inserts_rem == 0 {
                // Bounded workload cycle elapsed: re-arm compaction for the next eligible pop
                // while retaining `shrink_fail_streak` until a shrink succeeds or slab grows.
                self.shrink_retry_limit_plus_one = 0;
            }
        }
    }

    /// Returns the target slab capacity to shrink to, or `None` if no shrink should run.
    ///
    /// Never shrinks while any caller holds an in-flight detached chain (`detached_count > 0`),
    /// releases the entire buffer (`Some(0)`) when completely idle above `UVM_DMA_EMPTY_KEEP_CAP`
    /// (requiring no allocation, so allowed even while shrink backoff is active),
    /// and compacts with strict 8x hysteresis (`live_count <= cap / 8`) when a large `vmalloc`
    /// slab drops to low occupancy (e.g. only persistent staging buffers remain after a 2 GiB burst).
    pub const fn shrink_target(&self, current_cap: usize) -> Option<usize> {
        if self.detached_count != 0 {
            return None;
        }
        if self.live_count == 0 {
            return if current_cap > UVM_DMA_EMPTY_KEEP_CAP {
                Some(0)
            } else {
                None
            };
        }
        if self.shrink_retry_limit_plus_one != 0
            && self.live_count > self.shrink_retry_limit_plus_one - 1
        {
            return None;
        }
        if current_cap < UVM_DMA_SHRINK_MIN_CAP || self.live_count > current_cap / 8 {
            return None;
        }
        let doubled = self.live_count.saturating_mul(2);
        let mut target = if doubled <= UVM_DMA_SHRINK_FLOOR_CAP {
            UVM_DMA_SHRINK_FLOOR_CAP
        } else if doubled.is_power_of_two() {
            doubled
        } else {
            match doubled.checked_next_power_of_two() {
                Some(p) => p,
                None => return None,
            }
        };
        if target < UVM_DMA_SHRINK_FLOOR_CAP {
            target = UVM_DMA_SHRINK_FLOOR_CAP;
        }
        if target < current_cap {
            Some(target)
        } else {
            None
        }
    }

    /// Bucket of `cpu_ptr` among `buckets` (a power of two up to `2^32`). The hash picks a run of
    /// 64 buckets for each 64 pages, and the page's place in them picks the bucket in the run:
    /// managed pages come in such blocks, and a table of millions of slots is far larger than the
    /// CPU caches, so scattering the neighbours would cost a cache miss for every page. The hash
    /// also rotates the run, so pages 64 apart (a sparse mapping) do not all share one place in it.
    #[inline]
    fn bucket_index(cpu_ptr: usize, buckets: usize) -> usize {
        const RUN: u64 = 64;
        let page = (cpu_ptr >> 12) as u64;
        let hash = (page / RUN).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        let buckets = buckets as u64;
        if buckets <= RUN {
            return (page.wrapping_add(hash) & buckets.saturating_sub(1)) as usize;
        }
        ((hash.wrapping_mul(buckets / RUN) >> 32) * RUN + page.wrapping_add(hash) % RUN) as usize
    }

    /// 1-based index of the first slot in `bucket`'s chain, 0 when it is empty.
    #[inline]
    fn head(slots: &[UvmCpuDmaSlot], bucket: usize) -> u32 {
        slots.get(bucket).map_or(0, |slot| slot.head)
    }

    #[inline]
    fn set_head(slots: &mut [UvmCpuDmaSlot], bucket: usize, head: u32) {
        if let Some(slot) = slots.get_mut(bucket) {
            slot.head = head;
        }
    }

    /// Puts the slot at `idx` at the front of its bucket's chain.
    #[inline]
    fn link(&mut self, slots: &mut [UvmCpuDmaSlot], idx: usize) {
        let bucket = Self::bucket_index(slots[idx].rec.cpu_ptr, self.bucket_count);
        slots[idx].next = Self::head(slots, bucket);
        Self::set_head(slots, bucket, (idx as u32) + 1);
        self.first_bucket = self.first_bucket.min(bucket);
    }

    /// Relinks every occupied slot into as many buckets as `slots` can hold heads for. Free and
    /// detached slots are not occupied and keep their links.
    #[inline(never)]
    fn rehash(&mut self, slots: &mut [UvmCpuDmaSlot]) {
        self.bucket_count = slots.len().checked_ilog2().map_or(0, |bits| 1 << bits);
        self.first_bucket = self.bucket_count;
        for slot in slots.iter_mut() {
            slot.head = 0;
        }
        for idx in 0..slots.len() {
            if slots[idx].occupied {
                self.link(slots, idx);
            }
        }
    }

    /// Looks up an existing DMA address for `(cpu_ptr, gpu_id)` in O(1) average time.
    pub fn find(&self, slots: &[UvmCpuDmaSlot], cpu_ptr: usize, gpu_id: u32) -> Option<u64> {
        if cpu_ptr == 0 {
            return None;
        }
        let mut cur = Self::head(slots, Self::bucket_index(cpu_ptr, self.bucket_count));
        while cur != 0 {
            let idx = (cur - 1) as usize;
            let Some(slot) = slots.get(idx) else {
                break;
            };
            if slot.occupied && slot.rec.cpu_ptr == cpu_ptr && slot.rec.gpu_id == gpu_id {
                return Some(slot.rec.dma);
            }
            cur = slot.next;
        }
        None
    }

    /// Matching prefix of cached, contiguous DMA addresses. `Ok(n)` means
    /// n matches followed by end of batch or a cache miss; `Err(n)` means
    /// n matches followed by a definite null or non-contiguous address.
    /// A miss is not a failure: the original mapping path must handle it.
    /// The caller serializes access; no mapping or lifetime is extended.
    pub fn cached_contiguous_prefix(
        &self,
        slots: &[UvmCpuDmaSlot],
        gpu_id: u32,
        first_dma: u64,
        count: usize,
        mut cpu_at: impl FnMut(usize) -> usize,
    ) -> Result<usize, usize> {
        let count = count.min(32);
        if first_dma == 0 {
            return Err(0);
        }
        for i in 0..count {
            let Some(expected) = first_dma.checked_add(i as u64 * 4096) else {
                return Err(i);
            };
            let cpu = cpu_at(i);
            if cpu == 0 {
                return Err(i);
            }
            match self.find(slots, cpu, gpu_id) {
                Some(dma) if dma == expected => (),
                Some(_) => return Err(i),
                None => return Ok(i),
            }
        }
        Ok(count)
    }

    /// Inserts `rec` into a recycled free slot in O(1) average time unless `(cpu_ptr, gpu_id)`
    /// is already mapped.
    ///
    /// Returns:
    /// - `Ok(())` when inserted into an existing free slot
    /// - `Err(Some(existing_dma))` if `(cpu_ptr, gpu_id)` is already mapped
    /// - `Err(None)` if `rec` has null pointers or no free slot is available (caller should
    ///   append `UvmCpuDmaSlot::new_pending(rec)` to its slab and call [`Self::link_appended`]).
    pub fn insert_reusing(
        &mut self,
        slots: &mut [UvmCpuDmaSlot],
        rec: UvmCpuDmaRecord,
    ) -> Result<(), Option<u64>> {
        if rec.cpu_ptr == 0 || rec.page == 0 || rec.dev == 0 {
            return Err(None);
        }
        if let Some(existing) = self.find(slots, rec.cpu_ptr, rec.gpu_id) {
            return Err(Some(existing));
        }
        if self.free_head == 0 {
            return Err(None);
        }
        let idx = (self.free_head - 1) as usize;
        if idx >= slots.len() {
            self.free_head = 0;
            return Err(None);
        }
        self.free_head = slots[idx].next;
        slots[idx].rec = rec;
        slots[idx].occupied = true;
        self.link(slots, idx);
        self.note_insert();
        Ok(())
    }

    /// Links a freshly appended slot at `idx` into its hash bucket in O(1) amortized time: when
    /// the slab has doubled since the last time, every record is relinked into twice the buckets.
    /// Caller must have already verified via [`Self::insert_reusing`] that no duplicate exists
    /// and that `idx < u32::MAX as usize`.
    pub fn link_appended(&mut self, slots: &mut [UvmCpuDmaSlot], idx: usize) -> bool {
        if idx >= slots.len() || idx >= (u32::MAX as usize) {
            return false;
        }
        if slots[idx].rec.cpu_ptr == 0 {
            return false;
        }
        slots[idx].occupied = true;
        if slots.len() / 2 >= self.bucket_count {
            self.rehash(slots);
        } else {
            self.link(slots, idx);
        }
        self.note_insert();
        true
    }

    fn push_free(&mut self, slots: &mut [UvmCpuDmaSlot], idx: usize) {
        slots[idx].occupied = false;
        slots[idx].next = self.free_head;
        self.free_head = (idx as u32) + 1;
        self.live_count = self.live_count.saturating_sub(1);
    }

    /// Pops one mapping belonging to `cpu_ptr` in O(1) average time (called on page free).
    pub fn pop_for_cpu(
        &mut self,
        slots: &mut [UvmCpuDmaSlot],
        cpu_ptr: usize,
    ) -> Option<UvmCpuDmaRecord> {
        if cpu_ptr == 0 || self.live_count == 0 {
            return None;
        }
        let bucket = Self::bucket_index(cpu_ptr, self.bucket_count);
        let mut prev: u32 = 0;
        let mut cur = Self::head(slots, bucket);
        while cur != 0 {
            let idx = (cur - 1) as usize;
            let Some(slot) = slots.get(idx).copied() else {
                break;
            };
            if slot.occupied && slot.rec.cpu_ptr == cpu_ptr {
                if prev == 0 {
                    Self::set_head(slots, bucket, slot.next);
                } else {
                    slots[(prev - 1) as usize].next = slot.next;
                }
                self.push_free(slots, idx);
                return Some(slot.rec);
            }
            prev = cur;
            cur = slot.next;
        }
        None
    }

    /// Detaches all mappings belonging to `dev` in a single O(slab length) pass,
    /// returning the 1-based head of a caller-owned intrusive chain to drain via
    /// [`Self::pop_detached`] in O(1) per record without rescanning retained entries for
    /// other devices.
    pub fn detach_for_dev(&mut self, slots: &mut [UvmCpuDmaSlot], dev: usize) -> u32 {
        if dev == 0 || self.live_count == 0 {
            return 0;
        }
        let mut dead_head: u32 = 0;
        for bucket in self.first_bucket..self.bucket_count {
            let mut prev: u32 = 0;
            let mut cur = Self::head(slots, bucket);
            while cur != 0 {
                let idx = (cur - 1) as usize;
                let Some(slot) = slots.get(idx).copied() else {
                    break;
                };
                let next = slot.next;
                if slot.occupied && slot.rec.dev == dev {
                    if prev == 0 {
                        Self::set_head(slots, bucket, next);
                    } else {
                        slots[(prev - 1) as usize].next = next;
                    }
                    slots[idx].occupied = false;
                    slots[idx].next = dead_head;
                    dead_head = cur;
                    self.live_count = self.live_count.saturating_sub(1);
                    self.detached_count += 1;
                } else {
                    prev = cur;
                }
                cur = next;
            }
        }
        dead_head
    }

    /// Pops one record from a detached chain returned by [`Self::detach_for_dev`] in O(1)
    /// time and recycles its slot onto the free list.
    pub fn pop_detached(
        &mut self,
        slots: &mut [UvmCpuDmaSlot],
        dead_head: &mut u32,
    ) -> Option<UvmCpuDmaRecord> {
        let cur = *dead_head;
        if cur == 0 {
            return None;
        }
        let idx = (cur - 1) as usize;
        let Some(slot) = slots.get(idx).copied() else {
            *dead_head = 0;
            return None;
        };
        *dead_head = slot.next;
        slots[idx].occupied = false;
        slots[idx].next = self.free_head;
        self.free_head = cur;
        self.detached_count = self.detached_count.saturating_sub(1);
        Some(slot.rec)
    }

    /// Drain a caller-owned detached chain into a bounded output slice.
    /// Preserve the single-pop order; each returned record transfers its
    /// page/device/DMA ownership to the caller, which releases it unlocked.
    pub fn pop_detached_batch(
        &mut self,
        slots: &mut [UvmCpuDmaSlot],
        dead_head: &mut u32,
        out: &mut [UvmCpuDmaRecord],
    ) -> usize {
        let mut count = 0;
        for entry in out {
            let Some(rec) = self.pop_detached(slots, dead_head) else {
                break;
            };
            *entry = rec;
            count += 1;
        }
        count
    }

    /// Pops any remaining mapping (called in a loop on UVM node exit).
    pub fn pop_any(&mut self, slots: &mut [UvmCpuDmaSlot]) -> Option<UvmCpuDmaRecord> {
        if self.live_count == 0 {
            return None;
        }
        let mut out = [UvmCpuDmaRecord::default(); 1];
        (self.pop_batch(slots, &mut out) == 1).then_some(out[0])
    }

    /// Removes up to out.len() live mappings in bucket order.
    /// The caller owns each returned record and releases its DMA/page/device
    /// references outside the ledger lock. `first_bucket` carries over between calls,
    /// and an insert below it moves it back, so insertions between batches are not missed.
    pub fn pop_batch(&mut self, slots: &mut [UvmCpuDmaSlot], out: &mut [UvmCpuDmaRecord]) -> usize {
        if self.live_count == 0 || out.is_empty() {
            return 0;
        }
        let mut count = 0;
        while self.first_bucket < self.bucket_count {
            let bucket = self.first_bucket;
            loop {
                let head = Self::head(slots, bucket);
                if head == 0 {
                    break;
                }
                let idx = (head - 1) as usize;
                let Some(slot) = slots.get(idx).copied() else {
                    Self::set_head(slots, bucket, 0);
                    break;
                };
                Self::set_head(slots, bucket, slot.next);
                self.push_free(slots, idx);
                if slot.occupied {
                    out[count] = slot.rec;
                    count += 1;
                    if count == out.len() || self.live_count == 0 {
                        return count;
                    }
                }
            }
            self.first_bucket += 1;
        }
        count
    }

    /// Compacts all live entries from `old_slots` into a freshly zeroed `new_slots` slab in
    /// `O(bucket_count + live_count)` time, rebuilding bucket chains in their original relative
    /// order with contiguous 0-based slot indices and resetting `free_head = 0`. The buckets are
    /// those of a slab of the returned length, to which the caller truncates `new_slots`.
    ///
    /// Transactional: validates every reachable slot index, chain acyclicity, bucket hash,
    /// and exact `live_count` match before mutating `self`. Returns `None` without modifying
    /// `self` if a detached chain is in flight, `new_slots` cannot fit `self.live_count`,
    /// or `old_slots` is inconsistent with `self`.
    #[inline(never)]
    pub fn compact_into(
        &mut self,
        old_slots: &[UvmCpuDmaSlot],
        new_slots: &mut [UvmCpuDmaSlot],
    ) -> Option<usize> {
        if self.detached_count != 0
            || new_slots.len() < self.live_count
            || self.live_count >= u32::MAX as usize
            || old_slots.len() < self.bucket_count
        {
            return None;
        }
        // Pass 1 (read-only on `self`): validate every bucket chain and copy live entries
        // into `new_slots` in original bucket/chain order.
        let mut out_idx = 0usize;
        for bucket in 0..self.bucket_count {
            let mut steps = 0usize;
            let mut cur = Self::head(old_slots, bucket);
            while cur != 0 {
                if steps >= old_slots.len() {
                    return None;
                }
                steps += 1;
                let idx = (cur - 1) as usize;
                let slot = old_slots.get(idx).copied()?;
                if slot.occupied {
                    if out_idx >= self.live_count
                        || Self::bucket_index(slot.rec.cpu_ptr, self.bucket_count) != bucket
                    {
                        return None;
                    }
                    let dst = &mut new_slots[out_idx];
                    dst.rec.cpu_ptr = slot.rec.cpu_ptr;
                    dst.rec.page = slot.rec.page;
                    dst.rec.gpu_id = slot.rec.gpu_id;
                    dst.rec.dev = slot.rec.dev;
                    dst.rec.dma = slot.rec.dma;
                    dst.occupied = true;
                    out_idx += 1;
                }
                cur = slot.next;
            }
        }
        if out_idx != self.live_count {
            return None;
        }
        // Pass 2 (infallible commit): `rehash` links each record in front of the ones before it,
        // so reversing them first keeps every chain in its original order.
        let live = &mut new_slots[..out_idx];
        let (mut lo, mut hi) = (0, out_idx);
        while lo + 1 < hi {
            hi -= 1;
            live.swap(lo, hi);
            lo += 1;
        }
        self.rehash(live);
        self.free_head = 0;
        self.live_count = out_idx;
        self.clear_shrink_backoff();
        Some(out_idx)
    }

    /// Resets the hash index and free list when the backing slot slab is freed.
    #[inline(never)]
    pub fn reset(&mut self) {
        self.bucket_count = 0;
        self.first_bucket = 0;
        self.free_head = 0;
        self.live_count = 0;
        self.detached_count = 0;
        self.clear_shrink_backoff();
    }
}
