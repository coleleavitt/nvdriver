//! Stock-parity parser for `NVreg_RegistryDwords` and `NVreg_RegistryDwordsPerDevice`.
//!
//! Matches 580 `os-registry.c` (`pci_str_to_bdf`, `nv_parse_per_device_option_string`)
//! and `rm_parse_option_string` / `RmWriteRegistryDword` (ASCII whitespace removal,
//! `;`-separated `key=value` tokens, `simple_strtoul(..., 0)` wrapping to `u32`,
//! and `pci=DDDD:BB:DD.F` / `DDDD:BB:DD` / `BB:DD` per-device selectors).

use crate::gpu::gv100::load::access::PciAddress;

/// Maximum merged DWORD entries sent to GSP-RM (`SET_REGISTRY` or GMCAPI `SystemInfo::registry`).
pub const MAX_MERGED_ENTRIES: usize = 64;
/// Maximum registry key name length without trailing NUL (well within `gsp_gmc::REGKEY_NAME_MAX_LEN = 256`).
pub const MAX_MERGED_KEY_LEN: usize = 128;
/// Backing byte arena for whitespace-stripped NUL-terminated key names inside [`MergedDwordTable`].
pub const MERGED_NAME_ARENA_BYTES: usize = 3072;

const PREC_BUILTIN: u8 = 0;
const PREC_GLOBAL: u8 = 1;
const PREC_PER_DEVICE: u8 = 2;
const PREC_ENFORCED: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MergedSlot {
    off: u16,
    /// Byte length including trailing NUL.
    len: u16,
    value: u32,
    from_user: u8,
    precedence: u8,
    _pad: [u8; 2],
}

impl MergedSlot {
    const ZERO: Self = Self {
        off: 0,
        len: 0,
        value: 0,
        from_user: 0,
        precedence: 0,
        _pad: [0; 2],
    };
}

/// Deduplicated, case-insensitive DWORD registry table for GSP-RM boot (`SET_REGISTRY` and
/// 615/620 GMCAPI `SystemInfo::registry`).
///
/// The all-zero bit pattern is valid so kernel callers can heap-allocate it via
/// `Heap::<MergedDwordTable>::zeroed()` without placing ~3.8 KiB on the kernel stack.
pub struct MergedDwordTable {
    names: [u8; MERGED_NAME_ARENA_BYTES],
    name_used: usize,
    entries: [MergedSlot; MAX_MERGED_ENTRIES],
    len: usize,
    skipped: usize,
}

fn before_nul(bytes: &[u8]) -> &[u8] {
    match bytes.iter().position(|&b| b == 0) {
        Some(pos) => &bytes[..pos],
        None => bytes,
    }
}

impl Default for MergedDwordTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MergedDwordTable {
    pub const fn new() -> Self {
        Self {
            names: [0; MERGED_NAME_ARENA_BYTES],
            name_used: 0,
            entries: [MergedSlot::ZERO; MAX_MERGED_ENTRIES],
            len: 0,
            skipped: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of user-supplied entries skipped due to oversize key name or table/arena limits.
    pub const fn skipped(&self) -> usize {
        self.skipped
    }

    /// Number of distinct entries added or overridden by user module options.
    pub fn user_entries(&self) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < self.len {
            if self.entries[i].from_user != 0 {
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// NUL-terminated key name for entry `index`.
    pub fn name_nul(&self, index: usize) -> &[u8] {
        let slot = self.entries[index];
        let start = slot.off as usize;
        &self.names[start..start + slot.len as usize]
    }

    /// DWORD value for entry `index`.
    pub const fn value(&self, index: usize) -> u32 {
        self.entries[index].value
    }

    /// Exact `PACKED_REGISTRY_TABLE` byte length matching stock `_nv000813rm`.
    pub fn packed_size(&self) -> usize {
        let mut size = 8 + self.len * 16;
        let mut i = 0usize;
        while i < self.len {
            size += self.entries[i].len as usize;
            i += 1;
        }
        size
    }

    /// Inserts or updates a built-in boot registry key (case-insensitively).
    pub fn push_builtin(&mut self, name: &[u8], value: u32) -> bool {
        self.upsert(name, value, false, PREC_BUILTIN)
    }

    /// Enforces a driver-policy built-in key after user options are merged (for example,
    /// keeping `RMEnableEcc=0` authoritative when `disable_ecc=1` is enabled so `SET_REGISTRY`,
    /// RMAPI attach, and UVM cannot disagree).
    ///
    /// Returns `Some(previous_value)` when a user-supplied assignment had requested a different
    /// value for the same key.
    pub fn enforce_builtin(&mut self, name: &[u8], value: u32) -> Option<u32> {
        let trimmed = before_nul(name);
        let stripped_len = strip_spaces(trimmed).count();
        if stripped_len == 0 || stripped_len > MAX_MERGED_KEY_LEN {
            return None;
        }
        let mut i = 0usize;
        while i < self.len {
            if self.matches_slot(&self.entries[i], stripped_len, trimmed) {
                let overridden = (self.entries[i].from_user != 0 && self.entries[i].value != value)
                    .then_some(self.entries[i].value);
                self.entries[i].value = value;
                self.entries[i].from_user = 0;
                self.entries[i].precedence = PREC_ENFORCED;
                return overridden;
            }
            i += 1;
        }
        let _ = self.upsert(name, value, false, PREC_ENFORCED);
        None
    }

    /// Applies global `NVreg_RegistryDwords` and BDF-matched `NVreg_RegistryDwordsPerDevice`
    /// on top of any built-in keys already in the table.
    ///
    /// Per-device assignments are inserted ahead of global assignments so matching per-device
    /// entries cannot be crowded out by a large global option list while preserving stock
    /// precedence (per-device > global > built-in, and later entries within the same tier win).
    pub fn apply_user_options(&mut self, global: &[u8], per_device: &[u8], device: PciAddress) {
        for_each_matching_per_device_dword(per_device, device, |name, value| {
            if !self.upsert(name, value, true, PREC_PER_DEVICE) {
                self.skipped += 1;
            }
        });
        for_each_global_dword(global, |name, value| {
            if !self.upsert(name, value, true, PREC_GLOBAL) {
                self.skipped += 1;
            }
        });
    }

    fn matches_slot(&self, slot: &MergedSlot, stripped_len: usize, trimmed_src: &[u8]) -> bool {
        if slot.len as usize != stripped_len + 1 {
            return false;
        }
        let start = slot.off as usize;
        let stored = &self.names[start..start + stripped_len];
        let mut it = strip_spaces(trimmed_src);
        for &b in stored {
            let Some(c) = it.next() else {
                return false;
            };
            if !b.eq_ignore_ascii_case(&c) {
                return false;
            }
        }
        it.next().is_none()
    }

    fn upsert(&mut self, raw_name: &[u8], value: u32, from_user: bool, precedence: u8) -> bool {
        let trimmed = before_nul(raw_name);
        let stripped_len = strip_spaces(trimmed).count();
        if stripped_len == 0 || stripped_len > MAX_MERGED_KEY_LEN {
            return false;
        }
        let mut i = 0usize;
        while i < self.len {
            if self.matches_slot(&self.entries[i], stripped_len, trimmed) {
                if self.entries[i].precedence > precedence {
                    // A higher-precedence tier (e.g. per-device or enforced policy) already set
                    // this key; ignore lower-precedence overwrites without counting as dropped.
                    return true;
                }
                self.entries[i].value = value;
                self.entries[i].precedence = precedence;
                if from_user {
                    self.entries[i].from_user = 1;
                }
                return true;
            }
            i += 1;
        }
        let needed = stripped_len + 1;
        if self.len >= MAX_MERGED_ENTRIES || self.name_used + needed > MERGED_NAME_ARENA_BYTES {
            return false;
        }
        let off = self.name_used;
        let mut cursor = off;
        for byte in strip_spaces(trimmed) {
            self.names[cursor] = byte;
            cursor += 1;
        }
        self.names[cursor] = 0;
        self.name_used = off + needed;
        self.entries[self.len] = MergedSlot {
            off: off as u16,
            len: needed as u16,
            value,
            from_user: u8::from(from_user),
            precedence,
            _pad: [0; 2],
        };
        self.len += 1;
        true
    }
}

fn is_ascii_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t'..=b'\r')
}

/// Iterates bytes of `input` with ASCII whitespace (`isspace`: space and `\t`..=`\r`)
/// removed, matching stock `rm_remove_spaces`.
pub fn strip_spaces(input: &[u8]) -> impl Iterator<Item = u8> + Clone + '_ {
    input.iter().copied().filter(|&byte| !is_ascii_space(byte))
}

fn eq_ignore_ascii_space_and_case(name: &[u8], key: &[u8]) -> bool {
    let mut key_iter = key.iter();
    for &byte in name {
        if is_ascii_space(byte) {
            continue;
        }
        let Some(&expected) = key_iter.next() else {
            return false;
        };
        if !byte.eq_ignore_ascii_case(&expected) {
            return false;
        }
    }
    key_iter.next().is_none()
}

/// Splits a semicolon-separated option string into valid `(name, value)` slices.
///
/// Rejects tokens with no `=`, multiple `=`, or an empty name/value after whitespace removal,
/// matching stock `rm_parse_option_string` and `nv_parse_per_device_option_string`.
pub fn assignments(input: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    input.split(|&byte| byte == b';').filter_map(|token| {
        let mut parts = token.split(|&byte| byte == b'=');
        let name = parts.next()?;
        let value = parts.next()?;
        if strip_spaces(name).next().is_none()
            || strip_spaces(value).next().is_none()
            || parts.next().is_some()
        {
            return None;
        }
        Some((name, value))
    })
}

fn digit(byte: u8) -> Option<u32> {
    match byte.to_ascii_lowercase() {
        b @ b'0'..=b'9' => Some(u32::from(b - b'0')),
        b @ b'a'..=b'f' => Some(u32::from(b - b'a') + 10),
        _ => None,
    }
}

/// Parses an unsigned integer prefix with Linux `simple_strtoul(..., base)` semantics
/// truncated to `u32`. Returns `(value, consumed_any_digit)`.
pub fn parse_number<I: Iterator<Item = u8> + Clone>(
    input: &mut core::iter::Peekable<I>,
    mut base: u32,
) -> (u32, bool) {
    let mut consumed = false;
    if input.peek() == Some(&b'0') {
        let mut prefix = input.clone();
        prefix.next();
        if matches!(base, 0 | 16)
            && matches!(prefix.next(), Some(b'x' | b'X'))
            && (base == 16 || prefix.peek().is_some_and(u8::is_ascii_hexdigit))
        {
            *input = prefix;
            base = 16;
            consumed = true;
        } else if base == 0 {
            base = 8;
        }
    }
    if base == 0 {
        base = 10;
    }
    let mut value = 0u32;
    while let Some(next) = input.peek().copied().and_then(digit).filter(|&d| d < base) {
        input.next();
        value = value.wrapping_mul(base).wrapping_add(next);
        consumed = true;
    }
    (value, consumed)
}

/// Parses a `pci=` selector string matching stock `os-registry.c:pci_str_to_bdf`.
///
/// Supports `BB:DD`, `DDDD:BB:DD`, `BB:DD.F`, and `DDDD:BB:DD.F` (hex domain/bus/slot,
/// single octal function digit `0`..=`7`).
pub fn parse_pci_address(input: &[u8]) -> Option<PciAddress> {
    let mut parts = input.splitn(2, |&byte| byte == b'.');
    let mut bdf = strip_spaces(parts.next()?).peekable();
    let function = match parts.next().map(strip_spaces) {
        None => 0,
        Some(mut index) => match (index.next(), index.next()) {
            (Some(value @ b'0'..=b'7'), None) => value - b'0',
            _ => return None,
        },
    };
    let (first, _) = parse_number(&mut bdf, 16);
    if bdf.next() != Some(b':') || bdf.peek().is_none() {
        return None;
    }
    let (second, _) = parse_number(&mut bdf, 16);
    let (domain, bus, slot) = match bdf.next() {
        None => (0, first, second),
        Some(b':') => {
            // The packaged parser accepts a numerical slot prefix.
            let (third, consumed) = parse_number(&mut bdf, 16);
            if !consumed {
                return None;
            }
            (first, second, third)
        }
        _ => return None,
    };
    // The original narrows bus and slot at the find_pci call.
    Some(PciAddress {
        domain,
        bus: bus as u8,
        slot: slot as u8,
        function,
    })
}

fn for_each_global_dword<F: FnMut(&[u8], u32)>(global: &[u8], mut visit: F) {
    for (name, option) in assignments(global) {
        let value = parse_number(&mut strip_spaces(option).peekable(), 0).0;
        visit(name, value);
    }
}

fn for_each_matching_per_device_dword<F: FnMut(&[u8], u32)>(
    per_device: &[u8],
    device: PciAddress,
    mut visit: F,
) {
    let mut matches_device = false;
    for token in per_device.split(|&byte| byte == b';') {
        let mut parts = token.split(|&byte| byte == b'=');
        let Some(name) = parts.next() else {
            continue;
        };
        let value = parts.next();
        let extra_eq = parts.next().is_some();
        if strip_spaces(name).eq(b"pci".iter().copied()) {
            // Reset match on any malformed selector (`pci`, `pci=`, `pci=a=b`, or invalid BDF)
            // so following firmware DWORDs never bleed onto the preceding GPU.
            matches_device = !extra_eq
                && value.is_some_and(|v| {
                    strip_spaces(v).next().is_some() && parse_pci_address(v) == Some(device)
                });
            continue;
        }
        let Some(option) = value else {
            continue;
        };
        if extra_eq || strip_spaces(name).next().is_none() || strip_spaces(option).next().is_none()
        {
            continue;
        }
        if matches_device {
            let value = parse_number(&mut strip_spaces(option).peekable(), 0).0;
            visit(name, value);
        }
    }
}

/// Iterates every user-supplied `(raw_name, dword_value)` applying to `device`:
/// first all valid global `NVreg_RegistryDwords`, then BDF-matched entries from
/// `NVreg_RegistryDwordsPerDevice` (skipping `pci=...` selectors and resetting the
/// active target on any malformed, empty, invalid, or non-matching `pci` selector).
pub fn for_each_device_dword<F: FnMut(&[u8], u32)>(
    global: &[u8],
    per_device: &[u8],
    device: PciAddress,
    mut visit: F,
) {
    for_each_global_dword(global, &mut visit);
    for_each_matching_per_device_dword(per_device, device, visit);
}

/// The value the user options give `key` (no spaces) on `device`, or `None` (`osReadRegistryDword`).
pub fn device_dword(
    global: &[u8],
    per_device: &[u8],
    device: PciAddress,
    key: &[u8],
) -> Option<u32> {
    let mut found = None;
    for_each_device_dword(global, per_device, device, |name, value| {
        if eq_ignore_ascii_space_and_case(name, key) {
            found = Some(value);
        }
    });
    found
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    const DEV: PciAddress = PciAddress {
        domain: 0,
        bus: 0x1a,
        slot: 0,
        function: 0,
    };

    #[test]
    fn parse_pci_address_accepts_all_stock_formats_and_rejects_invalid() {
        assert_eq!(parse_pci_address(b"1a:0"), Some(DEV));
        assert_eq!(parse_pci_address(b"0000:1a:00"), Some(DEV));
        assert_eq!(parse_pci_address(b"0000:1a:00.0"), Some(DEV));
        assert_eq!(parse_pci_address(b" 1a : 00 . 0 "), Some(DEV));
        assert_eq!(
            parse_pci_address(b"0002:b3:05.7"),
            Some(PciAddress {
                domain: 2,
                bus: 0xb3,
                slot: 5,
                function: 7,
            })
        );
        assert_eq!(parse_pci_address(b"bad"), None);
        assert_eq!(parse_pci_address(b"1a:00.8"), None);
        assert_eq!(parse_pci_address(b"1a:00.00"), None);
        assert_eq!(parse_pci_address(b"0000:1a:"), None);
    }

    #[test]
    fn device_dword_takes_the_last_matching_assignment() {
        let get = |global: &[u8], per_device: &[u8]| {
            device_dword(global, per_device, DEV, b"RmBootGspRmWithBoostClocks")
        };
        assert_eq!(get(b"", b""), None);
        assert_eq!(get(b"RmBootGspRmWithBoostClocks2=0; RmBoot=0", b""), None);
        assert_eq!(get(b" rmbootgsprmwithboostclocks = 0x0", b""), Some(0));
        let per_device =
            b"pci=1a:0; RmBootGspRmWithBoostClocks=1; pci=1b:0; RmBootGspRmWithBoostClocks=2";
        assert_eq!(get(b"RmBootGspRmWithBoostClocks=0", per_device), Some(1));
    }

    #[test]
    fn for_each_device_dword_preserves_global_then_per_device_order() {
        let mut seen: Vec<(Vec<u8>, u32)> = Vec::new();
        for_each_device_dword(
            b"RMBlcg=0x2; RMElcg = 010; malformed; a=1=2; =3",
            b"BeforePci=9; pci=1a:0; RMBlcg=0; pci=1a:00.1; RMBlcg=7; pci=bad; RMSlcg=5; pci=0000:1a:00.0; RMSlcg=0x100000003",
            DEV,
            |name, value| {
                seen.push((strip_spaces(name).collect(), value));
            },
        );
        assert_eq!(
            seen,
            std::vec![
                (b"RMBlcg".to_vec(), 2),
                (b"RMElcg".to_vec(), 8),
                (b"RMBlcg".to_vec(), 0),
                (b"RMSlcg".to_vec(), 3),
            ]
        );
    }

    #[test]
    fn merged_table_deduplicates_case_insensitively_with_stock_precedence() {
        let mut table = MergedDwordTable::new();
        assert!(table.push_builtin(b"RMSecBusResetEnable\0", 1));
        assert!(table.push_builtin(b"RmLogonRC\0", 1));
        assert!(table.push_builtin(b"EnableResizableBar\0", 1));
        assert_eq!(table.user_entries(), 0);

        table.apply_user_options(
            b"rmlogonrc=0; RMBlcg=0x2; R M E l c g = 0x2; RMBlcg=0x4",
            b"pci=1a:0; enablereSizablebar=0; rmblcg=0x1; RMSlcg=0x2; pci=1a:00.1; RMSlcg=99",
            DEV,
        );

        assert_eq!(table.skipped(), 0);
        assert_eq!(table.len(), 6);
        assert_eq!(table.user_entries(), 5);
        // Canonical built-in names are kept when overridden in place; per-device entries
        // are inserted ahead of global-only entries so per-device keys reserve table capacity.
        assert_eq!(table.name_nul(0), b"RMSecBusResetEnable\0");
        assert_eq!(table.value(0), 1);
        assert_eq!(table.name_nul(1), b"RmLogonRC\0");
        assert_eq!(table.value(1), 0);
        assert_eq!(table.name_nul(2), b"EnableResizableBar\0");
        assert_eq!(table.value(2), 0);
        assert_eq!(table.name_nul(3), b"rmblcg\0");
        assert_eq!(table.value(3), 1);
        assert_eq!(table.name_nul(4), b"RMSlcg\0");
        assert_eq!(table.value(4), 2);
        assert_eq!(table.name_nul(5), b"RMElcg\0");
        assert_eq!(table.value(5), 2);

        let expected_size = 8
            + 6 * 16
            + b"RMSecBusResetEnable\0".len()
            + b"RmLogonRC\0".len()
            + b"EnableResizableBar\0".len()
            + b"rmblcg\0".len()
            + b"RMSlcg\0".len()
            + b"RMElcg\0".len();
        assert_eq!(table.packed_size(), expected_size);
    }

    #[test]
    fn per_device_entries_reserve_capacity_before_global_overflow() {
        let mut table = MergedDwordTable::new();
        assert!(table.push_builtin(b"RmLogonRC\0", 1));

        let mut global = std::string::String::new();
        for i in 0..(MAX_MERGED_ENTRIES + 4) {
            if !global.is_empty() {
                global.push(';');
            }
            global.push_str(&std::format!("GlobalKey{i}=1"));
        }
        table.apply_user_options(
            global.as_bytes(),
            b"pci=1a:0; PerDevAlpha=0x11; PerDevBeta=0x22; PerDevAlpha=0x33",
            DEV,
        );

        assert_eq!(table.len(), MAX_MERGED_ENTRIES);
        // 1 built-in + 2 distinct per-device + 61 global fit; 7 remaining global keys are skipped.
        assert_eq!(table.skipped(), 7);
        assert_eq!(table.name_nul(1), b"PerDevAlpha\0");
        assert_eq!(table.value(1), 0x33);
        assert_eq!(table.name_nul(2), b"PerDevBeta\0");
        assert_eq!(table.value(2), 0x22);
    }

    #[test]
    fn enforce_builtin_keeps_disable_ecc_authoritative_over_user_dwords() {
        let mut table = MergedDwordTable::new();
        assert!(table.push_builtin(b"RMEnableEcc\0", 0));
        table.apply_user_options(b"RMEnableEcc=1; RMBlcg=2", b"", DEV);
        assert_eq!(table.value(0), 1);
        assert_eq!(table.user_entries(), 2);

        assert_eq!(table.enforce_builtin(b"RMEnableEcc\0", 0), Some(1));
        assert_eq!(table.value(0), 0);
        assert_eq!(table.user_entries(), 1);
        // Re-enforcing with matching value reports no conflict.
        assert_eq!(table.enforce_builtin(b"RMEnableEcc\0", 0), None);
    }

    #[test]
    fn merged_table_enforces_key_len_entry_cap_and_arena_bounds() {
        let mut table = MergedDwordTable::new();
        let mut long_opt = std::vec![b'K'; MAX_MERGED_KEY_LEN + 1];
        long_opt.extend_from_slice(b"=1");
        table.apply_user_options(&long_opt, b"", DEV);
        assert_eq!(table.len(), 0);
        assert_eq!(table.skipped(), 1);

        // Fill all MAX_MERGED_ENTRIES slots, then verify the next distinct key is skipped
        // while updating an existing key still succeeds in place.
        for i in 0..MAX_MERGED_ENTRIES {
            let key = std::format!("Key{i}=1");
            table.apply_user_options(key.as_bytes(), b"", DEV);
        }
        assert_eq!(table.len(), MAX_MERGED_ENTRIES);
        assert_eq!(table.skipped(), 1);

        table.apply_user_options(b"OverflowKey=7; key0=42", b"", DEV);
        assert_eq!(table.len(), MAX_MERGED_ENTRIES);
        assert_eq!(table.skipped(), 2);
        assert_eq!(table.value(0), 42);

        // Arena exhaustion: 100-byte keys (101 B with NUL) fit 30 times in 3072 B; 31st skips.
        let mut arena_table = MergedDwordTable::new();
        for i in 0..32usize {
            let key = std::format!("A{i:02}{}=1", "x".repeat(97));
            arena_table.apply_user_options(key.as_bytes(), b"", DEV);
        }
        assert_eq!(arena_table.len(), 30);
        assert_eq!(arena_table.skipped(), 2);
    }

    #[test]
    fn uppercase_hex_digits_parse_without_underflow_in_both_sources() {
        let mut seen: Vec<(Vec<u8>, u32)> = Vec::new();
        for_each_device_dword(
            b"RMBlcg=0xA; RMElcg=0XDEADbeef; Wrap=0x10000000F",
            b"pci=0000:1A:00.0; RMBlcg=0xCAFE; RMSlcg=0X0F",
            DEV,
            |name, value| {
                seen.push((strip_spaces(name).collect(), value));
            },
        );
        assert_eq!(
            seen,
            std::vec![
                (b"RMBlcg".to_vec(), 0xA),
                (b"RMElcg".to_vec(), 0xDEAD_BEEF),
                (b"Wrap".to_vec(), 0xF),
                (b"RMBlcg".to_vec(), 0xCAFE),
                (b"RMSlcg".to_vec(), 0x0F),
            ]
        );
    }

    #[test]
    fn malformed_pci_selectors_clear_target_without_bleeding_to_prior_device() {
        let mut seen: Vec<(Vec<u8>, u32)> = Vec::new();
        for_each_device_dword(
            b"",
            b"pci=1a:0;KeepA=1;pci=;DropEmpty=2;pci=1a:0;KeepB=3;pci=1a:0=extra;DropMulti=4;pci=1a:0;pci;DropBare=5;pci=1a:0;KeepC=6",
            DEV,
            |name, value| {
                seen.push((strip_spaces(name).collect(), value));
            },
        );
        assert_eq!(
            seen,
            std::vec![
                (b"KeepA".to_vec(), 1),
                (b"KeepB".to_vec(), 3),
                (b"KeepC".to_vec(), 6),
            ]
        );
    }

    #[test]
    fn merged_table_default_is_empty() {
        let table = MergedDwordTable::default();
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);
        assert_eq!(table.skipped(), 0);
        assert_eq!(table.user_entries(), 0);
        assert_eq!(table.packed_size(), 8);
    }
}
