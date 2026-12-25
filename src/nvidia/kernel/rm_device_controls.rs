//! Exact580 ordinary one-member Device software queries used by cuInit.
//! Inputs are owned runtime/class/OBJCL facts, never captured response tables.
use nv_rs_abi::NvStatus;
pub const CLASSLIST_BYTES: usize = 804;
#[derive(Clone, Copy)]
pub struct ClassEntry {
    pub class: u32,
    pub engine: u32,
}
/// Real registered dc8/dd8 rows and initialized dd0/ddc suppression cache.
/// An unavailable/uninitialized registry service must not produce this view.
pub struct ClassState<'a> {
    pub rows: &'a [ClassEntry],
    pub suppressed: &'a [u32],
}
#[derive(Clone, Copy)]
pub struct HostState {
    pub kernel_bus_present: bool,
    pub chipset_io_coherent: bool,
    pub hostbridge_vendor: u16,
    pub hostbridge_device: u16,
    pub br04_present: bool,
}
/// Original022229→013913→039407 single-member path. The matching artifact
/// is x86_64; newer620 ARM-specific cache-flush policy is not imported.
pub fn host_caps_v2(bytes: &mut [u8], state: HostState) -> NvStatus {
    if bytes.len() != 3 {
        return NvStatus::INVALID_ARGUMENT;
    }
    if !state.kernel_bus_present {
        return NvStatus(0x3d);
    }
    let mut caps = 0;
    if !state.chipset_io_coherent {
        caps |= 0x40;
    }
    if state.hostbridge_vendor == 0x10de
        && (state.br04_present || (0x800..=0x807).contains(&state.hostbridge_device))
    {
        caps |= 0x20;
    }
    nv_rs_core::le::idx::copy(bytes, &[0, 0, caps]);
    NvStatus::OK
}
/// Original022202→030463 cached-registry path, ENG_INVALID wildcard. Adjacent
/// accepted duplicates are collapsed; nonadjacent duplicates remain visible.
/// On overflow first200 entries are written, numClasses remains200 and NV3a
/// is returned; unused output bytes are preserved.
pub fn class_list_v2(bytes: &mut [u8], state: ClassState<'_>, api_lock_owned: bool) -> NvStatus {
    if bytes.len() != CLASSLIST_BYTES {
        return NvStatus::INVALID_ARGUMENT;
    }
    if !api_lock_owned {
        return NvStatus(0x2f);
    }
    nv_rs_core::le::idx::put_u32(bytes, 0, 200);
    let mut count = 0usize;
    let mut last = 0u32;
    let mut overflow = false;
    for entry in state.rows {
        if state.suppressed.contains(&entry.class) {
            continue;
        }
        if last != entry.class {
            if count < 200 {
                let at = 4 + count * 4;
                nv_rs_core::le::idx::put_u32(bytes, at, entry.class);
            } else {
                overflow = true;
            }
            count += 1;
            last = entry.class;
        }
    }
    if overflow {
        return NvStatus(0x3a);
    }
    nv_rs_core::le::idx::put_u32(bytes, 0, count as u32);
    NvStatus::OK
}

/// One-time030463 suppression cache. Allocation/registry failure semantics are
/// original: real allocation failure or executed missing-key status caches no
/// list; an unavailable required service is outer Err and cannot cache absence.
pub struct Suppression<S: nv_rs_core::gpu::rom_cache::Storage> {
    storage: S,
    buffer: Option<S::Buffer>,
    values: [u32; 128],
    count: usize,
    initialized: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheError {
    Unavailable(NvStatus),
    Storage,
    Unterminated,
    Capacity,
}
impl<S: nv_rs_core::gpu::rom_cache::Storage> Suppression<S> {
    pub const fn new(storage: S) -> Self {
        Self {
            storage,
            buffer: None,
            values: [0; 128],
            count: 0,
            initialized: false,
        }
    }
    pub fn initialized(&self) -> bool {
        self.initialized
    }
    pub fn values(&self) -> Result<&[u32], CacheError> {
        if !self.initialized {
            return Err(CacheError::Unavailable(NvStatus::NOT_SUPPORTED));
        }
        Ok(&self.values[..self.count])
    }
    pub fn initialize(
        &mut self,
        query: impl FnOnce(&mut [u8], &mut u32) -> Result<NvStatus, NvStatus>,
    ) -> Result<(), CacheError> {
        if self.initialized {
            return Ok(());
        }
        let mut scratch = match self.storage.allocate(256) {
            Ok(buffer) => buffer,
            Err(_) => {
                self.initialized = true;
                return Ok(());
            }
        };
        if scratch.as_ref().len() != 256 {
            self.storage.free(scratch);
            return Err(CacheError::Storage);
        }
        let mut bytes = 256;
        let result = match query(scratch.as_mut(), &mut bytes) {
            Ok(status) => self.build(scratch.as_ref(), status),
            Err(status) => Err(CacheError::Unavailable(status)),
        };
        self.storage.free(scratch);
        if result.is_ok() {
            self.initialized = true;
        }
        result
    }
    fn build(&mut self, text: &[u8], status: NvStatus) -> Result<(), CacheError> {
        if status != NvStatus::OK || text[0] == 0 {
            return Ok(());
        }
        let end = text
            .iter()
            .position(|b| *b == 0)
            .ok_or(CacheError::Unterminated)?;
        let mut at = 0;
        let mut count = 0;
        while at < end {
            let (_, next) = hex_token(text, at, end);
            at = next;
            count += 1;
            if count > self.values.len() {
                return Err(CacheError::Capacity);
            }
        }
        let bytes = (count + 1) * 4;
        let mut buffer = match self.storage.allocate(bytes) {
            Ok(buffer) => buffer,
            Err(_) => return Ok(()),
        };
        if buffer.as_ref().len() != bytes {
            self.storage.free(buffer);
            return Err(CacheError::Storage);
        }
        nv_rs_core::le::idx::put_u32(buffer.as_mut(), 0, (count + 1) as u32);
        at = 0;
        for (index, slot) in self.values.iter_mut().take(count).enumerate() {
            let (value, next) = hex_token(text, at, end);
            at = next;
            *slot = value;
            nv_rs_core::le::idx::put_u32(buffer.as_mut(), 4 + index * 4, value);
        }
        self.buffer = Some(buffer);
        self.count = count;
        Ok(())
    }
}
/// Actual046884 base16/delimiter0 scanner: skip nonhex, consume consecutive
/// hex with wrapping32-bit arithmetic. A trailing nonhex suffix produces0;
/// literal0x is not a special prefix (it parses0 then the following number).
fn hex_token(text: &[u8], mut at: usize, end: usize) -> (u32, usize) {
    fn digit(byte: u8) -> Option<u32> {
        match byte {
            b'0'..=b'9' => Some(u32::from(byte - b'0')),
            b'a'..=b'f' => Some(u32::from(byte - b'a' + 10)),
            b'A'..=b'F' => Some(u32::from(byte - b'A' + 10)),
            _ => None,
        }
    }
    while at < end && digit(text[at]).is_none() {
        at += 1;
    }
    let mut value = 0u32;
    while at < end {
        let Some(next) = digit(text[at]) else { break };
        value = value.wrapping_mul(16).wrapping_add(next);
        at += 1;
    }
    (value, at)
}
impl<S: nv_rs_core::gpu::rom_cache::Storage> Drop for Suppression<S> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.storage.free(buffer)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct HostCase {
        spec: [u32; 5],
        status: u32,
        out: [u8; 3],
    }
    struct ClassCase {
        spec: [u32; 4],
        status: u32,
        count: u32,
        digest: u64,
    }
    struct CacheCase {
        text: &'static str,
        query_status: u32,
        fail_alloc: usize,
        values: &'static [u32],
        allocations: &'static [usize],
        frees: usize,
        queries: usize,
    }
    include!("rm_device_control_vectors.rs");
    #[derive(Default)]
    struct AllocationState {
        allocations: std::vec::Vec<usize>,
        frees: usize,
        fail: usize,
    }
    struct Storage(std::rc::Rc<std::cell::RefCell<AllocationState>>);
    impl nv_rs_core::gpu::rom_cache::Storage for Storage {
        type Buffer = std::vec::Vec<u8>;
        fn allocate(&mut self, bytes: usize) -> Result<Self::Buffer, NvStatus> {
            let mut state = self.0.borrow_mut();
            state.allocations.push(bytes);
            if state.fail == state.allocations.len() {
                return Err(NvStatus(0x51));
            }
            Ok(std::vec![0xa5; bytes])
        }
        fn free(&mut self, _: Self::Buffer) {
            self.0.borrow_mut().frees += 1;
        }
    }
    #[test]
    fn original_uncached_registry_parser_allocations_cache_and_failures_match() {
        for c in CACHE_CASES {
            let allocations = std::rc::Rc::new(std::cell::RefCell::new(AllocationState {
                fail: c.fail_alloc,
                ..Default::default()
            }));
            let mut cache = Suppression::new(Storage(allocations.clone()));
            let mut queries = 0;
            cache
                .initialize(|bytes, length| {
                    queries += 1;
                    assert_eq!(*length, 256);
                    bytes[..c.text.len()].copy_from_slice(c.text.as_bytes());
                    bytes[c.text.len()] = 0;
                    Ok(NvStatus(c.query_status))
                })
                .unwrap();
            assert!(cache.initialized());
            assert_eq!(
                cache.values().unwrap(),
                c.values,
                "text {:?} status {} alloc {}",
                c.text,
                c.query_status,
                c.fail_alloc
            );
            cache
                .initialize(|_, _| panic!("initialized cache must not query again"))
                .unwrap();
            assert_eq!(allocations.borrow().allocations, c.allocations);
            assert_eq!(allocations.borrow().frees, c.frees);
            assert_eq!(queries, c.queries);
            let live = usize::from(!c.values.is_empty());
            drop(cache);
            assert_eq!(allocations.borrow().frees, c.frees + live);
        }
    }
    #[test]
    fn unavailable_registry_does_not_publish_cached_absence_and_can_retry() {
        let allocations = std::rc::Rc::new(std::cell::RefCell::new(AllocationState::default()));
        let mut cache = Suppression::new(Storage(allocations.clone()));
        assert_eq!(
            cache.initialize(|_, _| Err(NvStatus(0x56))),
            Err(CacheError::Unavailable(NvStatus(0x56)))
        );
        assert!(!cache.initialized());
        assert!(cache.values().is_err());
        cache
            .initialize(|bytes, _| {
                bytes[0] = 0;
                Ok(NvStatus::OK)
            })
            .unwrap();
        assert!(cache.initialized());
        assert_eq!(cache.values().unwrap(), []);
        assert_eq!(allocations.borrow().frees, 2);
    }
    fn digest(data: &[u8]) -> u64 {
        data.iter().fold(0xcbf29ce484222325, |sum, b| {
            (sum ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        })
    }
    #[test]
    fn original_hostcaps_presence_chipset_properties_and_bit_policy_match() {
        for c in HOST_CASES {
            let [present, coherent, vendor, device, br04] = c.spec;
            let mut bytes = [0xa5, 0x5a, 0xff];
            let status = host_caps_v2(
                &mut bytes,
                HostState {
                    kernel_bus_present: present != 0,
                    chipset_io_coherent: coherent != 0,
                    hostbridge_vendor: vendor as u16,
                    hostbridge_device: device as u16,
                    br04_present: br04 != 0,
                },
            );
            assert_eq!(status.0, c.status);
            assert_eq!(bytes, c.out);
        }
    }
    #[test]
    fn original_classlist_registered_rows_suppression_adjacent_duplicates_and_overflow_match() {
        for c in CLASS_CASES {
            let [count, pattern, suppress, api] = c.spec;
            let rows: std::vec::Vec<_> = (0..count)
                .map(|i| ClassEntry {
                    class: match pattern {
                        0 => i + 1,
                        1 => i / 2 + 1,
                        _ => i % 7,
                    },
                    engine: i % 5,
                })
                .collect();
            let suppressed: &[u32] = match suppress {
                0 => &[],
                1 => &[1, 3, 5],
                _ => &[0, 2, 4, 6],
            };
            let mut bytes = [0xa5; 804];
            let status = class_list_v2(
                &mut bytes,
                ClassState {
                    rows: &rows,
                    suppressed,
                },
                api != 0,
            );
            assert_eq!(status.0, c.status);
            assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), c.count);
            assert_eq!(digest(&bytes), c.digest);
        }
    }
}
