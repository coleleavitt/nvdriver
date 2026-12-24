extern crate std;
use super::*;
use crate::gpu::{registers::RegisterIo, wpr_blob::tests::sha256};
use std::{
    boxed::Box, collections::BTreeMap, format, string::String, string::ToString, vec, vec::Vec,
};

/// GPU+de0 in the oracle harness and on the traced V100.
pub(crate) const BOOT0: u32 = 0x1400_00a1;
pub(crate) const PRIMARY: u64 = 0x7_fde8_0000;
pub(crate) const SHADOW: u64 = 0x7_fdda_0000;
pub(crate) const REGION_BYTES: u32 = 0xe_0000;
pub(crate) const TRACED: Gv100Inputs = Gv100Inputs {
    region_base: PRIMARY,
    pmu_debug_word: 0,
    nvdec_select_word: Some(1),
    pmu_hwcfg: 0x400e_0100,
    sec2_hwcfg: 0x2042_0100,
};

pub(crate) struct Allocation {
    pub(crate) bytes: u64,
    pub(crate) address: Option<u64>,
    pub(crate) data: Vec<u8>,
}

/// Records every service call in the notation of the oracle harness.
#[derive(Default)]
pub(crate) struct Model {
    pub(crate) reads: BTreeMap<u32, Vec<u32>>,
    pub(crate) read_errors: BTreeMap<u32, NvStatus>,
    pub(crate) checks: Vec<u32>,
    pub(crate) inputs: BTreeMap<String, String>,
    pub(crate) trace: Vec<String>,
    /// The call that would add this trace entry fails with `CUT` and adds none. Later calls work again.
    pub(crate) cut_at: Option<usize>,
    pub(crate) allocations: Vec<Allocation>,
    pub(crate) addresses: Vec<u64>,
    fail: BTreeMap<String, (u32, u32)>,
    counts: BTreeMap<String, u32>,
    /// With a heap, allocations are placed by `mmu::placement`.
    heap: Option<crate::mmu::placement::InternalHeap<8>>,
    requests: Vec<Option<DescriptorRequest>>,
    /// The status Load logged for the PMU function at +2f8.
    pub(crate) pmu_status: Option<u32>,
    /// Recorded CE shadow-copy invocations (`_nv016753rm` -> `copy_region_ce`).
    pub(crate) ce_calls: Vec<(usize, usize, u64, u32)>,
    /// Optional status override for `copy_region_ce`.
    pub(crate) ce_status: Option<NvStatus>,
}

pub(crate) const CUT: NvStatus = NvStatus(0xffff);

impl Model {
    fn cut(&mut self) -> Result<(), NvStatus> {
        match self.cut_at {
            Some(at) if at == self.trace.len() => {
                self.cut_at = None;
                Err(CUT)
            }
            _ => Ok(()),
        }
    }
    pub(crate) fn n(&self, key: &str) -> u32 {
        u64::from_str_radix(&self.inputs[key], 16).unwrap() as u32
    }
    pub(crate) fn n64(&self, key: &str) -> u64 {
        u64::from_str_radix(&self.inputs[key], 16).unwrap()
    }
    fn failing(&mut self, kind: &str) -> u32 {
        let count = self.counts.entry(kind.to_string()).or_insert(0);
        *count += 1;
        match self.fail.get(kind) {
            Some((number, status)) if number == count => *status,
            _ => 0,
        }
    }
    fn place(&self, descriptor: usize) -> String {
        self.allocations[descriptor]
            .address
            .map_or("-".to_string(), |address| format!("{address:x}"))
    }
    fn at(&self, descriptor: usize) -> u64 {
        self.allocations[descriptor].address.unwrap()
    }
    fn add(&mut self, bytes: u64, address: Option<u64>) -> usize {
        self.allocations.push(Allocation {
            bytes,
            address,
            data: if address.is_some() && bytes <= 0x10_0000 {
                vec![0; bytes as usize]
            } else {
                Vec::new()
            },
        });
        self.allocations.len() - 1
    }
    fn mapping(&mut self, kind: &str, descriptor: usize, flags: u32) -> bool {
        let failed = self.failing(kind) != 0;
        self.trace.push(format!(
            "{kind}:{:x}:{:x}:{flags:x}{}",
            self.at(descriptor),
            self.allocations[descriptor].bytes,
            if failed { ":fail" } else { "" }
        ));
        !failed
    }
}

impl RegisterIo for Model {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.cut()?;
        if let Some(status) = self.read_errors.get(&offset).copied() {
            self.trace.push(format!("r:{offset:x}:err:{:x}", status.0));
            return Err(status);
        }
        let values = self
            .reads
            .get_mut(&offset)
            .unwrap_or_else(|| panic!("unexpected read of {offset:x}"));
        let value = if values.len() > 1 {
            values.remove(0)
        } else {
            values[0]
        };
        self.trace.push(format!("r:{offset:x}:{value:x}"));
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.cut()?;
        self.trace.push(format!("w:{offset:x}:{value:x}"));
        Ok(())
    }
}

impl clock_gating::Services for Model {
    /// The SEC2 reset loads no clock-gating table; the PMU reset of the
    /// unload does, and its harness answers every feature query with zero.
    fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
        self.cut()?;
        assert!(
            self.inputs.contains_key("ps"),
            "the SEC2 reset loads no table"
        );
        self.trace.push(format!("fs:{feature:x}:{descriptor:x}:0"));
        Ok(0)
    }
    fn record_feature(
        &mut self,
        feature: u32,
        descriptor: u32,
        flag: bool,
    ) -> Result<(), NvStatus> {
        self.cut()?;
        self.trace.push(format!(
            "rf:{feature:x}:{descriptor:x}:{:x}",
            u8::from(flag)
        ));
        Ok(())
    }
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
    fn graphics_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        panic!()
    }
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        panic!()
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
    fn child_slot_118(&mut self, _: bool) -> Result<(), NvStatus> {
        panic!()
    }
    fn child_slot_178(&mut self, _: u32) -> Result<bool, NvStatus> {
        panic!()
    }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        panic!()
    }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
}

impl flcn::Io for Model {
    type Timeout = ();
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        self.cut()?;
        self.trace.push(format!("t:{microseconds:x}"));
        Ok(())
    }
    fn timeout_reset(&mut self) -> Result<(), NvStatus> {
        self.trace.push("tr".to_string());
        Ok(())
    }
    fn timeout_start(&mut self, microseconds: u32, flags: u32) -> Result<(), NvStatus> {
        self.cut()?;
        self.trace.push(format!("ts:{microseconds:x}:{flags:x}"));
        Ok(())
    }
    fn timeout_check(&mut self, _: &mut (), line: u32) -> Result<NvStatus, NvStatus> {
        self.cut()?;
        let status = if self.checks.is_empty() {
            0
        } else {
            self.checks.remove(0)
        };
        self.trace.push(format!("tc:{line:x}:{status:x}"));
        Ok(NvStatus(status))
    }
    fn fifo_lookup(
        &mut self,
        input_type: u32,
        input: u32,
        output_type: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        let (status, value) = match (input_type, output_type) {
            (0, 8) => (self.n("ia"), self.n("ix")),
            (8, 6) => (self.n("ba"), self.n("bx")),
            other => panic!("FIFO lookup {other:?}"),
        };
        let out = if status == 0 { value } else { 0 };
        self.trace.push(format!(
            "fi:{input_type:x}:{input:x}:{output_type:x}:{status:x}:{out:x}"
        ));
        Ok(if status == 0 {
            Ok(value)
        } else {
            Err(NvStatus(status))
        })
    }
    fn gpu_section(&mut self, begin: bool) -> Result<(), NvStatus> {
        self.cut()?;
        self.trace.push(format!("gs:{:x}", u32::from(begin)));
        Ok(())
    }
    fn lsfm_manages_falcon(&mut self) -> Result<bool, NvStatus> {
        panic!()
    }
    fn vbios_slot_270(&mut self) -> Result<bool, NvStatus> {
        // Only the unload asks (OBJACR+390); its harness answers false.
        assert!(self.inputs.contains_key("a390"));
        Ok(false)
    }
    fn fuse_register_67c(&mut self) -> Result<u32, NvStatus> {
        panic!()
    }
    fn gpu_slot_3b8(&mut self) -> Result<bool, NvStatus> {
        panic!()
    }
}

impl acr_wpr_region::Services for Model {
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        Services::gpu_check(self)
    }
    fn log_region(&mut self, _: u32, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl Services for Model {
    type Descriptor = usize;
    fn descriptor_create(
        &mut self,
        request: DescriptorRequest,
    ) -> Result<Result<usize, NvStatus>, NvStatus> {
        let status = self.failing("create");
        self.trace.push(format!(
            "dc:{:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{status:x}",
            request.bytes,
            request.alignment,
            u32::from(request.contiguous),
            request.space,
            request.cache,
            request.flags
        ));
        if status != 0 {
            return Ok(Err(NvStatus(status)));
        }
        let descriptor = self.add(request.bytes, None);
        self.requests.resize(descriptor + 1, None);
        self.requests[descriptor] = Some(request);
        Ok(Ok(descriptor))
    }
    fn descriptor_allocate(
        &mut self,
        descriptor: usize,
        tag: u32,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let status = self.failing("allocate");
        let bytes = self.allocations[descriptor].bytes;
        if status != 0 {
            self.trace.push(format!("da:{tag:x}:{bytes:x}:{status:x}"));
            return Ok(Err(NvStatus(status)));
        }
        let address = match &mut self.heap {
            Some(heap) => {
                heap.allocate(placement_request(self.requests[descriptor].unwrap()))
                    .unwrap()
                    .address
            }
            None => self.addresses.remove(0),
        };
        self.allocations[descriptor].address = Some(address);
        if bytes <= 0x10_0000 {
            self.allocations[descriptor].data = vec![0; bytes as usize];
        }
        self.trace
            .push(format!("da:{tag:x}:{bytes:x}:0:{address:x}"));
        Ok(Ok(address))
    }
    fn descriptor_free(&mut self, descriptor: usize) -> Result<(), NvStatus> {
        self.trace.push(format!("df:{}", self.place(descriptor)));
        Ok(())
    }
    fn descriptor_destroy(&mut self, descriptor: usize) -> Result<(), NvStatus> {
        self.trace.push(format!("dd:{}", self.place(descriptor)));
        Ok(())
    }
    fn map(&mut self, descriptor: usize, flags: u32) -> Result<bool, NvStatus> {
        Ok(self.mapping("m", descriptor, flags))
    }
    fn unmap(&mut self, descriptor: usize, flags: u32) -> Result<(), NvStatus> {
        self.trace
            .push(format!("u:{:x}:{flags:x}", self.at(descriptor)));
        Ok(())
    }
    fn transfer_begin(&mut self, descriptor: usize, flags: u32) -> Result<bool, NvStatus> {
        Ok(self.mapping("M", descriptor, flags))
    }
    fn transfer_end(&mut self, descriptor: usize, flags: u32) -> Result<(), NvStatus> {
        self.trace
            .push(format!("U:{:x}:{flags:x}", self.at(descriptor)));
        Ok(())
    }
    fn copy_to(&mut self, descriptor: usize, offset: u64, bytes: &[u8]) -> Result<(), NvStatus> {
        self.trace.push(format!(
            "c:{:x}+{:x}:{}",
            self.at(descriptor) + offset,
            bytes.len(),
            &sha256(bytes)[..16]
        ));
        let start = offset as usize;
        self.allocations[descriptor].data[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn store_words(
        &mut self,
        descriptor: usize,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), NvStatus> {
        assert_eq!(bytes.len() % 4, 0);
        self.trace.push(format!(
            "s:{:x}+{:x}",
            self.at(descriptor) + offset,
            bytes.len()
        ));
        let start = offset as usize;
        self.allocations[descriptor].data[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn copy_from(
        &mut self,
        descriptor: usize,
        offset: u64,
        bytes: &mut [u8],
    ) -> Result<(), NvStatus> {
        self.trace.push(format!(
            "l:{:x}+{:x}",
            self.at(descriptor) + offset,
            bytes.len()
        ));
        let start = offset as usize;
        bytes.copy_from_slice(&self.allocations[descriptor].data[start..start + bytes.len()]);
        Ok(())
    }
    fn fill(&mut self, descriptor: usize, value: u8) -> Result<NvStatus, NvStatus> {
        let bytes = self.allocations[descriptor].bytes;
        self.trace
            .push(format!("z:{:x}:{bytes:x}:{value:x}", self.at(descriptor)));
        self.allocations[descriptor].data.fill(value);
        Ok(NvStatus::OK)
    }
    fn os_flush(&mut self, descriptor: usize, bytes: u64) -> Result<(), NvStatus> {
        self.trace
            .push(format!("of:{:x}:{bytes:x}", self.at(descriptor)));
        Ok(())
    }
    fn copy_buffer(&mut self, bytes: u64) -> Result<bool, NvStatus> {
        if self.n("buffer") == 0 {
            self.trace.push(format!("al:{bytes:x}:fail"));
            return Ok(false);
        }
        Ok(true)
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        self.trace.push("bf".to_string());
        Ok(())
    }
    fn address_space_create(
        &mut self,
        start: u64,
        limit: u64,
        flags: u64,
    ) -> Result<NvStatus, NvStatus> {
        let status = self.failing("vas");
        self.trace.push(format!(
            "vc:90f1:1:{start:x}:{limit:x}:{flags:x}:{status:x}"
        ));
        Ok(NvStatus(status))
    }
    fn address_space_pin(&mut self) -> Result<NvStatus, NvStatus> {
        let status = self.failing("pin");
        self.trace.push(format!("vp:{status:x}"));
        Ok(NvStatus(status))
    }
    fn instance_block_init(&mut self, instance: usize) -> Result<NvStatus, NvStatus> {
        let status = self.failing("instance");
        self.trace
            .push(format!("vi:{:x}:ffffffff:{status:x}", self.at(instance)));
        Ok(NvStatus(status))
    }
    fn page_size(&mut self, descriptor: usize) -> Result<NvStatus, NvStatus> {
        let status = self.failing("pagesize");
        self.trace
            .push(format!("ps:{:x}:0:1:{status:x}", self.at(descriptor)));
        Ok(NvStatus(status))
    }
    fn address_space_map(
        &mut self,
        descriptor: usize,
        flags: u64,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let status = self.failing("vmap");
        self.trace.push(format!(
            "vm:{:x}:{:x}:{flags:x}:0:0:ffffffffffffffff:{status:x}",
            self.at(descriptor),
            self.allocations[descriptor].bytes
        ));
        Ok(if status == 0 {
            Ok(u64::from(self.n("va")))
        } else {
            Err(NvStatus(status))
        })
    }
    fn address_space_unmap(&mut self, address: u64, descriptor: usize) -> Result<(), NvStatus> {
        self.trace
            .push(format!("vu:{address:x}:{:x}:0", self.at(descriptor)));
        Ok(())
    }
    fn address_space_unpin(&mut self) -> Result<(), NvStatus> {
        self.trace.push("vq".to_string());
        Ok(())
    }
    fn address_space_destroy(&mut self) -> Result<(), NvStatus> {
        self.trace.push("vd".to_string());
        Ok(())
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        let value = self.n("k1");
        self.trace.push(format!("k1:{value:x}"));
        Ok(value != 0)
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        self.trace.push("lp".to_string());
        Ok(())
    }
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus> {
        // Rows with `vreal` executed the real _nv060173rm and _nv060210rm.
        if self.inputs.contains_key("vreal") {
            return crate::gpu::acr_inputs::vbios_slot_238(self, argument);
        }
        assert_eq!(argument, 6);
        let value = self.n("v238");
        self.trace.push(format!("v8:{value:x}"));
        Ok(value)
    }
    fn vbios_slot_240(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        assert!(self.inputs.contains_key("vreal"));
        crate::gpu::acr_inputs::vbios_slot_240(self, index, value)
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        self.trace.push("pd".to_string());
        Ok(())
    }
    fn pmu_slot_2f8_status(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        assert!(self.pmu_status.replace(status.0).is_none());
        Ok(())
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        let status = self.n("g6");
        self.trace.push(format!("g6:{status:x}"));
        Ok(NvStatus(status))
    }
    fn copy_region_ce(
        &mut self,
        dst: usize,
        src: usize,
        bytes: u64,
        flags: u32,
    ) -> Result<NvStatus, NvStatus> {
        self.ce_calls.push((dst, src, bytes, flags));
        Ok(self.ce_status.unwrap_or(NvStatus::OK))
    }
}

fn parse(text: &str) -> BTreeMap<String, String> {
    text.split_whitespace()
        .map(|item| {
            let (key, value) = item.split_once('=').unwrap();
            (key.to_string(), value.to_string())
        })
        .collect()
}

pub(crate) fn numbers(text: &str, separator: char) -> Vec<u64> {
    text.split(separator)
        .filter(|item| !item.is_empty())
        .map(|item| u64::from_str_radix(item, 16).unwrap())
        .collect()
}

pub(crate) fn model(settings: &str, reads: &str, checks: &str, addresses: &[u64]) -> Model {
    let inputs = parse(settings);
    let fail = inputs["fail"]
        .split(',')
        .filter(|item| !item.is_empty())
        .map(|item| {
            let fields: Vec<&str> = item.split(':').collect();
            (
                fields[0].to_string(),
                (
                    fields[1].parse().unwrap(),
                    u32::from_str_radix(fields[2], 16).unwrap(),
                ),
            )
        })
        .collect();
    Model {
        reads: reads
            .split_whitespace()
            .map(|item| {
                let (offset, values) = item.split_once('=').unwrap();
                (
                    u32::from_str_radix(offset, 16).unwrap(),
                    numbers(values, ',').into_iter().map(|v| v as u32).collect(),
                )
            })
            .collect(),
        checks: numbers(checks, ',').into_iter().map(|v| v as u32).collect(),
        inputs,
        addresses: addresses.to_vec(),
        fail,
        ..Model::default()
    }
}

fn properties(model: &Model) -> Properties {
    Properties {
        copy_engine: model.n("a385") != 0,
        shadow: model.n("a386") != 0,
        system_primary: model.n("a392") != 0,
        backup: model.n("a529") != 0,
    }
}

/// Region record 1 as the harness leaves it before every Load case.
fn traced_regions(model: &mut Model) -> Regions<usize> {
    let primary = model.add(u64::from(REGION_BYTES), Some(PRIMARY));
    let shadow = model.add(u64::from(REGION_BYTES), Some(SHADOW));
    Regions {
        primary: (primary, PRIMARY),
        shadow: Some((shadow, SHADOW)),
        backup: None,
        bytes: REGION_BYTES,
        alignment: REGION_ALIGNMENT,
        masks: [0xc, 0xc],
        clients: 2,
        request_id: 1,
        request_mapped: true,
    }
}

fn run_inputs(model: &Model) -> RunInputs {
    RunInputs {
        properties: properties(model),
        gpu: GpuFlags {
            byte_915: true,
            byte_917: model.n("g917") != 0,
            byte_918: model.n("g918") != 0,
            byte_919: false,
            byte_926: model.n("g926") != 0,
        },
        mc_present: model.n("mc") != 0,
        gpu_91c: model.n("g91c") != 0,
        gpu_997: false,
        gpu_1e70_108: model.n("k108") != 0,
        lpwr_234: model.n("lp234") != 0,
        instance_space: model.n("space"),
        stale: [0; 3],
        max_imem_words: 0x4000,
    }
}

fn after_inputs(model: &Model) -> AfterInputs {
    let store = model.n64("store");
    AfterInputs {
        acr_382: model.n("a382") != 0,
        memory_8cef: model.n("m8cef") != 0,
        store: (store != 0).then_some(store),
        max_index_writes: 8,
    }
}

fn falcon_of(model: &Model) -> (Falcon, Sec2State) {
    let mut falcon = gv100_sec2(BOOT0);
    // What the manager's Load leaves in the harness state.
    falcon.byte_3a7 = true;
    falcon.word_582 = model.n("f582") as u16;
    falcon.byte_3b4 = model.n("f3b4") != 0;
    falcon.byte_3a6 = model.n("f3a6") != 0;
    let state = Sec2State {
        byte_3aa: true,
        byte_3b5: model.n("f3b5") != 0,
        ..Sec2State::default()
    };
    (falcon, state)
}

fn state_text(falcon: &Falcon, state: &Sec2State) -> String {
    format!(
        "3a5={:x} 3a7={:x} 3aa={:x} 3b1={:x} 582={:x} 628={:x} 638=0",
        u8::from(falcon.byte_3a5),
        u8::from(falcon.byte_3a7),
        u8::from(state.byte_3aa),
        u8::from(state.byte_3b1),
        falcon.word_582 & 0xff,
        u8::from(state.byte_628)
    )
}

pub(crate) fn status_of(result: Result<NvStatus, Error>) -> String {
    match result {
        Ok(status) => format!("{:x}", status.0),
        Err(error) => format!("{error:?}"),
    }
}

fn record(regions: &Regions<usize>) -> String {
    let place = |slot: Option<(usize, u64)>| slot.map_or("-".to_string(), |s| format!("{:x}", s.1));
    format!(
        "{:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{}:{},0:0:0:0:0:-:-:-",
        regions.masks[0],
        regions.masks[1],
        regions.bytes,
        regions.alignment,
        regions.clients,
        regions.primary.1,
        place(regions.shadow),
        place(regions.backup)
    )
}

#[test]
fn registered_size_and_single_region() {
    let mut model = model("fail=", "", "", &[PRIMARY, SHADOW]);
    let request = Request {
        id: 1,
        bytes: 0xc_1000,
        alignment: 0x2_0000,
        masks: [0xc, 0xc],
        external: false,
    };
    assert_eq!(
        registered_bytes(request, Properties::GV100_CPU_COPY),
        (0xe_0000, 0x2_0000)
    );
    let regions = init_locked(&mut model, Some(request), Properties::GV100_CPU_COPY)
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(regions.primary.1, PRIMARY);
    assert_eq!(regions.shadow.unwrap().1, SHADOW);
    assert_eq!(
        model.trace,
        [
            "dc:e0000:20000:1:2:1:4:0",
            "da:16:e0000:0:7fde80000",
            "dc:e0000:20000:1:2:1:4:0",
            "da:17:e0000:0:7fdda0000"
        ]
    );
    assert_eq!(
        init_locked(&mut model, None, Properties::GV100_CPU_COPY),
        Ok(Ok(None))
    );
}

#[test]
fn store_guard() {
    let reads = "12006c=10 100cd4=7fde802,7fdf403,1ffffe04,5";
    let inputs = |store| AfterInputs {
        acr_382: true,
        memory_8cef: false,
        store,
        max_index_writes: 8,
    };
    for (store, expected) in [
        (None, 0),
        (Some(0x7_fdfa_0000), 0),
        (Some(0x7_fdf0_0000), 0x40),
        (Some(0x7_fbe9_0000), 0x40),
        (Some(0x7_fbe8_0000), 0),
    ] {
        let mut model = model("fail=", reads, "", &[]);
        assert_eq!(
            check_after(&mut model, inputs(store)),
            Ok(NvStatus(expected)),
            "{store:x?}"
        );
    }
}

#[test]
fn traced_v100_heap_places_the_primary_and_the_shadow() {
    use crate::mmu::placement;
    // Registers of transcript lines 37529-37598, as in the placement test.
    let first_open = placement::first_open(placement::Inputs {
        framebuffer_range: 0x20a,
        hidden_bytes: 0x809_1000,
        ltc_geometry: 0x401c_0002,
        ltc_count: 0x10,
        workaround: false,
        attribute_bytes: 0,
        other_heap_bytes: 0,
    })
    .unwrap();
    let after_test = first_open.heap_after_test().unwrap();
    let heap = placement::InternalHeap::<8>::new(first_open.internal_base, 0x7_fdf7_f000).unwrap();
    assert_eq!(
        after_test.free_ranges().last(),
        heap.free_ranges().last(),
        "the free range below the flush page"
    );
    let mut model = model("fail=", "", "", &[]);
    model.heap = Some(heap);
    let request = Request {
        id: 1,
        bytes: 0xc_1000,
        alignment: 0x2_0000,
        masks: [0xc, 0xc],
        external: false,
    };
    let regions = init_locked(&mut model, Some(request), Properties::GV100_CPU_COPY)
        .unwrap()
        .unwrap()
        .unwrap();
    // 0x100cd4 index 2 reads 0x7fde802 after the run (transcript line 147254).
    assert_eq!(regions.primary.1, PRIMARY);
    // Not in the transcript; the next request of the same shape on that heap.
    assert_eq!(regions.shadow.unwrap().1, SHADOW);
}

pub(crate) struct Firmware {
    pub(crate) bytes: Vec<u8>,
}
pub(crate) fn firmware() -> Firmware {
    Firmware {
        bytes: std::fs::read(
            std::env::var_os("NV_RS_GV100_FIRMWARE").expect("extract the container"),
        )
        .unwrap(),
    }
}

/// The region image for the traced register values with `debug` as bit 20
/// of 0x10ac08.
pub(crate) fn composed_image(
    pack: &Pack<'_>,
    workspace: &mut Workspace,
    used: &Gv100Inputs,
) -> (Vec<u8>, Composed) {
    let mut scratch = vec![0u8; wpr_blob::gv100_scratch_bytes(pack).unwrap()];
    let mut output = vec![0u8; REGION_BYTES as usize];
    let composed =
        wpr_blob::compose_gv100(pack, used, workspace, &mut scratch, &mut output).unwrap();
    (output, composed)
}

#[test]
#[ignore = "requires the GV100 firmware container"]
fn gv100_region_writer_visits_only_registered_falcons() {
    let firmware = firmware();
    let pack = Pack::parse(&firmware.bytes).unwrap();
    let used = Gv100Inputs {
        nvdec_select_word: None,
        ..TRACED
    };
    let mut workspace = Box::new(Workspace::new());
    let (image, composed) = composed_image(&pack, &mut workspace, &used);
    let mut io = Model {
        reads: BTreeMap::from([
            (flcn::REG_10AC08, vec![used.pmu_debug_word]),
            (PMU_BASE + HWCFG, vec![used.pmu_hwcfg]),
            (SEC2_BASE + HWCFG, vec![used.sec2_hwcfg]),
        ]),
        ..Model::default()
    };
    let region = io.add(
        composed.request.allocation_bytes.into(),
        Some(used.region_base),
    );
    assert_eq!(
        write_region_image(&mut io, region, &image, &composed, &used),
        Ok(NvStatus::OK)
    );
    let reads: Vec<_> = io
        .trace
        .iter()
        .filter(|entry| entry.starts_with("r:"))
        .collect();
    let debug = "r:10ac08:0";
    // _nv043215rm on FECS, GPCCS, PMU and SEC2 registered in that order.
    assert_eq!(
        reads.into_iter().map(String::as_str).collect::<Vec<_>>(),
        [
            debug,
            debug,
            debug,
            debug,
            debug,
            debug,
            "r:10a108:400e0100",
            debug,
            debug,
            debug,
            debug,
            "r:87108:20420100",
        ]
    );
}

#[test]
#[ignore = "requires the original-instruction oracle and the GV100 firmware container"]
fn compare_original_acr_load() {
    let oracle = std::fs::read_to_string(
        std::env::var_os("NV_RS_ACR_LOAD_ORACLE").expect("run the oracle harness first"),
    )
    .unwrap();
    let firmware = firmware();
    let pack = Pack::parse(&firmware.bytes).unwrap();
    let mut workspace = Box::new(Workspace::new());
    let (image, composed) = composed_image(&pack, &mut workspace, &TRACED);
    let mut scratch = vec![0u8; scratch_bytes(&pack).unwrap()];
    let mut buffer = vec![0u8; REGION_BYTES as usize];
    let mut counts = BTreeMap::new();
    let mut compared_images = 0;
    for (number, line) in oracle.lines().enumerate() {
        let fields: Vec<&str> = line.split('|').collect();
        let context = format!("row {} {} {}", number + 1, fields[0], fields[1]);
        *counts.entry(fields[0].to_string()).or_insert(0u32) += 1;
        match fields[0] {
            "I" => {
                let settings = format!("{} a385=0", fields[1]);
                let addresses = numbers(fields[3], ',');
                let mut model = model(&settings, "", "", &addresses);
                let request = match fields[2] {
                    "" => None,
                    "lsfm" => {
                        // The manager asks for 4 KiB alignment when OBJACR+392 is set.
                        let asked = crate::gpu::lsf_entry::AllocationRequest::for_lsf(
                            composed.total_bytes,
                            model.n("a392") != 0,
                            false,
                            false,
                        )
                        .unwrap();
                        Some(Request {
                            alignment: asked.alignment,
                            ..Request::from_image(&composed)
                        })
                    }
                    text => {
                        let words = numbers(text, ':');
                        Some(Request {
                            id: words[0] as u32,
                            bytes: words[1] as u32,
                            alignment: words[2] as u32,
                            masks: [words[3] as u32, words[4] as u32],
                            external: words[5] != 0,
                        })
                    }
                };
                let chosen = properties(&model);
                let result = init_locked(&mut model, request, chosen).unwrap();
                assert_eq!(model.trace.join(" "), fields[9], "{context}");
                match result {
                    Ok(regions) => {
                        assert_eq!(fields[4], "0", "{context}");
                        let Some(regions) = regions else {
                            assert_eq!(fields[5], "0:2:1", "{context}");
                            continue;
                        };
                        assert_eq!(fields[5], "1:2:1", "{context}");
                        assert_eq!(record(&regions), fields[6], "{context}");
                        let request = request.unwrap();
                        let (bytes, alignment) = registered_bytes(request, properties(&model));
                        let place = if regions.request_mapped {
                            format!("0+{bytes:x}")
                        } else {
                            "-".to_string()
                        };
                        assert_eq!(
                            format!(
                                "{:x}:{bytes:x}:{alignment:x}:{:x}:{:x}:1:1:{place}",
                                request.id, request.masks[0], request.masks[1]
                            ),
                            fields[7],
                            "{context}"
                        );
                    }
                    Err(status) => {
                        assert_eq!(format!("{:x}", status.0), fields[4], "{context}");
                        assert_eq!(fields[5], "0:0:0", "{context}");
                    }
                }
            }
            "H" | "L" => {
                let mut model = model(
                    fields[1],
                    fields[2],
                    fields[3],
                    &[0x7_fdf7_9000, 0x7_fdf7_8000],
                );
                let regions = traced_regions(&mut model);
                let (mut falcon, mut state) = falcon_of(&model);
                let run = run_inputs(&model);
                let result = if fields[0] == "H" {
                    run_hs(
                        &mut model,
                        &pack,
                        &mut workspace,
                        &mut scratch,
                        &mut buffer,
                        &regions,
                        &mut falcon,
                        &mut state,
                        &run,
                    )
                } else {
                    let after = after_inputs(&model);
                    let skip = model.n("g4de5") != 0 || model.n("g90e") != 0;
                    load(
                        &mut model,
                        &pack,
                        &mut workspace,
                        &mut scratch,
                        &mut buffer,
                        &mut falcon,
                        &mut state,
                        &LoadInputs {
                            regions: &regions,
                            image: &image,
                            composed: &composed,
                            used: &TRACED,
                            run,
                            after,
                            skip_memory_1058: skip,
                        },
                    )
                };
                assert_eq!(status_of(result), fields[4], "{context}");
                // Load logs the status of the PMU function at +2f8 only when
                // it is not zero: here only the wait that ended by time.
                if fields[0] == "L" {
                    let timed_out = fields[7].split(' ').any(|event| event == "pd");
                    assert_eq!(model.pmu_status, timed_out.then_some(0x65), "{context}");
                }
                // The traced case: the uploaded image, byte for byte.
                if fields[0] == "L" && model.n("k108") == 1 {
                    let original = std::fs::read(
                        std::env::var_os("NV_RS_ACR_HS_IMAGE")
                            .expect("target/gpu-stage/original-acr-hs-image-gv100.bin"),
                    )
                    .unwrap();
                    assert_eq!(original.len(), 18_176);
                    assert!(model.allocations[2].data == original, "{context}");
                    compared_images += 1;
                }
                let mut expected = state_text(&falcon, &state);
                if fields[0] == "L" {
                    expected += &format!(" p={}", sha256(&model.allocations[0].data));
                }
                expected += &format!(" q={}", sha256(&model.allocations[1].data));
                assert_eq!(expected, fields[5], "{context}");
                let actual = model.trace.join(" ");
                if actual != fields[7] {
                    let expected: Vec<&str> = fields[7].split(' ').collect();
                    let position = model
                        .trace
                        .iter()
                        .zip(&expected)
                        .position(|(a, e)| a != e)
                        .unwrap_or(model.trace.len().min(expected.len()));
                    panic!(
                        "{context}: event {position}: {:?} instead of {:?} (after {:?})",
                        model.trace.get(position),
                        expected.get(position),
                        &model.trace[position.saturating_sub(4)..position]
                    );
                }
            }
            "C" => {
                let mut model = model(fields[1], fields[2], "", &[]);
                let regions = traced_regions(&mut model);
                let chosen = properties(&model);
                let result = check_regions(&mut model, &regions, chosen);
                assert_eq!(status_of(result), fields[4], "{context}");
                assert_eq!(model.trace.join(" "), fields[7], "{context}");
            }
            "P" => {
                let mut model = model(fields[1], fields[2], fields[3], &[]);
                let result = pmu_slot_2f8(&mut model);
                assert_eq!(status_of(result), fields[4], "{context}");
                assert_eq!(model.trace.join(" "), fields[7], "{context}");
                assert!(model.checks.is_empty(), "{context}");
            }
            "R" => {
                let mut model = model(fields[1], fields[2], "", &[]);
                let after = after_inputs(&model);
                let result = check_after(&mut model, after);
                assert_eq!(status_of(result), fields[4], "{context}");
                assert_eq!(model.trace.join(" "), fields[7], "{context}");
            }
            other => panic!("unknown row kind {other}"),
        }
    }
    assert_eq!(counts.len(), 6, "{counts:?}");
    // 224 I, 248 H, 35 C, 50 R and 16 L rows as regenerated on 2026-11-19
    // (the first 573 rows, unchanged), then 4 L and 153 P rows for the PMU
    // function Load calls first (2026-11-20).
    assert_eq!(counts.values().sum::<u32>(), 730, "{counts:?}");
    assert_eq!(counts["P"], 153, "{counts:?}");
    assert_eq!(counts["L"], 20, "{counts:?}");
    assert_eq!(compared_images, 1);
    std::println!("cases by kind: {counts:?}");
}

/// A model whose scratch-register services are the GV100 register bodies.
fn pmu_model(reads: &str, checks: &str) -> Model {
    model("fail= vreal=1", reads, checks, &[])
}

/// The state every hardware run found on a GPU the original driver had
/// released: PMU CPUCTL 0x20 (not halted). With field 15:12 of scratch
/// register 6 equal to 1 the function sets bit 9 of scratch register 1 and
/// waits; any other field, or a halted PMU, writes nothing.
#[test]
fn a_running_pmu_is_asked_to_stop_before_the_load() {
    let mut model = pmu_model("1598=22081045 10a100=20,20,10 1584=8045", "");
    assert_eq!(pmu_slot_2f8(&mut model), Ok(NvStatus::OK));
    assert_eq!(
        model.trace.join(" "),
        "r:1598:22081045 r:10a100:20 r:1584:8045 w:1584:8245 ts:2710:0 r:10a100:20 \
         tc:101:0 r:10a100:10"
    );
    // Never halting: the capture and the timeout status, after the interval.
    let mut model = pmu_model("1598=1000 10a100=20 1584=0", "0,65");
    assert_eq!(pmu_slot_2f8(&mut model), Ok(flcn::TIMEOUT));
    assert_eq!(
        model.trace.join(" "),
        "r:1598:1000 r:10a100:20 r:1584:0 w:1584:200 ts:2710:0 r:10a100:20 tc:101:0 \
         r:10a100:20 tc:101:65 r:10a100:20 pd"
    );
    for reads in [
        "1598=22082045 10a100=20",
        "1598=0 10a100=20",
        "1598=22081045 10a100=10",
        "1598=22081045 10a100=50",
    ] {
        let mut model = pmu_model(reads, "");
        assert_eq!(pmu_slot_2f8(&mut model), Ok(NvStatus::OK), "{reads}");
        assert_eq!(model.trace.len(), 2, "{reads}");
    }
}

/// The two calls of the PMU function at +2f8 in the traced first open (by
/// OBJACR Load and by the PMU's Load): transcript lines 140590-140591 and
/// 147278-147279. The PMU was halted both times, so the branch into PMU+2f0
/// has no transcript counterpart; its evidence is the P rows of the oracle.
#[test]
#[ignore = "requires the physical transcript target/trace/b3-bar0.txt"]
fn pmu_function_reproduces_transcript_lines_140590_and_147278() {
    let path = std::env::var_os("NV_RS_B3_BAR0_TRANSCRIPT").expect("the BAR0 transcript");
    let transcript = std::fs::read_to_string(path).unwrap();
    let lines: Vec<&str> = transcript.lines().collect();
    for first in [140_590usize, 147_278] {
        let mut expected = Vec::new();
        let mut reads = Vec::new();
        for line in &lines[first - 1..first + 1] {
            let fields: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(fields[0], "R");
            let offset = u32::from_str_radix(fields[1], 16).unwrap();
            let value = u32::from_str_radix(fields[2].trim_start_matches("0x"), 16).unwrap();
            expected.push(format!("r:{offset:x}:{value:x}"));
            reads.push(format!("{offset:x}={value:x}"));
        }
        let mut model = pmu_model(&reads.join(" "), "");
        assert_eq!(pmu_slot_2f8(&mut model), Ok(NvStatus::OK));
        assert_eq!(model.trace, expected, "line {first}");
        assert_eq!(expected[0], "r:1598:22082045");
    }
}

fn stop_inputs() -> RunInputs {
    RunInputs {
        properties: Properties::GV100_CPU_COPY,
        gpu: GpuFlags {
            byte_915: true,
            byte_917: false,
            byte_918: false,
            byte_919: false,
            byte_926: false,
        },
        mc_present: true,
        gpu_91c: false,
        gpu_997: false,
        gpu_1e70_108: true,
        lpwr_234: false,
        instance_space: SPACE_FRAMEBUFFER,
        stale: [0; 3],
        max_imem_words: 0x4000,
    }
}

#[test]
fn stopping_sec2_clears_its_enable_bit_before_anything_else_is_read() {
    // SEC2 is engine index 0x10 with reset bit 14 on the traced board.
    let mut io = model(
        "fail= ia=0 ix=10 ba=0 bx=e",
        "200=1fecdff1 87048=3 873c0=0 87040=0 8710c=0",
        "",
        &[],
    );
    let mut falcon = gv100_sec2(BOOT0);
    falcon.byte_3a6 = true;
    assert_eq!(stop_sec2(&mut io, &mut falcon, &stop_inputs()), Ok(()));
    assert!(!falcon.byte_3a5);
    let writes: Vec<&str> = io
        .trace
        .iter()
        .filter(|event| event.starts_with("w:"))
        .map(String::as_str)
        .collect();
    assert_eq!(
        writes,
        [
            // Interrupt enables off, every interrupt masked.
            "w:87048:0",
            "w:87014:ffffffff",
            // PMC enable without bit 14.
            "w:200:1fec9ff1",
            // The engine reset pulse and the mailbox of the scrub wait.
            "w:873c0:1",
            "w:873c0:0",
            "w:87040:0",
        ]
    );

    // With the bit already clear nothing is written.
    let mut io = model("fail= ia=0 ix=10 ba=0 bx=e", "200=1fec9ff1", "", &[]);
    assert_eq!(stop_sec2(&mut io, &mut falcon, &stop_inputs()), Ok(()));
    assert!(io.trace.iter().all(|event| !event.starts_with("w:")));
}

#[test]
fn gather_copy_engine_branch_matches_nv016753rm() {
    let mut io = Model::default();
    let regions = traced_regions(&mut io);
    let props = Properties {
        copy_engine: true,
        shadow: true,
        system_primary: false,
        backup: false,
    };
    let mut desc = [0u8; 0x78];
    let mut shadow_buf = vec![0u8; 16];
    let st = gather(&mut io, &regions, props, &mut desc, &mut shadow_buf).unwrap();
    assert_eq!(st, NvStatus::OK);
    assert_eq!(
        io.ce_calls,
        vec![(
            regions.shadow.unwrap().0,
            regions.primary.0,
            u64::from(regions.bytes),
            TRANSFER_FLAGS_USE_CE,
        )]
    );
    assert_eq!(u32::from_le_bytes(desc[0x10..0x14].try_into().unwrap()), 1);

    // Error propagation from `_nv044027rm` / CE setup returns the exact status.
    io.ce_status = Some(NvStatus(0x56));
    let st_err = gather(&mut io, &regions, props, &mut desc, &mut shadow_buf).unwrap();
    assert_eq!(st_err, NvStatus(0x56));
}
