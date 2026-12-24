extern crate std;
use super::*;
use crate::gpu::{
    acr_load::tests::{firmware, model, numbers, status_of, Model, CUT},
    vbios_devinit,
    wpr_blob::tests::sha256,
};
use std::cell::Cell;
use std::{boxed::Box, format, string::String, string::ToString, vec, vec::Vec};

impl Services for Model {
    fn power_slot_160(&mut self) -> Result<NvStatus, NvStatus> {
        let status = self.n("pg");
        self.trace.push(format!("pg:{status:x}"));
        Ok(NvStatus(status))
    }
    fn interrupt_service(&mut self) -> Result<(), NvStatus> {
        self.trace.push("is:0".to_string());
        Ok(())
    }
    fn memory_slot_f10(&mut self) -> Result<(), NvStatus> {
        self.trace.push("mf".to_string());
        Ok(())
    }
    fn vbios_slot_1b8(&mut self) -> Result<(), NvStatus> {
        self.trace.push("vb".to_string());
        Ok(())
    }
}

fn inputs_of(model: &Model) -> Inputs {
    let flag = |key: &str| model.n(key) != 0;
    Inputs {
        acr: AcrBytes {
            byte_37b: flag("a37b"),
            byte_37f: flag("a37f"),
            byte_390: flag("a390"),
            byte_391: flag("a391"),
            ..AcrBytes::GV100
        },
        gpu: GpuFlags {
            byte_915: flag("g915"),
            byte_917: flag("g917"),
            byte_918: flag("g918"),
            byte_919: false,
            byte_926: flag("g926"),
        },
        gpu_91d: flag("g91d"),
        gpu_69e4: model.n("g69e4"),
        gpu_22c0_1eb: flag("o1eb"),
        gpu_914: flag("g914"),
        gpu_252c: model.n("g252c"),
        gpu_97c: flag("g97c"),
        gpu_4de4: flag("g4de4"),
        gpu_e00: model.n("ge00") as u16,
        gpu_997: false,
        mc_present: flag("mc"),
        pmu_9a2: flag("p9a2"),
        pmu_state: model.n("ps"),
        gpu_1e70_108: flag("k108"),
        lpwr_234: flag("lp234"),
        memory_8ccf: flag("m8ccf"),
        vbios_2d8: flag("v2d8"),
        // The harness has a GPU+22c8 object without the +11d8 child.
        clock: clock_gating::Inputs {
            gpu_22c8: Some(clock_gating::Object22c8 {
                ptr_11c0: false,
                byte_269: false,
                byte_280: false,
                child_11d8: None,
            }),
            gpu_6d41: false,
        },
        // What the emulated stack held in the three reserved words and in
        // the two argument words of the boot descriptor.
        stale: [0, 0, 0x800, 0, 0],
        max_imem_words: 0x1_0000,
    }
}

/// The gate on the readings of transcript lines 37715 to 37722 (OBJACR
/// PreInitLocked reaches it at first open) and on those the traced Load left.
#[test]
fn gate_reads_region_1_as_the_transcript_shows() {
    let mut empty = model("g6=0 fail=", "100cd4=fffe02,3,8000000,8000001", "", &[]);
    assert!(!region_set(&mut empty, AcrBytes::GV100).unwrap());
    assert_eq!(
        empty.trace.join(" "),
        "g6:0 w:100cd4:2 r:100cd4:fffe02 w:100cd4:3 r:100cd4:3 w:100cd4:0 r:100cd4:8000000 \
         w:100cd4:1 r:100cd4:8000001"
    );
    let mut set = model(
        "g6=0 fail=",
        "100cd4=7fde802,7fdf403,80000c0,80000c1",
        "",
        &[],
    );
    assert!(region_set(&mut set, AcrBytes::GV100).unwrap());
    // OBJACR+37b set: no register access.
    let mut disabled = model("g6=0 fail=", "", "", &[]);
    let acr = AcrBytes {
        byte_37b: true,
        ..AcrBytes::GV100
    };
    assert!(!region_set(&mut disabled, acr).unwrap());
    assert!(disabled.trace.is_empty());
    assert_eq!(pmu().base, 0x10_a000);
    assert_eq!(DMA_WORDS + DMA_INDEX * 4, 0x10_ae10);
}

#[test]
#[ignore = "requires the original-instruction oracle and the GV100 firmware container"]
fn compare_original_acr_unload() {
    let oracle = std::fs::read_to_string(
        std::env::var_os("NV_RS_ACR_UNLOAD_ORACLE").expect("run the oracle harness first"),
    )
    .unwrap();
    let expected_image =
        std::fs::read(std::env::var_os("NV_RS_ACR_UNLOAD_IMAGE").expect("run the harness"))
            .unwrap();
    let firmware = firmware();
    let pack = Pack::parse(&firmware.bytes).unwrap();
    assert!(records_present(&pack));
    let mut workspace = Box::new(Workspace::new());
    let mut scratch = vec![0u8; scratch_bytes(&pack).unwrap()];
    let (mut rows, mut images) = (0, 0);
    for (number, line) in oracle.lines().enumerate() {
        let fields: Vec<&str> = line.split('|').collect();
        let context = format!("row {} {}", number + 1, fields[1]);
        assert_eq!(fields[0], "U", "{context}");
        // The constructor's read of the fuse word is not part of the row.
        let dma = numbers(
            fields[1]
                .split_whitespace()
                .find_map(|item| item.strip_prefix("dma="))
                .unwrap(),
            ',',
        );
        let mut model = model(fields[1], fields[2], fields[3], &dma);
        let fuse = model.n("fuse");
        model.reads.entry(0x10_ac08).or_insert_with(|| vec![fuse]);
        let inputs = inputs_of(&model);
        let (mut image, rest) = prepare(&mut model, &pack, &mut workspace, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(model.trace, [format!("r:10ac08:{fuse:x}")], "{context}");
        model.trace.clear();
        assert_eq!(image.upload_bytes(), 0x1800);
        let mut falcon = PmuFalcon {
            byte_3a7: model.n("f3a7") != 0,
            // What the PMU configuration leaves in the harness state.
            byte_3aa: true,
            byte_3af: model.n("f3af") != 0,
            byte_3bb: model.n("f3bb") != 0,
            ..PmuFalcon::default()
        };
        let mut pmu_state = PmuState::default();
        let mut acr_37d = false;
        let result = unload(
            &mut model,
            &pack,
            &mut workspace,
            &mut image,
            rest,
            &mut falcon,
            &mut pmu_state,
            &mut acr_37d,
            &inputs,
        );
        assert_eq!(model.trace.join(" "), fields[7], "{context}");
        assert_eq!(status_of(result), fields[4], "{context}");
        let uploaded = model
            .allocations
            .iter()
            .find(|allocation| allocation.address.is_some());
        let state: String = format!(
            "a37d={:x} a37f={:x} pf60={:x} p42f={:x} pf34={:x} pf38={:x} pf40=0 f3a7={:x} \
             f3aa={:x} f28c4=0 img={}",
            u8::from(acr_37d),
            u8::from(inputs.acr.byte_37f),
            pmu_state.word_f60,
            u8::from(pmu_state.byte_42f),
            u8::from(pmu_state.saved_mailbox.is_some()),
            pmu_state.saved_mailbox.unwrap_or(0),
            u8::from(falcon.byte_3a7),
            u8::from(falcon.byte_3aa),
            uploaded.map_or("-".to_string(), |allocation| sha256(&allocation.data))
        );
        assert_eq!(state, fields[5], "{context}");
        if let Some(allocation) = uploaded {
            if fuse == 0 && model.trace.iter().any(|token| token.starts_with("s:")) {
                assert_eq!(allocation.data, expected_image, "{context}");
                images += 1;
            }
        }
        rows += 1;
    }
    assert!(rows >= 171 && images >= 100, "{rows} rows, {images} images");
}

fn gp104_cold_pmu() -> Model {
    // Cold P4 inputs. The reset readbacks and the final halt are emulated.
    model(
        "fail= a37b=0 a37f=1 a390=0 a391=0 g252c=0 g4de4=0 g69e4=0 g914=0 g915=1 \
         g917=0 g918=0 g91d=0 g926=0 g97c=0 ge00=0 k108=0 lp234=1 m8ccf=0 mc=1 \
         o1eb=0 p9a2=0 pg=0 ps=0 v2d8=0",
        "10a040=300 80=8f 20c=206cd0cc 10a3c0=0,1,1,1,1,1,1,1,1,1,1,1,0 \
         1221fc=0 10a3c4=77 10a10c=80 10a04c=0 0=134000a1 10ae24=110 10a268=100 \
         2240c=0 10a108=400e0100 10a100=20,32",
        "",
        &[],
    )
}

fn firmware_pack(records: &[(u32, &[u8])]) -> Vec<u8> {
    let mut firmware = vec![0; 48 + 64 * records.len()];
    firmware[..8].copy_from_slice(&crate::gpu::firmware_pack::MAGIC);
    firmware[8..12].copy_from_slice(&1u32.to_le_bytes());
    firmware[12..16].copy_from_slice(&(records.len() as u32).to_le_bytes());
    for (index, (descriptor, payload)) in records.iter().enumerate() {
        let (bytes, offset) = (payload.len() as u32, firmware.len() as u32);
        for (at, word) in [(0, *descriptor), (12, bytes), (16, bytes), (24, offset)] {
            let at = 48 + 64 * index + at;
            firmware[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        firmware.extend_from_slice(payload);
    }
    firmware
}

fn empty_firmware_pack() -> Vec<u8> {
    firmware_pack(&[(1, &[])])
}

fn gv100_preos_model() -> Model {
    let mut io = gp104_cold_pmu();
    io.inputs.insert("vreal".into(), "1".into());
    io.reads.insert(0x1728, vec![0]);
    io.reads.insert(0x1724, vec![1 << 30]);
    io
}

#[test]
fn gv100_devinit_launch_status_uses_post_and_keeps_timeout() {
    let firmware = empty_firmware_pack();
    let pack = Pack::parse(&firmware).unwrap();

    for (launch_status, posted, expected) in [
        (NvStatus::OK, 0, acr_load::GENERIC),
        (flcn::TIMEOUT, 2, flcn::TIMEOUT),
    ] {
        let mut io = gv100_preos_model();
        io.reads.insert(0x1728, vec![1]);
        io.reads.insert(0x2240c, vec![posted]);
        let inputs = inputs_of(&io);
        let mut workspace = Box::new(Workspace::new());
        let mut scratch = [];
        let mut state = PmuFalcon::default();
        let mut pmu = PmuState::default();
        let image_type = Cell::new(0);
        let status = devinit_on_pmu(
            &mut io,
            &pack,
            &mut workspace,
            &mut scratch,
            &mut state,
            &mut pmu,
            &inputs,
            &[0; 0x54],
            vbios_devinit::gv100_preos,
            |_, _, _, _, _, pmu, _, _, image, wait_for_halt| {
                assert!(wait_for_halt);
                image_type.set(image);
                pmu.word_f60 = image;
                Ok(launch_status)
            },
        );

        assert_eq!(status, Ok(expected));
        assert_eq!(image_type.get(), vbios_devinit::PMU_IMAGE_TYPE_DEVINIT);
        assert_eq!(image_type.get(), 0xb);
        assert_eq!(pmu.word_f60, NO_IMAGE);
        assert_eq!(io.trace.last(), Some(&format!("r:2240c:{posted:x}")));
    }
}

#[test]
fn gv100_preos_image_starts_like_devinit_but_is_left_running() {
    // The loader's header record: entry, two unused words, 0x100 bytes of code.
    let header = [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0];
    let firmware = firmware_pack(&[(LOADER_HEADER, &header), (LOADER_CODE, &[0x5a; 0x100])]);
    let pack = Pack::parse(&firmware).unwrap();
    let mut workspace = Box::new(Workspace::new());
    let mut scratch = vec![0; loader_scratch_bytes(&pack).unwrap()];
    let mut run = |io: &mut Model, pmu: &mut PmuState, preos: bool| {
        let (w, s, inputs, desc) = (&mut workspace, &mut scratch, inputs_of(io), [0x11; 0x54]);
        let mut falcon = PmuFalcon {
            byte_3a7: true,
            byte_3aa: !preos,
            byte_3b6: true,
            ..PmuFalcon::default()
        };
        let before = falcon;
        let status = if preos {
            gv100_start_preos(io, &pack, w, s, &mut falcon, pmu, &inputs, &desc)
        } else {
            launch(io, &pack, w, s, &mut falcon, pmu, &inputs, &desc, 0xb, true).map(Some)
        };
        assert_eq!(falcon, before);
        status
    };
    let mut io = gp104_cold_pmu();
    io.reads.insert(0x13_7650, vec![0x8000_0001]);
    let mut pmu = PmuState {
        saved_mailbox: Some(0x55),
        stop_confirmed: true,
        ..PmuState::default()
    };
    assert_eq!(run(&mut io, &mut pmu, true), Ok(Some(NvStatus::OK)));
    assert_eq!(
        io.trace[..5].join(" "),
        "r:10a040:300 w:10a040:0 r:137650:80000001 w:137650:81000001 t:a"
    );
    // The CPU start is the last access: no halt wait and no IRQSCLR write.
    assert_eq!(io.trace.last().unwrap(), "w:10a100:22");
    assert_eq!((pmu.saved_mailbox, pmu.word_f60), (Some(0x300), 0xc));
    assert!(pmu.byte_42f && pmu.dma_addresses_published && !pmu.stop_confirmed);
    // A waiting launch does the same up to the start, then waits and clears.
    let mut waiting = gp104_cold_pmu();
    run(&mut waiting, &mut PmuState::default(), false).unwrap();
    let (start, end) = waiting.trace.split_at(io.trace.len() - 5);
    assert_eq!(start, &io.trace[5..]);
    assert_eq!(end.join(" "), "ts:0:0 r:10a100:32 w:10a004:10");
    for (key, value) in [("g69e4", "1"), ("g4de4", "1"), ("g915", "0"), ("g918", "1")] {
        let mut io = gp104_cold_pmu();
        io.inputs.insert(key.into(), value.into());
        assert_eq!(run(&mut io, &mut PmuState::default(), true), Ok(None));
        assert!(io.trace.is_empty(), "{key}: {:?}", io.trace);
    }
    // Whatever call fails, `run` finds the caller's flags unchanged and the launch ends there. Only the
    // section of the halt request is still closed; the one of the scrub wait (it reads 0x10a040 first) is not.
    let slow = |cut_at| {
        let mut io = gp104_cold_pmu();
        io.reads.insert(0x80, vec![0x70]);
        io.reads.insert(0x10a100, vec![0x20, 0, 0x32]);
        io.cut_at = cut_at;
        io
    };
    let mut whole = slow(None);
    run(&mut whole, &mut PmuState::default(), false).unwrap();
    // The reset is asserted although the caller's flag says light-secure.
    assert!(whole.trace.contains(&"w:10a3c0:1".to_string()));
    let (mut kinds, mut closed) = (std::collections::BTreeSet::new(), 0);
    for (at, entry) in whole.trace.iter().enumerate() {
        kinds.insert(entry.split(':').next().unwrap());
        let mut io = slow(Some(at));
        let failed = run(&mut io, &mut PmuState::default(), false);
        assert_eq!(failed, Err(Error::Provider(CUT)), "{at} {entry}");
        let mut want = whole.trace[..at].to_vec();
        let section = want.iter().rposition(|done| done.starts_with("gs:"));
        let halt = |begin: usize| {
            want[begin] == "gs:1" && !whole.trace[begin + 1].starts_with("r:10a040:")
        };
        if section.is_some_and(halt) && entry != "gs:0" {
            closed += 1;
            want.push("gs:0".to_string());
        }
        assert_eq!(io.trace, want, "{at} {entry}");
    }
    assert_ne!(closed, 0);
    assert_eq!(
        Vec::from_iter(kinds),
        ["fs", "gs", "r", "rf", "t", "tc", "ts", "w"]
    );
}

#[test]
fn gv100_preos_timeout_and_state_branches_match_the_callback() {
    let mut s5_timeout = gv100_preos_model();
    s5_timeout.reads.insert(0x1594, vec![0]);
    s5_timeout.checks.push(0x65);
    assert_eq!(
        vbios_devinit::gv100_preos(&mut s5_timeout),
        Ok(NvStatus(0x65))
    );

    let mut s6_zero = gv100_preos_model();
    s6_zero.reads.insert(0x1594, vec![5 << 12]);
    s6_zero.reads.insert(0x1598, vec![0]);
    s6_zero.checks.push(0x65);
    assert_eq!(vbios_devinit::gv100_preos(&mut s6_zero), Ok(NvStatus(0x65)));

    let mut s6_two = gv100_preos_model();
    s6_two.reads.insert(0x1594, vec![5 << 12]);
    s6_two.reads.insert(0x1598, vec![2 << 12]);
    assert_eq!(vbios_devinit::gv100_preos(&mut s6_two), Ok(NvStatus::OK));

    let mut halted = gv100_preos_model();
    halted.reads.insert(0x1594, vec![5 << 12]);
    halted.reads.insert(0x1598, vec![1 << 12]);
    halted.reads.insert(0x1584, vec![0x123]);
    halted.reads.insert(0x10_a100, vec![0x10]);
    assert_eq!(vbios_devinit::gv100_preos(&mut halted), Ok(NvStatus::OK));
    assert!(halted.trace.contains(&"w:1584:323".to_string()));
    assert!(!halted.trace.iter().any(|entry| entry.starts_with("tc:")));
}

#[test]
fn gv100_devinit_discards_preos_provider_errors_before_launch() {
    let firmware = empty_firmware_pack();
    let pack = Pack::parse(&firmware).unwrap();
    for (failed, reads) in [
        (0x1594, vec![]),
        (0x1598, vec![(0x1594, vec![5 << 12])]),
        (
            0x1584,
            vec![(0x1594, vec![5 << 12]), (0x1598, vec![1 << 12])],
        ),
        (
            0x10_a100,
            vec![
                (0x1594, vec![5 << 12]),
                (0x1598, vec![1 << 12]),
                (0x1584, vec![0x123]),
            ],
        ),
    ] {
        let mut io = gv100_preos_model();
        for (offset, words) in reads {
            io.reads.insert(offset, words);
        }
        io.read_errors.insert(failed, NvStatus(0xffff));
        let inputs = inputs_of(&io);
        let mut workspace = Box::new(Workspace::new());
        let mut state = PmuFalcon::default();
        let mut pmu = PmuState::default();
        assert_eq!(
            gv100_devinit_on_pmu(
                &mut io,
                &pack,
                &mut workspace,
                &mut [],
                &mut state,
                &mut pmu,
                &inputs,
                &[0; 0x54],
            ),
            Err(Error::Layout),
            "failed read at {failed:x}"
        );
        assert!(
            io.trace.contains(&"r:10a040:300".to_string()),
            "failed read at {failed:x}"
        );
    }
}

#[test]
fn gv100_devinit_preos_timeout_sets_request_then_attempts_launch() {
    let firmware = empty_firmware_pack();
    let pack = Pack::parse(&firmware).unwrap();

    let mut io = gp104_cold_pmu();
    io.inputs.insert("vreal".into(), "1".into());
    io.reads.insert(0x1728, vec![0]);
    io.reads.insert(0x1724, vec![1 << 30]);
    io.reads.insert(0x1594, vec![5 << 12]);
    io.reads.insert(0x1598, vec![1 << 12]);
    io.reads.insert(0x1584, vec![0x123]);
    io.reads.insert(0x10_a100, vec![0]);
    io.checks.extend([0x65, 0x65]);
    let inputs = inputs_of(&io);
    let mut workspace = Box::new(Workspace::new());
    let mut state = PmuFalcon::default();
    let mut pmu = PmuState::default();
    assert_eq!(
        gv100_devinit_on_pmu(
            &mut io,
            &pack,
            &mut workspace,
            &mut [],
            &mut state,
            &mut pmu,
            &inputs,
            &[0; 0x54],
        ),
        Err(Error::Layout)
    );
    assert_eq!(pmu.word_f60, 0);
    assert!(!pmu.dma_addresses_published);
    assert!(io.trace.contains(&"w:1584:323".to_string()));
    assert!(io.trace.contains(&"r:10a040:300".to_string()));
}

#[test]
fn gp104_devinit_preos_timeout_still_enters_the_launcher() {
    let firmware = empty_firmware_pack();
    let pack = Pack::parse(&firmware).unwrap();

    let mut io = gp104_cold_pmu();
    io.reads.insert(0x1728, vec![0]);
    io.reads.insert(0x1724, vec![1 << 30]);
    io.reads.insert(0x1594, vec![0]);
    io.checks.push(0x65);
    let inputs = inputs_of(&io);
    let mut workspace = Box::new(Workspace::new());
    let mut state = PmuFalcon::default();
    let mut pmu = PmuState::default();
    assert_eq!(
        gp104_devinit_on_pmu(
            &mut io,
            &pack,
            &mut workspace,
            &mut [],
            &mut state,
            &mut pmu,
            &inputs,
            &[0; 0x54],
        ),
        Err(Error::Layout)
    );
    assert!(io.trace.contains(&"r:10a040:300".to_string()));
}

#[test]
fn gp104_halt_checks_post_before_requesting_a_stop() {
    let mut io = gp104_cold_pmu();
    let inputs = inputs_of(&io);
    let state = PmuFalcon {
        byte_3b6: true,
        byte_3bb: true,
        ..PmuFalcon::default()
    };
    assert_eq!(
        halt(&mut io, &pmu(), &state, &inputs),
        Ok(ResetStep::Unconfirmed)
    );
    assert_eq!(io.trace, ["gs:1", "r:2240c:0", "gs:0"]);

    io.trace.clear();
    io.reads.insert(0x2240c, vec![2]);
    io.reads.insert(0x10a048, vec![0]);
    io.reads.insert(0x10a0a4, vec![0x200]);
    assert_eq!(
        halt(&mut io, &pmu(), &state, &inputs),
        Ok(ResetStep::Confirmed)
    );
    assert_eq!(
        io.trace,
        [
            "gs:1",
            "r:2240c:2",
            "pg:0",
            "ts:0:0",
            "r:10a048:0",
            "w:10a048:100",
            "w:10a0a4:2",
            "r:10a0a4:200",
            "gs:0"
        ]
    );
}

#[test]
fn acr_stop_requires_usable_halt_after_confirmed_reset() {
    use ResetStep::{Confirmed, Unconfirmed};
    for (hold, release, word, expected) in [
        (Confirmed, Confirmed, 0x10, true),
        (Unconfirmed, Confirmed, 0x10, false),
        (Confirmed, Unconfirmed, 0x10, false),
        (Confirmed, Confirmed, 0xbad0_0010, false),
        (Confirmed, Confirmed, u32::MAX, false),
    ] {
        let mut io = gp104_cold_pmu();
        io.reads.insert(0x10a100, vec![word]);
        assert_eq!(
            wait_acr_stop(&mut io, &pmu(), hold, release),
            Ok((NvStatus::OK, expected))
        );
    }
    let mut io = gp104_cold_pmu();
    io.reads.insert(0x10a100, vec![0]);
    io.checks.push(flcn::TIMEOUT.0);
    assert_eq!(
        wait_acr_stop(&mut io, &pmu(), Confirmed, Confirmed),
        Ok((flcn::TIMEOUT, false))
    );
}

#[test]
fn gv100_reset_fallback_requires_hardware_evidence_to_release_dma() {
    use crate::gpu::level_guard::{dma_release, Reach, Release};

    for (case, status, confirmed) in [
        ("complete", NvStatus::OK, true),
        ("already held", NvStatus::OK, true),
        ("gpu reset skipped", NvStatus::OK, false),
        ("light secure", NvStatus::OK, false),
        ("stall skipped", NvStatus::OK, false),
        ("hold poll skipped", SCRUB_SKIPPED, false),
        ("idle skipped", NvStatus::OK, false),
        ("false stall ack", NvStatus::OK, false),
        ("false already held", NvStatus::OK, false),
        ("false scrub done", NvStatus::OK, false),
        ("scrub done at timeout", NvStatus::OK, true),
        ("scrub timeout", flcn::TIMEOUT, false),
        ("false idle", NvStatus::OK, false),
        ("reset locked", RESET_NOT_ALLOWED, false),
        ("stall timeout", flcn::TIMEOUT, false),
    ] {
        let mut io = gp104_cold_pmu();
        io.reads.insert(0x10a0a4, vec![0x200]);
        let mut inputs = inputs_of(&io);
        let mut state = PmuFalcon::default();
        match case {
            "already held" => {
                io.reads.insert(0x10a3c0, vec![1, 0]);
                io.reads.remove(&0x10a0a4);
            }
            "gpu reset skipped" => inputs.gpu.byte_915 = false,
            "light secure" => state.byte_3a7 = true,
            "stall skipped" => inputs.gpu_97c = true,
            "hold poll skipped" => {
                inputs.gpu.byte_917 = true;
                io.reads.insert(0x10a3c0, vec![0]);
            }
            "idle skipped" => state.byte_3af = true,
            "false stall ack" => {
                io.reads.insert(0x10a0a4, vec![u32::MAX]);
            }
            "false already held" => {
                io.reads.insert(0x10a3c0, vec![0xbad0_0001, 0]);
            }
            "false scrub done" => {
                io.reads.insert(0x10a10c, vec![0xbad0_0000]);
            }
            "scrub done at timeout" | "scrub timeout" => {
                let final_word = if case == "scrub timeout" { 6 } else { 0 };
                io.reads.insert(0x10a10c, vec![6, final_word]);
                io.checks.push(flcn::TIMEOUT.0);
            }
            "false idle" => {
                io.reads.insert(0x10a04c, vec![0xbad0_0000]);
            }
            "reset locked" => {
                io.reads.insert(0x10a3c4, vec![0]);
            }
            "stall timeout" => {
                io.reads.insert(0x10a0a4, vec![0]);
                io.checks.push(flcn::TIMEOUT.0);
            }
            "complete" => {}
            _ => unreachable!(),
        }
        let result = pmu_reset_sequence(&mut io, &state, &inputs);
        assert_eq!(
            result,
            Ok(PmuResetOutcome {
                status,
                reset_confirmed: confirmed,
            }),
            "{case}"
        );
        let reach = Reach {
            mastering_off: false,
            falcons_stopped: result.is_ok_and(|reset| reset.reset_confirmed),
            unmapped: true,
        };
        let expected = if confirmed {
            Release::Free
        } else {
            Release::Leak
        };
        assert_eq!(dma_release(reach), expected, "{case}");
    }
}

#[test]
#[ignore = "requires the stock 580.178.04 PMU loader and the captured P4 board PROM"]
fn gp104_devinit_launch_matches_original() {
    use crate::gpu::vbios_devinit;

    let board = std::fs::read(std::env::var_os("NV_RS_P4_PROM").unwrap()).unwrap();
    let image = vbios_devinit::parse_devinit_from_rom(&board).unwrap();
    let mut code = vec![0; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
    let mut data = vec![0; vbios_devinit::MAX_DEVINIT_DMA_BYTES];
    let packed = vbios_devinit::pack_devinit_buffers(&board, &image, &mut code, &mut data).unwrap();
    let descriptor = vbios_devinit::build_pmu_bl_desc(&packed, 0x1_2345_6000, 0x2_3456_7000);
    let mut io = gp104_cold_pmu();
    let inputs = inputs_of(&io);
    let fw = std::fs::read(std::env::var_os("NV_RS_GP104_DEVINIT_FIRMWARE").unwrap()).unwrap();
    let pack = Pack::parse(&fw).unwrap();
    let mut workspace = Box::new(Workspace::new());
    let mut scratch = vec![0; loader_scratch_bytes(&pack).unwrap()];
    let mut falcon = PmuFalcon {
        byte_3b6: true,
        byte_3bb: true,
        ..PmuFalcon::default()
    };
    let mut pmu = PmuState::default();
    let status = launch(
        &mut io,
        &pack,
        &mut workspace,
        &mut scratch,
        &mut falcon,
        &mut pmu,
        &inputs,
        &descriptor,
        vbios_devinit::PMU_IMAGE_TYPE_DEVINIT,
        true,
    );
    assert_eq!(status, Ok(NvStatus::OK));
    assert_eq!(pmu.word_f60, 0xb);
    let registers: Vec<_> = io
        .trace
        .iter()
        .map(String::as_str)
        .filter(|entry| entry.starts_with("r:") || entry.starts_with("w:"))
        .collect();
    assert_eq!(registers.len(), 215);
    assert_eq!(
        sha256(registers.join(" ").as_bytes()),
        "ae77c6d78a06dbd57a6287a4475a6611499d28406a26ebae11ac96f2cbbcbb00"
    );
    for (mc_present, post, expected) in [
        (true, 2, NvStatus::OK),
        (true, 0, acr_load::GENERIC),
        (false, 2, NvStatus::NOT_SUPPORTED),
        (false, 0, acr_load::GENERIC),
    ] {
        let mut io = gp104_cold_pmu();
        io.reads.insert(0x1728, vec![0]);
        io.reads.insert(0x1724, vec![0x6800_e208]);
        io.reads.insert(0x1594, vec![0x7000_501b]);
        io.reads.insert(0x1598, vec![0x2208_1000]);
        io.reads.insert(0x10_a100, vec![0x20, 0x20, 0x32]);
        let post_reads = if mc_present {
            vec![0, post]
        } else {
            vec![post]
        };
        io.reads.insert(0x2_240c, post_reads);
        let inputs = Inputs {
            mc_present,
            ..inputs
        };
        let mut pmu = PmuState::default();
        let status = gp104_devinit_on_pmu(
            &mut io,
            &pack,
            &mut workspace,
            &mut scratch,
            &mut falcon,
            &mut pmu,
            &inputs,
            &descriptor,
        );
        assert_eq!(status, Ok(expected));
        assert_eq!(pmu.word_f60, NO_IMAGE);
        assert_eq!(io.trace.last(), Some(&format!("r:2240c:{post:x}")));
    }
}
