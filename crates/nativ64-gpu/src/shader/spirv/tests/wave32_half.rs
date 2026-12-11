//! Two independent console waves inside a host subgroup. The input values make
//! accidental reads or votes from the other half observable.
use super::*;

const HALF_READS: &[&str] = &[
    "s_mov_b32 s4, 10",
    "s_mov_b32 s7, 0",
    "s_mov_b32 s8, 0",
    "v_cmp_lt_u32 vcc_lo, 3, v1",
    "s_ff1_i32_b32 s5, vcc_lo",
    "s_bcnt1_i32_b32 s6, vcc_lo",
    "s_and_saveexec_b32 s2, vcc_lo",
    "s_cbranch_execz 4",
    "v_readfirstlane_b32 s7, v0",
    "v_readlane_b32 s8, v0, s5",
    "s_add_u32 s4, s4, 1",
    "s_mov_b32 exec_lo, s2",
    "v_mov_b32 v2, s4",
];

const HALF_MASKS: &[&str] = &[
    "v_cmp_lt_u32 vcc_lo, 3, v1",
    "s_ff1_i32_b32 s5, vcc_lo",
    "s_bcnt1_i32_b32 s6, vcc_lo",
    "v_mov_b32 v2, vcc_lo",
    "v_mov_b32 v3, s5",
    "s_cmp_eq_u32 vcc_lo, 0",
    "s_cselect_b32 s7, 1, 0",
    "s_cmp_eq_u32 vcc_lo, exec_lo",
    "s_cselect_b32 s8, 1, 0",
];

const HALF_EMPTY_READ: &[&str] = &[
    "v_cmp_lt_u32 vcc_lo, 3, v1",
    "s_and_saveexec_b32 s2, vcc_lo",
    "v_readfirstlane_b32 s7, v0",
    "s_mov_b32 exec_lo, s2",
    "v_mov_b32 v2, s7",
];

// A lane index >= 32 in wave32: the console masks it with 31, so lane 40
// reads lane 8 of the own 32-lane wave.
const HALF_LANE40: &[&str] = &["v_readlane_b32 s8, v0, 40", "v_mov_b32 v2, s8"];

fn half_program(lines: &[&str], host: u32) -> (Func, Structured) {
    let (f, mut s) = wave_ok(lines);
    assert!(crate::shader::io::refuse_wave(&f, &s, host, true).is_ok());
    s.vote_width = if host > 32 { 32 } else { 0 };
    (f, s)
}

#[test]
fn wave32_half_reads_and_ballots_validate() {
    for host in [32, 64, 128] {
        let (f, s) = half_program(HALF_READS, host);
        assert!(s.masks.lanes.values().any(|u| *u == LaneUse::FirstLane));
        assert!(s.masks.lanes.values().any(|u| *u == LaneUse::FirstSet));
        assert!(s.masks.lanes.values().any(|u| *u == LaneUse::ReadHostLane));
        let p = translate_wave(&f, &s, 128).unwrap();
        validate(&p.words);
        if host > 32 {
            for op in [
                spirv::Op::GroupNonUniformBroadcastFirst,
                spirv::Op::GroupNonUniformAny,
                spirv::Op::GroupNonUniformBallotFindLSB,
                spirv::Op::GroupNonUniformBallotBitCount,
            ] {
                assert_eq!(stage::count_op(&p.words, op as u32), 0, "{op:?}");
            }
        }
    }
}

fn check_reads(got: &[u32], p: &Probe, masks: &[u32; 4]) {
    let stride = p.outputs.len();
    for lane in 0..128usize {
        let mask = masks[lane / 32];
        let first = if mask == 0 {
            u32::MAX
        } else {
            mask.trailing_zeros()
        };
        let value = if mask == 0 {
            0
        } else {
            1000 + lane as u32 / 32 * 32 + first
        };
        for (reg, want) in [
            (Reg::S(4), 10 + u32::from(mask != 0)),
            (Reg::V(2), 10 + u32::from(mask != 0)),
            (Reg::S(5), first),
            (Reg::S(6), mask.count_ones()),
            (Reg::S(7), value),
            (Reg::S(8), value),
        ] {
            let k = p.outputs.iter().position(|&(r, m)| r == reg && !m).unwrap();
            assert_eq!(
                got[lane * stride + k],
                want,
                "lane {lane}, {reg:?}, masks {masks:x?}"
            );
        }
    }
}

#[test]
fn wave32_half_mask_words_and_comparisons_validate() {
    for host in [32, 64, 128] {
        let (f, s) = half_program(HALF_MASKS, host);
        assert!(s
            .masks
            .lanes
            .values()
            .any(|u| matches!(u, LaneUse::MaskWord { half: 0 })));
        assert!(s.masks.lanes.values().any(|u| *u == LaneUse::MaskFirst));
        validate(&translate_wave(&f, &s, 128).unwrap().words);
    }
}

#[test]
fn wave32_half_reads_and_ballots_execute_on_a_device() {
    if !gpu::enabled() {
        return;
    }
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::new().unwrap();
    for host in [32, 64] {
        if host < g.subgroup_sizes.0 || host > g.subgroup_sizes.1 {
            eprintln!("wave32_half: subgroup{host} unavailable on this device");
            continue;
        }
        eprintln!("wave32_half: executing on required subgroup{host}");
        for lines in [HALF_READS, HALF_MASKS, HALF_EMPTY_READ] {
            let (f, s) = half_program(lines, host);
            let p = translate_wave(&f, &s, 128).unwrap();
            validate(&p.words);
            let run = if host == 64 {
                g.load_full_wave64(&p.words, p.inputs.len() * 128, p.outputs.len() * 128)
            } else {
                g.load_full_wave32(&p.words, p.inputs.len() * 128, p.outputs.len() * 128)
            }
            .unwrap();
            for masks in [
                [0, 0, 0, 0],
                [1, 0x8000_0000, 0, 0x8000_0010],
                [0, u32::MAX, u32::MAX, 0],
                [0xaaaa_aaaa, 0x5555_5555, 0x8000_0000, 1],
                [u32::MAX; 4],
                // first participating lane of a half is lane 5, not lane 0: the
                // empty-EXEC fallback of subgroup_first must not assume lane 0
                [0x20, 0x8000_0020, 0x20, 0],
                [0, 0x20, 0, 0x20],
            ] {
                let input: Vec<_> = (0..128)
                    .flat_map(|lane| {
                        p.inputs.iter().map(move |reg| match reg {
                            Reg::V(0) => 1000 + lane,
                            Reg::V(1) if masks[lane as usize / 32] & (1 << (lane % 32)) != 0 => 100,
                            _ => 0,
                        })
                    })
                    .collect();
                let got = run.go(&input).unwrap();
                if lines == HALF_READS {
                    check_reads(&got, &p, &masks);
                } else if lines == HALF_EMPTY_READ {
                    for lane in 0..128usize {
                        let mask = masks[lane / 32];
                        let first = if mask == 0 { 0 } else { mask.trailing_zeros() };
                        let want = 1000 + lane as u32 / 32 * 32 + first;
                        let k = p
                            .outputs
                            .iter()
                            .position(|&(r, m)| r == Reg::V(2) && !m)
                            .unwrap();
                        assert_eq!(
                            got[lane * p.outputs.len() + k],
                            want,
                            "empty EXEC fallback: lane {lane}, masks {masks:x?}"
                        );
                    }
                } else {
                    for lane in 0..128usize {
                        let mask = masks[lane / 32];
                        for (reg, want) in [
                            (Reg::V(2), mask),
                            (
                                Reg::S(5),
                                if mask == 0 {
                                    u32::MAX
                                } else {
                                    mask.trailing_zeros()
                                },
                            ),
                            (Reg::S(6), mask.count_ones()),
                            (Reg::S(7), u32::from(mask == 0)),
                            (Reg::S(8), u32::from(mask == u32::MAX)),
                        ] {
                            let k = p.outputs.iter().position(|&(r, m)| r == reg && !m).unwrap();
                            assert_eq!(
                                got[lane * p.outputs.len() + k],
                                want,
                                "lane {lane}, {reg:?}, masks {masks:x?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wave32_readlane_index_ge_32_reads_lane_40_mod_32() {
    let (f, mut s) = wave_ok(HALF_LANE40);
    // the constant lane 40 is masked with 31 for a wave32 program: lane 8
    assert!(s
        .masks
        .lanes
        .values()
        .any(|u| matches!(u, LaneUse::ReadLane { lane: 8 })));
    // on wider host subgroups a constant-lane read is not admitted (it lowers
    // as a whole-wave reduction, not within the own 32-lane half)
    for host in [64, 128] {
        assert!(crate::shader::io::refuse_wave(&f, &s, host, true).is_err());
    }
    s.vote_width = 0;
    let p = translate_wave(&f, &s, 128).unwrap();
    validate(&p.words);
    if !gpu::enabled() {
        return;
    }
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::new().unwrap();
    let host = 32;
    if host < g.subgroup_sizes.0 || host > g.subgroup_sizes.1 {
        eprintln!("wave32_half: subgroup{host} unavailable on this device");
        return;
    }
    let run = g
        .load_full_wave32(&p.words, p.inputs.len() * 128, p.outputs.len() * 128)
        .unwrap();
    let input: Vec<_> = (0..128)
        .flat_map(|lane| {
            p.inputs.iter().map(move |reg| match reg {
                Reg::V(0) => 1000 + lane,
                _ => 0,
            })
        })
        .collect();
    let got = run.go(&input).unwrap();
    for lane in 0..128usize {
        let want = 1000 + lane as u32 - lane as u32 % 32 + (40 & 31);
        let k = p
            .outputs
            .iter()
            .position(|&(r, m)| r == Reg::V(2) && !m)
            .unwrap();
        assert_eq!(got[lane * p.outputs.len() + k], want, "lane {lane}");
    }
}

/// A whole-wave And reduction of a per-lane nonzero value (v0), same section shape as the
/// pixel one in `stage::pixel_wave32`.
const HALF_AND: &[&str] = &[
    "s_or_saveexec_b32 s20, -1",
    "v_mov_b32_e32 v7, v0",
    "v_and_b32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
    "v_and_b32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
    "v_and_b32_dpp v7, v7, v7 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
    "v_and_b32_dpp v7, v7, v7 row_mirror row_mask:0xf bank_mask:0xf fi:1",
    "v_permlanex16_b32 v8, v7, 0, 0",
    "v_and_b32_e32 v7, v8, v7",
    "v_readlane_b32 s21, v7, 0",
    "s_mov_b32 exec_lo, s20",
    "v_mov_b32_e32 v2, s21",
];

/// A subgroup of 64 whose workgroup ends at lane 48: the half-reduction of the last half
/// must ignore the absent lanes 48..63, whose shuffled value is undefined.
#[test]
fn wave32_half_reduction_ignores_the_absent_lanes_of_a_partial_subgroup() {
    let (f, s) = half_program(HALF_AND, 64);
    assert!(s.vote_width == 32, "the half reduction is not selected");
    let p = translate_wave(&f, &s, 48).unwrap();
    validate(&p.words);
    assert!(stage::count_op(&p.words, spirv::Op::GroupNonUniformShuffle as u32) >= 5);
    if !gpu::enabled() {
        return;
    }
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::new().unwrap();
    if 64 < g.subgroup_sizes.0 || 64 > g.subgroup_sizes.1 {
        eprintln!("wave32_half: subgroup64 unavailable on this device");
        return;
    }
    let run = g
        .load_wave64_partial(&p.words, p.inputs.len() * 48, p.outputs.len() * 48)
        .unwrap();
    // every lane holds the same bits plus a lane bit of its own: the And is 0xff00
    let input: Vec<_> = (0..48u32)
        .flat_map(|lane| {
            p.inputs.iter().map(move |reg| match reg {
                Reg::V(0) => 0xff00 | 1 << (lane % 32),
                _ => 0,
            })
        })
        .collect();
    let got = run.go(&input).unwrap();
    let k = p
        .outputs
        .iter()
        .position(|&(r, m)| r == Reg::V(2) && !m)
        .unwrap();
    for lane in 0..48usize {
        assert_eq!(got[lane * p.outputs.len() + k], 0xff00, "lane {lane}");
    }
}
