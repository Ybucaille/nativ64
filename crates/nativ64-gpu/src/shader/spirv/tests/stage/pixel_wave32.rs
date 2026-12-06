//! A wave32 pixel program whose branch enters a region when any lane of its wave does,
//! on host subgroups that are whole multiples of the wave.
use super::*;

/// A scalar the region changes for the lanes that enter it: the branch is a wave-wide vote.
const VOTED: [&str; 7] = [
    "s_mov_b32 s4, 10",
    "v_cmp_lt_u32 vcc_lo, 3, v0",
    "s_and_saveexec_b32 s2, vcc_lo",
    "s_cbranch_execz 1",
    "s_add_u32 s4, s4, 1",
    "s_mov_b32 exec_lo, s2",
    "v_mov_b32_e32 v1, s4",
];

fn pixel(body: &[&str]) -> ParsedShader {
    let mut p = ps_blob(0x100, body);
    p.native.ps.as_mut().unwrap().flags = 0x20;
    p
}

#[test]
fn a_wave32_pixel_vote_runs_on_subgroups_of_two_console_waves() {
    let p = pixel(&VOTED);
    assert!(io::host_composes_waves(p.record().unwrap()));
    let on32 = io::translate_stage(&p, &[], None, 32).unwrap().words;
    validate(&on32);
    // one subgroup is one console wave: the vote is the subgroup's
    assert!(count_op(&on32, 335) >= 1, "Any");
    for host in [64, 128] {
        let w = io::translate_stage(&p, &[], None, host)
            .unwrap_or_else(|e| panic!("{host}: {e}"))
            .words;
        validate(&w);
        // the vote is each 32-lane half's own: its ballot word, picked by the host lane
        assert!(count_op(&w, 339) >= 1, "Ballot");
        assert!(count_op(&w, 77) >= 1, "VectorExtractDynamic");
        assert_eq!(count(&w, BUILT_IN, &[41]), 1, "SubgroupLocalInvocationId");
        assert_eq!(count_op(&w, 335), 0, "no subgroup-wide Any");
    }
}

#[test]
fn a_wave32_pixel_vote_stays_refused_where_a_wave_spans_subgroups() {
    let p = pixel(&VOTED);
    for host in [16, 48] {
        let e = io::translate_stage(&p, &[], None, host)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("a wave32 program with a wave-wide branch"),
            "{host}: {e}"
        );
    }
}

#[test]
fn a_wave32_pixel_first_lane_read_uses_its_own_half() {
    let mut body = VOTED.to_vec();
    body.push("v_readfirstlane_b32 s5, v0");
    let p = pixel(&body);
    for host in [32, 64, 128] {
        let w = io::translate_stage(&p, &[], None, host).unwrap().words;
        validate(&w);
        if host > 32 {
            assert!(count_op(&w, 345) > 0, "Shuffle");
            assert_eq!(count_op(&w, 338), 0, "BroadcastFirst");
            assert_eq!(count_op(&w, 335), 0, "Any");
        }
    }
}

#[test]
fn a_wave32_pixel_reduction_runs_on_its_own_half_of_a_wider_subgroup() {
    // a wave-wide branch plus a whole-wave Or reduction of a per-lane value
    let mut body = VOTED.to_vec();
    body.extend([
        "s_or_saveexec_b32 s20, -1",
        "v_mov_b32 v7, 0x22",
        "v_or_b32_dpp v7, v7, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf fi:1",
        "v_or_b32_dpp v7, v7, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf fi:1",
        "v_or_b32_dpp v7, v7, v7 row_half_mirror row_mask:0xf bank_mask:0xf fi:1",
        "v_or_b32_dpp v7, v7, v7 row_mirror row_mask:0xf bank_mask:0xf fi:1",
        "v_permlanex16_b32 v8, v7, 0, 0",
        "v_or_b32_e32 v7, v8, v7",
        "v_readlane_b32 s21, v7, 0",
        "s_mov_b32 exec_lo, s20",
        "v_mov_b32_e32 v3, s21",
    ]);
    let p = pixel(&body);
    let on32 = io::translate_stage(&p, &[], None, 32).unwrap().words;
    validate(&on32);
    for host in [64u32, 128] {
        let w = io::translate_stage(&p, &[], None, host)
            .unwrap_or_else(|e| panic!("{host}: {e}"))
            .words;
        validate(&w);
        // the reduction is five shuffle steps inside the own 32-lane half
        assert!(count_op(&w, 345) >= 5, "Shuffle");
        assert_eq!(count_op(&w, 337), 0, "no subgroup-wide Or reduce");
    }
}
