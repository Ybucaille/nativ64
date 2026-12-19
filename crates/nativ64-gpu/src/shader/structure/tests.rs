use super::*;
use crate::shader::ir::{build, EntryRegs};

// Programs are assembled with `llvm-mc -mcpu=gfx1013 -mattr=+wavefrontsize64`; branch targets
// are labels in the source, shown here as comments.

fn func(words: &[u32]) -> Func {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let regs = EntryRegs::new().with_sgprs(8..12).with_vgprs(0..4);
    build(&code, 0, false, &regs).unwrap()
}

fn st(words: &[u32]) -> Result<Structured, StructError> {
    structure(&func(words))
}

/// The tree must hold every block once.
fn assert_each_block_once(f: &Func, tree: &[Node]) {
    fn walk(n: &[Node], seen: &mut Vec<BlockId>) {
        for x in n {
            match x {
                Node::Code(b) => seen.push(*b),
                Node::Block { body, .. } | Node::Loop { body, .. } => walk(body, seen),
                Node::If { taken, fall, .. } => {
                    walk(taken, seen);
                    walk(fall, seen);
                }
                _ => {}
            }
        }
    }
    let mut seen = Vec::new();
    walk(tree, &mut seen);
    seen.sort_unstable();
    assert_eq!(seen, (0..f.blocks.len()).collect::<Vec<_>>());
}

fn tree(words: &[u32]) -> String {
    let f = func(words);
    let s = structure(&f).unwrap();
    assert_each_block_once(&f, &s.tree);
    render(&s.tree)
}

const IF: [u32; 7] = [
    0x7c020300, // v_cmp_lt_f32 vcc, v0, v1
    0xbe82246a, // s_and_saveexec_b64 s[2:3], vcc
    0xbf880001, // s_cbranch_execz LJ
    0x7e0402f2, // v_mov_b32 v2, 1.0
    0xbefe0402, // LJ: s_mov_b64 exec, s[2:3]
    0x06060502, // v_add_f32 v3, v2, v2
    0xbf810000, // s_endpgm
];

const IF_ELSE: [u32; 11] = [
    0x7c020300, // v_cmp_lt_f32 vcc, v0, v1
    0xbe82246a, // s_and_saveexec_b64 s[2:3], vcc
    0x8982027e, // s_xor_b64 s[2:3], exec, s[2:3]
    0xbf880001, // s_cbranch_execz LE
    0x7e0402f2, // v_mov_b32 v2, 1.0
    0xbe822702, // LE: s_andn2_saveexec_b64 s[2:3], s[2:3]
    0xbf880001, // s_cbranch_execz LJ
    0x7e040280, // v_mov_b32 v2, 0
    0x88fe027e, // LJ: s_or_b64 exec, exec, s[2:3]
    0x06060502, // v_add_f32 v3, v2, v2
    0xbf810000, // s_endpgm
];

const NESTED: [u32; 13] = [
    0x7c020300, // v_cmp_lt_f32 vcc, v0, v1
    0xbe82246a, // s_and_saveexec_b64 s[2:3], vcc
    0xbf880007, // s_cbranch_execz LJ1
    0x7e0402f2, // v_mov_b32 v2, 1.0
    0x7c080302, // v_cmp_gt_f32 vcc, v2, v1
    0xbe84246a, // s_and_saveexec_b64 s[4:5], vcc
    0xbf880001, // s_cbranch_execz LJ2
    0x7e0602f4, // v_mov_b32 v3, 2.0
    0x88fe047e, // LJ2: s_or_b64 exec, exec, s[4:5]
    0x06040503, // v_add_f32 v2, v3, v2
    0x88fe027e, // LJ1: s_or_b64 exec, exec, s[2:3]
    0x06060502, // v_add_f32 v3, v2, v2
    0xbf810000, // s_endpgm
];

// s0 = 0 ; LH: s0 += 1 ; if s0 == s8 goto LCONT ; if s0 == s9 goto LEXIT ; v0 += v1 ;
// LCONT: if s0 < 8 goto LH ; LEXIT: v1 = v0 ; s_endpgm
const LOOP: [u32; 11] = [
    0xbe800380, 0x80008100, 0xbf060800, 0xbf850003, 0xbf060900, 0xbf850003, 0x06000300, 0xbf0a8800,
    0xbf85fff8, 0x7e020300, 0xbf810000,
];

// the same, with the code after both loops also reachable from before them: that merge
// is outside both loops, and the inner exit leaves two levels
const BREAK2: [u32; 16] = [
    0xbf068009, 0xbf85000c, 0xbe800380, 0x80008100, 0xbe810380, 0x80018101, 0xbf060801, 0xbf850006,
    0x06000300, 0xbf0a8401, 0xbf85fffa, 0x10020301, 0xbf0a8400, 0xbf85fff5, 0x7e040300, 0xbf810000,
];

// a loop entered at either of its two blocks
const IRREDUCIBLE: [u32; 10] = [
    0xbf068008, 0xbf850004, 0x80098109, 0xbf0a8509, 0xbf850001, 0xbf810000, 0x800a810a, 0xbf0a850a,
    0xbf85fff9, 0xbf810000,
];

#[test]
fn if_pattern_tree_and_lane_branch() {
    let f = func(&IF);
    let s = structure(&f).unwrap();
    assert_each_block_once(&f, &s.tree);
    assert_eq!(render(&s.tree), "block 2 {b0 if {br 2 | b1 br 2}} b2 ret");
    // execz tests the lane's own bit of the new EXEC, taken when it is clear
    let Some(BranchKind::Lane(t)) = &s.branches[0] else {
        panic!("{:?}", s.branches)
    };
    assert!(!t.taken_when_set);
    assert_eq!(t.vals.len(), 2);
}

#[test]
fn if_else_tree() {
    assert_eq!(
        tree(&IF_ELSE),
        "block 2 {b0 if {br 2 | b1 br 2}} block 4 {b2 if {br 4 | b3 br 4}} b4 ret"
    );
}

#[test]
fn nested_ifs_tree() {
    assert_eq!(
        tree(&NESTED),
        "block 4 {b0 if {br 4 | block 3 {b1 if {br 3 | b2 br 3}} b3 br 4}} b4 ret"
    );
}

#[test]
fn loop_with_break_and_continue() {
    let t = tree(&LOOP);
    assert!(t.contains("loop"), "{t}");
    // the `continue` of the first test and the back edge go to the loop; the second test breaks
    assert!(t.contains("continue 1"), "{t}");
    assert!(t.contains("br "), "{t}");
}

#[test]
fn two_level_break_is_data() {
    let f = func(&BREAK2);
    let s = structure(&f).unwrap();
    assert_each_block_once(&f, &s.tree);
    let mut deep = Vec::new();
    fn walk(n: &[Node], deep: &mut Vec<(Target, usize)>) {
        for x in n {
            match x {
                Node::Block { body, .. } | Node::Loop { body, .. } => walk(body, deep),
                Node::If { taken, fall, .. } => {
                    walk(taken, deep);
                    walk(fall, deep);
                }
                Node::Br { to, depth } if *depth > 0 => deep.push((*to, *depth)),
                _ => {}
            }
        }
    }
    walk(&s.tree, &mut deep);
    assert!(
        deep.iter().any(|(t, d)| t.kind == BrKind::Exit && *d >= 1),
        "{}",
        render(&s.tree)
    );
    // the construct a deep break leaves lists its target for the re-test after it
    fn forwards(n: &[Node], out: &mut Vec<Target>) {
        for x in n {
            match x {
                Node::Block {
                    body, forwards: f, ..
                }
                | Node::Loop {
                    body, forwards: f, ..
                } => {
                    out.extend(f);
                    forwards(body, out);
                }
                Node::If { taken, fall, .. } => {
                    forwards(taken, out);
                    forwards(fall, out);
                }
                _ => {}
            }
        }
    }
    let mut fw = Vec::new();
    forwards(&s.tree, &mut fw);
    assert!(!fw.is_empty(), "{}", render(&s.tree));
}

#[test]
fn a_loop_with_two_entries_gets_a_dispatch_header() {
    // the IR routes both entries through one dispatch block that heads the loop
    let f = func(&IRREDUCIBLE);
    let s = structure(&f).unwrap();
    assert_each_block_once(&f, &s.tree);
    let text = render(&s.tree);
    assert!(text.contains("loop "), "{text}");
}

#[test]
fn exec_write_nothing_reads_needs_no_mask_pair() {
    // v_cmp_lt_f32 vcc, v0, v1 ; s_mov_b32 s3, vcc_hi ; s_mov_b32 s2, s8 ;
    // s_mov_b64 s[4:5], exec ; s_mov_b64 exec, s[2:3] ; s_mov_b64 exec, s[4:5] ;
    // v_mov_b32 v0, 0 ; s_endpgm: s[2:3] pairs a mask word with a scalar, but the EXEC it
    // makes is replaced before any instruction reads it
    let head = [0x7c020300, 0xbe83036b, 0xbe820308, 0xbe84047e, 0xbefe0402];
    let tail = [0x7e000280, 0xbf810000];
    let f = func(&[&head[..], &[0xbefe0404], &tail].concat());
    let m = type_masks(&f);
    assert!(m.cross_lane.is_empty(), "{:?}", m.cross_lane);
    assert!(structure(&f).is_ok());
    // without the restore the vector move runs under that EXEC: still refused
    let f = func(&[&head[..], &tail].concat());
    let m = type_masks(&f);
    let named: Vec<_> = m
        .cross_lane
        .iter()
        .map(|c| (c.at, c.name.as_str()))
        .collect();
    assert_eq!(
        named,
        [
            (16, "s_mov_b64 (incoherent wave64 mask pair)"),
            (20, "v_mov_b32 (incoherent wave64 mask pair)")
        ]
    );
}

#[test]
fn cross_lane_use_names_the_instruction() {
    // v_cmp_lt_f32 vcc ; s_bcnt1_i32_b64 s0, vcc ; v_readlane_b32 s1, v0, s8 ; s_endpgm
    // (the count of a mask is a ballot and the readlane of a lane-wise value at a lane a
    // scalar names is a console-lane read: both structure)
    let words = [0x7c020300, 0xbe80106a, 0xd7600001, 0x00001100, 0xbf810000];
    let f = func(&words);
    let m = type_masks(&f);
    assert!(m.cross_lane.is_empty(), "{:?}", m.cross_lane);
    assert!(structure(&f).is_ok());
}

#[test]
fn mask_typing_follows_the_allowed_uses() {
    let words = [
        0x7c020300, // v_cmp_lt_f32 vcc, v0, v1
        0x87827e6a, // s_and_b64 s[2:3], vcc, exec
        0x88848002, // s_or_b64 s[4:5], s[2:3], 0
        0xbe860804, // s_not_b64 s[6:7], s[4:5]
        0xd5010002, 0x001a0300, // v_cndmask_b32 v2, v0, v1, s[6:7]
        0x50060300, // v_addc_co_u32 v3, vcc, v0, v1, vcc
        0x8780087e, // s_and_b64 s[0:1], exec, s[8:9]: a scalar beside a mask: its bit n for lane n
        0xbf810000, // s_endpgm
    ];
    let f = func(&words);
    let m = type_masks(&f);
    let named = |reg: Reg| {
        f.vals
            .iter()
            .enumerate()
            .filter(|(_, i)| i.reg == reg && matches!(i.def, ValDef::Inst { .. }))
            .map(|(k, _)| Val(k as u32))
            .collect::<Vec<_>>()
    };
    for r in [
        Reg::S(2),
        Reg::S(3),
        Reg::S(4),
        Reg::S(5),
        Reg::S(6),
        Reg::S(7),
    ] {
        assert!(
            named(r).iter().all(|v| m.is_mask(*v)),
            "{r} should be a mask"
        );
    }
    assert!(named(Reg::V(2)).iter().all(|v| !m.is_mask(*v)));
    // The selector and carry-in are coherent. The ordinary scalar pair has no
    // proof that its two words can share the emitter's single per-lane bit.
    assert_eq!(m.cross_lane.len(), 1);
    assert_eq!(m.cross_lane[0].at, 28);
    assert_eq!(
        m.cross_lane[0].name,
        "s_and_b64 (incoherent wave64 mask pair)"
    );
    for r in [Reg::S(0), Reg::S(1)] {
        assert!(
            named(r).iter().all(|v| m.is_mask(*v)),
            "{r} should be a mask"
        );
    }
}

#[test]
fn scalars_alone_do_not_make_a_mask() {
    // s_and_b64 s[0:1], s[8:9], s[10:11]: no mask input
    let f = func(&[0x8780_0a08, 0xbf810000]);
    let m = type_masks(&f);
    assert!(m.cross_lane.is_empty());
    for (k, i) in f.vals.iter().enumerate() {
        if matches!(i.def, ValDef::Inst { .. }) {
            assert!(!m.is_mask(Val(k as u32)), "{} should not be a mask", i.reg);
        }
    }
}

#[test]
fn wrexec_types_like_the_saveexec_family() {
    let words = [
        0x7c020300, // v_cmp_lt_f32 vcc, v0, v1
        0xbe823a6a, // s_andn2_wrexec_b64 s[2:3], vcc
        0xbe84396a, // s_andn1_wrexec_b64 s[4:5], vcc
        0xbf810000, // s_endpgm
    ];
    let f = func(&words);
    let m = type_masks(&f);
    assert!(m.cross_lane.is_empty(), "{:?}", m.cross_lane);
    for (k, i) in f.vals.iter().enumerate() {
        let sgpr = matches!(i.reg, Reg::S(2..=5) | Reg::ExecLo | Reg::ExecHi);
        if sgpr && matches!(i.def, ValDef::Inst { .. }) {
            assert!(m.is_mask(Val(k as u32)), "{} should be a mask", i.reg);
        }
    }
}

#[test]
fn loop_carried_masks_type_optimistically() {
    // s[2:3] = 0 ; L: v_cmp_lt_f32 vcc ; s_or_b64 s[2:3], s[2:3], vcc ; s_cbranch_vccnz L
    let words = [
        0xbe820480, // s_mov_b64 s[2:3], 0
        0x7c020300, // L: v_cmp_lt_f32 vcc, v0, v1
        0x8882026a, // s_or_b64 s[2:3], s[2:3], vcc
        0xbf87fffd, // s_cbranch_vccnz L
        0xbf810000,
    ];
    let m = type_masks(&func(&words));
    assert!(m.cross_lane.is_empty(), "{:?}", m.cross_lane);
}

#[test]
fn scalar_defined_in_a_lane_skipped_region_is_speculated() {
    // v_cmp ; s_and_saveexec ; s_cbranch_execz LJ ; s_add_u32 s9, s9, 1 ; LJ: ... s_add s10, s9, 1
    let words = [
        0x7c020300, 0xbe82246a, 0xbf880001, 0x80098109, 0x88fe027e, 0x800a8109, 0x7e04020a,
        0xbf810000,
    ];
    let s = st(&words).unwrap();
    assert!(matches!(s.branches[0], Some(BranchKind::Wave(_))));
}

#[test]
fn scalar_message_in_a_lane_skipped_region_is_an_error() {
    // the same with an s_sendmsg in the region
    let words = [
        0xbefc0380, 0x7c020300, 0xbe82246a, 0xbf880002, 0x80098109, 0xbf900001, 0x88fe027e,
        0x800a8109, 0x7e04020a, 0xbf810000,
    ];
    assert!(matches!(
        st(&words),
        Err(StructError::DivergentScalar { reg: Reg::S(9), .. })
    ));
}

#[test]
fn uniform_branch_over_the_same_scalar_is_fine() {
    // s_cmp_eq_u32 s8, 0 ; s_cbranch_scc1 LJ ; s_add_u32 s9, s9, 1 ; LJ: s_add s10, s9, 1
    let words = [
        0xbf068008, 0xbf850001, 0x80098109, 0x800a8109, 0x7e04020a, 0xbf810000,
    ];
    let s = st(&words).unwrap();
    assert_eq!(s.branches[0], Some(BranchKind::Uniform));
}

fn guards_of(s: &Structured) -> Vec<Guard> {
    s.guards
        .iter()
        .flatten()
        .copied()
        .filter(|g| *g != Guard::Scalar)
        .collect()
}

#[test]
fn guards_are_removed_on_the_if_pattern() {
    let s = st(&IF).unwrap();
    // v_cmp (entry EXEC), v_mov (after execz), v_add (EXEC restored from the saved copy)
    assert_eq!(guards_of(&s), vec![Guard::Proved; 3]);
}

#[test]
fn guards_are_removed_through_nesting() {
    let s = st(&NESTED).unwrap();
    assert_eq!(guards_of(&s), vec![Guard::Proved; 6]);
}

#[test]
fn guards_after_an_else_join_stay() {
    // The else region and its body are proved by the branches' bits, but the join's EXEC is
    // `exec | saved` where `saved` came out of an xor: that needs set reasoning on bits, not
    // facts about values, so the add after the join keeps its guard (always correct).
    let s = st(&IF_ELSE).unwrap();
    assert_eq!(
        guards_of(&s),
        vec![Guard::Proved, Guard::Proved, Guard::Proved, Guard::Active]
    );
}

#[test]
fn guards_stay_when_exec_is_narrowed_without_a_branch() {
    // v_cmpx_lt_f32 v0, v1 ; v_mov_b32 v2, 1.0: EXEC now depends on the compare
    let words = [0x7c220300, 0x7e0402f2, 0xbf810000];
    let s = st(&words).unwrap();
    assert_eq!(guards_of(&s), vec![Guard::Proved, Guard::Active]);
}

#[test]
fn pixel_discard_is_recognised() {
    // s_wqm_b64 s[2:3], exec ; v_cmpx_lt_f32 v0, v1 ; s_andn2_b64 s[2:3], s[2:3], exec ;
    // s_cbranch_scc0 LX ; s_wqm_b64 exec, s[2:3] ; v_mov_b32 v2, 1.0 ; s_endpgm ;
    // LX: exp null off, off, off, off done ; s_endpgm
    let words = [
        0xbe820a7e, 0x7c220300, 0x8a827e02, 0xbf840003, 0xbefe0a02, 0x7e0402f2, 0xbf810000,
        0xf8000890, 0x00000000, 0xbf810000,
    ];
    let s = st(&words).unwrap();
    assert_eq!(s.demotes.len(), 1, "{:?}", s.demotes);
    let d = &s.demotes[0];
    let i = &func(&words).blocks[d.block].insts[d.inst].instr;
    assert_eq!(i.name(), "s_andn2_b64");
    // the branch tests the SCC of a mask operation: per lane, its own live bit
    assert!(matches!(s.branches[d.branch], Some(BranchKind::Lane(_))));
}

#[test]
fn an_andn2_that_feeds_a_normal_exit_is_no_discard() {
    // the exit does real work (a vector instruction), so this is an ordinary test
    let words = [
        0xbe820a7e, 0x7c220300, 0x8a827e02, 0xbf840003, 0xbefe0a02, 0x7e0402f2, 0xbf810000,
        0x7e040280, 0xbf810000,
    ];
    assert!(st(&words).unwrap().demotes.is_empty());
}

#[test]
fn readfirstlane_of_a_uniform_value_is_a_copy() {
    // v_mov_b32 v0, s8 ; v_readfirstlane_b32 s1, v0 ; s_endpgm
    let words = [0x7e000208, 0x7e020500, 0xbf810000];
    let f = func(&words);
    assert!(type_masks(&f).cross_lane.is_empty());
    assert!(structure(&f).is_ok());
}

/// Whether `workgroup_flow` proves the block holding the `s_barrier` reached by every
/// invocation, SGPR s2/s3 being user data (the same value in every invocation).
fn barrier_in_flow(words: &[u32], wave32: bool) -> bool {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let regs = EntryRegs::new().with_sgprs(0..16).with_vgprs(0..8);
    let f = build(&code, 0, wave32, &regs).unwrap();
    let mut s = structure_with(&f, true).unwrap();
    s.uniform_sgprs = (0..16).collect();
    let flow = workgroup_flow(&f, &s);
    let b = f
        .blocks
        .iter()
        .position(|b| b.insts.iter().any(|i| i.instr.name() == "s_barrier"))
        .unwrap();
    flow[b]
}

#[test]
fn a_lane_mask_built_from_a_uniform_scalar_is_not_workgroup_uniform() {
    // The 64-bit value of s[2:3] is the same in every invocation, but bit n of it is the bit
    // of lane n: `vccz` on it differs between waves (a branch over `s_barrier`).
    const SKIP: u32 = 0xbf860001; // s_cbranch_vccz +1
    const BARRIER_END: [u32; 2] = [0xbf8a0000, 0xbf810000];
    let w32: [(&str, Vec<u32>, bool); 4] = [
        // s_mov vcc_hi, 0; s_and_b32 vcc_lo, exec_lo, s2
        ("and", vec![0xbeeb0380, 0x876a027e], false),
        // s_mov vcc_hi, 0; s_bfm_b32 vcc_lo, s2, 0
        ("bfm", vec![0xbeeb0380, 0x926a8002], false),
        // s_mov vcc_hi, 0; v_cndmask_b32 v8, 0, 1, s2; v_cmp_ne_u32 vcc_lo, 0, v8
        (
            "cndmask",
            vec![0xbeeb0380, 0xd5010008, 0x00090280, 0x7d8a1080],
            false,
        ),
        // the same test on `s_cselect_b32 s8, exec_lo, 0` after `s_cmp_eq_u32 s2, 0`
        (
            "cselect",
            vec![0xbeeb0380, 0xbf068002, 0x8508807e, 0x876a087e],
            true,
        ),
    ];
    for (name, head, want) in w32 {
        let mut words = head;
        words.push(SKIP);
        words.extend(BARRIER_END);
        assert_eq!(barrier_in_flow(&words, true), want, "wave32 {name}");
    }
    let w64: [(&str, Vec<u32>, bool); 2] = [
        // s_and_b64 vcc, exec, s[2:3]
        ("and", vec![0x87ea027e], false),
        // s_bfm_b64 vcc, s2, 0
        ("bfm", vec![0x92ea8002], false),
    ];
    for (name, head, want) in w64 {
        let mut words = head;
        words.push(SKIP);
        words.extend(BARRIER_END);
        assert_eq!(barrier_in_flow(&words, false), want, "wave64 {name}");
    }
}

#[test]
fn a_vector_value_written_under_a_partial_exec_hi_is_not_workgroup_uniform() {
    const SKIP: u32 = 0xbf860001;
    const BARRIER_END: [u32; 2] = [0xbf8a0000, 0xbf810000];
    // v_mov v9, 5; v_mov v8, v0; [s_mov_b32 exec_hi, 0;] v_mov v8, 5; [s_mov_b64 exec, -1;]
    // v_cmp_eq_u32 vcc, v9, v8: lanes 32.. keep their lane id when EXEC's high half is empty.
    let mut partial = vec![
        0x7e120285, 0x7e100300, 0xbeff0380, 0x7e100285, 0xbefe04c1, 0x7d841109,
    ];
    let mut whole = vec![0x7e120285, 0x7e100300, 0x7e100285, 0x7d841109];
    for words in [&mut partial, &mut whole] {
        words.push(SKIP);
        words.extend(BARRIER_END);
    }
    assert!(!barrier_in_flow(&partial, false));
    assert!(barrier_in_flow(&whole, false));
}

/// The meaning given to the `v_readfirstlane` at byte `at`.
fn lane_at(words: &[u32], at: usize) -> Option<LaneUse> {
    type_masks(&func(words)).lanes.get(&at).copied()
}

#[test]
fn readfirstlane_of_a_sum_with_a_uniform_carry_is_a_copy() {
    // v_mov v2, 3; v_mov v3, 0; v_add_co_u32 v2, vcc, v2, s8;
    // v_add_co_ci_u32 v3, vcc, s9, v3, vcc; v_readfirstlane_b32 s1, v3 (+0x14); s_endpgm
    let tail = [0x50060609, 0x7e020503, 0xbf810000];
    let mut words = vec![0x7e040283, 0x7e060280, 0xd70f6a02, 0x02001102];
    words.extend(tail);
    assert_eq!(lane_at(&words, 0x14), Some(LaneUse::Copy));
    // the same carry out of v0 + s8: v0 differs per lane, so does the carry
    let mut words = vec![0x7e040283, 0x7e060280, 0xd70f6a02, 0x02001100];
    words.extend(tail);
    assert_eq!(lane_at(&words, 0x14), Some(LaneUse::FirstLane));
}

/// The meaning of the `v_readfirstlane` at +0x10 once `promote_uniform_first_lanes` ran for a
/// compute launch of the given thread ids and group size.
fn lane_after_promotion(words: &[u32], thread_ids: Vec<(u16, u32)>, group: [u32; 3]) -> LaneUse {
    let f = func(words);
    let mut s = structure(&f).unwrap();
    s.thread_ids = thread_ids;
    s.group = group;
    promote_uniform_first_lanes(&f, &mut s);
    s.masks.lanes[&0x10]
}

#[test]
fn readfirstlane_under_one_thread_id_is_a_copy() {
    // v_cmp_eq_u32 vcc, 0, v0; s_and_saveexec_b64 s[0:1], vcc; ds_read_b32 v5, v2;
    // v_readfirstlane_b32 s14, v5 (+0x10); v_mov v6, s14; s_mov_b64 exec, s[0:1]; s_endpgm
    let body = [
        0xbe80246a, 0xd8d80000, 0x05000002, 0x7e1c0505, 0x7e0c020e, 0xbefe0400, 0xbf810000,
    ];
    let with = |cmp: u32| [&[cmp][..], &body].concat();
    let one = with(0x7d840080);
    assert_eq!(lane_at(&one, 0x10), Some(LaneUse::FirstLane));
    assert_eq!(
        lane_after_promotion(&one, vec![(0, 255)], [256, 1, 1]),
        LaneUse::Copy
    );
    // x == 0 holds in a lane of every row when y varies too
    assert_eq!(
        lane_after_promotion(&one, vec![(0, 15), (1, 15)], [16, 16, 1]),
        LaneUse::FirstLane
    );
    // a per-lane right side (v_cmp_eq_u32 vcc, v1, v0) may match in several lanes
    assert_eq!(
        lane_after_promotion(&with(0x7d840101), vec![(0, 255)], [256, 1, 1]),
        LaneUse::FirstLane
    );
}

#[test]
fn readfirstlane_feeding_its_own_loop_exit_is_a_copy() {
    // v_mov v1, <init>; loop: v_add_nc_u32 v1, 1, v1; v_readfirstlane_b32 s0, v1 (+0x08);
    // s_cmp_lt_u32 s0, 8; s_cbranch_scc1 loop; s_endpgm
    let with = |init: u32| {
        vec![
            init, 0x4a020281, 0x7e000501, 0xbf0a8800, 0xbf85fffc, 0xbf810000,
        ]
    };
    // from 0 the counter is the same in every lane at each iteration, given the exit test
    // its own read feeds
    let zero = with(0x7e020280);
    assert_eq!(lane_after_promotion_at(&zero, 0x08), LaneUse::Copy);
    // from the thread id it is not
    let tid = with(0x7e020300);
    assert_eq!(lane_after_promotion_at(&tid, 0x08), LaneUse::FirstLane);
}

/// The meaning of the `v_readfirstlane` at `at` once `promote_uniform_first_lanes` ran for a
/// 64-thread one-dimensional group.
fn lane_after_promotion_at(words: &[u32], at: usize) -> LaneUse {
    lane_after_promotion_in(words, at, vec![(0, 63)], [64, 1, 1])
}

/// `lane_after_promotion_at` for a launch of the given thread ids and group size.
fn lane_after_promotion_in(
    words: &[u32],
    at: usize,
    thread_ids: Vec<(u16, u32)>,
    group: [u32; 3],
) -> LaneUse {
    let f = func(words);
    let mut s = structure(&f).unwrap();
    s.thread_ids = thread_ids;
    s.group = group;
    promote_uniform_first_lanes(&f, &mut s);
    s.masks.lanes[&at]
}

#[test]
fn readfirstlane_under_a_flag_of_one_flattened_thread_is_a_copy() {
    // v_lshl_add_u32 v2, v1, <shift>, v0; v_mov v0, 0; s_mov_b64 s[0:1], exec;
    // v_cmpx_eq_u32 0, v2; s_cbranch_execz +1; v_mov v0, -1; s_mov_b64 exec, s[0:1];
    // v_cmpx_eq_u32 <flag>, v0; s_cbranch_execz +4; ds_read_b32 v5, v3;
    // v_readfirstlane_b32 s14, v5 (+0x30); v_mov v6, s14; s_endpgm
    let with = |shift: u32, flag: u32| {
        vec![
            0xd7460002, shift, 0x7e000280, 0xbe80047e, 0x7da40480, 0xbf880001, 0x7e0002c1,
            0xbefe0400, flag, 0xbf880004, 0xd8d80000, 0x05000003, 0x7e1c0505, 0x7e0c020e,
            0xbf810000,
        ]
    };
    let run = |w: &[u32]| lane_after_promotion_in(w, 0x30, vec![(0, 15), (1, 15)], [16, 16, 1]);
    // (y << 4) + x names one thread of a 16x16 group, so only one lane holds the flag -1
    assert_eq!(run(&with(0x04010901, 0x7da400c1)), LaneUse::Copy);
    // (y << 28) + x is still injective: the largest y is 15.
    assert_eq!(run(&with(0x04013901, 0x7da400c1)), LaneUse::Copy);
    // Larger shifts wrap u32: y=8 (or y=2) aliases y=0, even though x fits.
    assert_eq!(run(&with(0x04013b01, 0x7da400c1)), LaneUse::FirstLane);
    assert_eq!(run(&with(0x04013f01, 0x7da400c1)), LaneUse::FirstLane);
    // (y << 3) + x does not: x reaches 15
    assert_eq!(run(&with(0x04010701, 0x7da400c1)), LaneUse::FirstLane);
    // every other lane holds 0
    assert_eq!(run(&with(0x04010901, 0x7da40080)), LaneUse::FirstLane);
}

#[test]
fn a_branch_on_a_lone_copy_inside_its_skipped_region_keeps_it_a_copy() {
    // the flag shape of `readfirstlane_under_a_flag_of_one_flattened_thread_is_a_copy`, with
    // `<skip>` at +0x24, then ds_read_b32 v5, v3; v_readfirstlane_b32 s14, v5 (+0x30);
    // s_cmp_eq_u32 s14, 0; s_cbranch_scc1 +1; v_mov v6, s14; s_endpgm
    let with = |skip: u32| {
        vec![
            0xd7460002, 0x04010901, 0x7e000280, 0xbe80047e, 0x7da40480, 0xbf880001, 0x7e0002c1,
            0xbefe0400, 0x7da400c1, skip, 0xd8d80000, 0x05000003, 0x7e1c0505, 0xbf06800e,
            0xbf850001, 0x7e0c020e, 0xbf810000,
        ]
    };
    let run = |w: &[u32]| lane_after_promotion_in(w, 0x30, vec![(0, 15), (1, 15)], [16, 16, 1]);
    // s_cbranch_execz to the end: only the flagged lane runs the scalar branch
    assert_eq!(run(&with(0xbf880006)), LaneUse::Copy);
    // without it (s_nop) every invocation tests a read that may have had no lane
    assert_eq!(run(&with(0xbf800000)), LaneUse::FirstLane);
}

#[test]
fn a_third_varying_axis_keeps_a_flattened_id_read_first_lane() {
    // (y << 4) + x, then mark the matching thread with -1 and read under that flag.
    let words = [
        0xd7460002, 0x04010901, 0x7e000280, 0xbe80047e, 0x7da40480, 0xbf880001, 0x7e0002c1,
        0xbefe0400, 0x7da400c1, 0xbf880004, 0xd8d80000, 0x05000003, 0x7e1c0505, 0x7e0c020e,
        0xbf810000,
    ];
    assert_eq!(
        lane_after_promotion_in(&words, 0x30, vec![(0, 15), (1, 15)], [16, 16, 1]),
        LaneUse::Copy
    );
    // The same x/y pair names one thread in each z slice.
    assert_eq!(
        lane_after_promotion_in(&words, 0x30, vec![(0, 15), (1, 15), (2, 1)], [16, 16, 2]),
        LaneUse::FirstLane
    );
}

#[test]
fn another_derived_id_keeps_a_read_first_lane() {
    // v_add_nc_u32 v2, v1, v1; v_cmp_eq_u32 vcc, 0, v2;
    // s_and_saveexec_b64 s[0:1], vcc; ds_read_b32 v5, v3;
    // v_readfirstlane_b32 s14, v5 (+0x14); v_mov v6, s14; restore EXEC; end.
    // 2*y still identifies every x of the matching row, not a single thread.
    let words = [
        0x4a040301, 0x7d840480, 0xbe80246a, 0xd8d80000, 0x05000003, 0x7e1c0505, 0x7e0c020e,
        0xbefe0400, 0xbf810000,
    ];
    assert_eq!(
        lane_after_promotion_in(&words, 0x14, vec![(0, 15), (1, 15)], [16, 16, 1]),
        LaneUse::FirstLane
    );
}

#[test]
fn a_chain_of_s_and_with_an_unprovable_base_stays_linear() {
    // v_cmp_lt_f32 vcc, v0, v1 ; s_mov_b32 s0, vcc (an unprovable base: the compare's block
    // is in no whole-wave set) ; s_and_b32 s2, s8, exec_lo (a mask bounded by EXEC) ;
    // 40 x s_and_b32 s0, s2, s0 ; s_endpgm. Without the failed-value set, every chained s_and
    // proves the same value again on each path (exponential).
    let mut words = vec![0x7c020300, 0xbe80036a, 0x87027e08];
    words.extend(std::iter::repeat_n(0x87000002, 40));
    words.push(0xbf810000);
    let f = func(&words);
    let s = structure_with(&f, true).unwrap();
    let blocks: Vec<BlockId> = (0..f.blocks.len()).collect();
    let whole: HashSet<BlockId> = HashSet::default();
    let region = BitRegion {
        blocks: &blocks,
        whole: &whole,
    };
    let last = f
        .vals
        .iter()
        .enumerate()
        .filter(|(_, v)| v.reg == Reg::S(0) && matches!(v.def, ValDef::Inst { .. }))
        .map(|(k, _)| Val(k as u32))
        .next_back()
        .unwrap();
    PROVE_BIT_CALLS.with(|c| c.set(0));
    let mut p = BitProof::default();
    // the base is unprovable, so the whole chain refuses
    assert!(!own_bit(&f, &s, region, last, &mut p));
    // a few calls per link of the 40, not one exponential pass
    let calls = PROVE_BIT_CALLS.with(|c| c.get());
    assert!(calls <= 40 * 8, "prove_bit calls: {calls}");
}
