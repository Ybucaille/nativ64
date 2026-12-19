//! Some compute reductions skip the rest of the kernel on an empty wave, and
//! skip individual stores with narrower EXEC tests. Entering those regions
//! with EXEC empty lets the shuffles execute in converged control flow. Keep
//! the original masks on all instructions, in particular on memory writes.

use super::{is_exec, structure, Func, Inst, Reg, Src, StructError, Structured, Term, ValDef};
use crate::shader::ir;
use crate::shader::native::StageData;

/// Retry a refused full-wave compute stage with redundant EXEC skips removed.
/// Always structure and check the resulting SSA again.
pub fn structure_stage(f: Func, stage: &StageData) -> Result<(Func, Structured), StructError> {
    let err = match structure(&f) {
        Ok(st) => return Ok((f, st)),
        Err(e) => e,
    };
    let StageData::Compute(c) = stage else {
        return Err(err);
    };
    if f.wave32
        || !matches!(err, StructError::CrossLane(_))
        || c.group.iter().product::<u32>() % 64 != 0
    {
        return Err(err);
    }
    if let Some(g) = predicated(&f) {
        if let Ok(st) = structure(&g) {
            return Ok((g, st));
        }
    }
    Err(err)
}

// Scalar reads on the extra path must use fixed descriptors. Reject lane data,
// joins, computed offsets and indirection beyond the descriptor itself.
fn fixed(f: &Func, s: Src, depth: usize) -> bool {
    let Src::Val(v) = s else {
        return matches!(s, Src::Const(_));
    };
    let def = f.vals[v.0 as usize];
    match def.def {
        ValDef::Arg => matches!(def.reg, Reg::S(_)),
        ValDef::Inst { block, index } if depth > 0 => {
            let i = &f.blocks[block].insts[index];
            let n = i.instr.name();
            (n == "s_mov_b32" || n.starts_with("s_load_dword"))
                && i.srcs.iter().flatten().all(|&a| fixed(f, a, depth - 1))
        }
        _ => false,
    }
}

// A recorded mask is a subset of one half of the outer EXEC. The flag
// distinguishes equality, needed when scalars escape an inner guard.
type Mask = (Reg, bool);

fn track(f: &Func, i: &Inst, masks: &mut [Option<Mask>]) -> Option<()> {
    let n = i.instr.name();
    let old = |k| {
        i.imps
            .iter()
            .filter(|(r, _)| is_exec(*r))
            .nth(k)
            .map(|p| p.1)
    };
    let mask = |s| match s {
        Some(Src::Val(v)) => masks[v.0 as usize],
        _ => None,
    };
    let mut written = [None; 4];
    match n {
        "s_mov_b64" => {
            for (k, &s) in i.srcs[0].iter().enumerate() {
                written[k] = mask(Some(s));
            }
        }
        "s_and_saveexec_b64" => {
            for k in 0..2 {
                let (half, same) = mask(old(k))?;
                written[k] = Some((half, same));
                let entry = matches!(i.srcs[0][k], Src::Val(v) if super::uniform::restored_entry_exec(f, v, half, 8));
                written[k + 2] = Some((half, same && entry));
            }
        }
        _ if n.starts_with("v_cmpx_") => {
            written[0] = Some((Reg::ExecLo, false));
            written[1] = Some((Reg::ExecHi, false));
        }
        "s_barrier" | "s_or_b64" | "s_and_b64" => {}
        _ if n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword") => {
            if !i.srcs.iter().flatten().all(|&s| fixed(f, s, 3)) {
                return None;
            }
        }
        _ if n.starts_with("v_movrel") || n.starts_with("v_writelane") => return None,
        _ if n.starts_with("v_") => {}
        "image_store" | "image_load" | "image_gather4_lz" | "image_sample_l"
        | "image_sample_lz" | "ds_read_b32" | "ds_read2_b32" | "ds_write_b32" | "ds_write2_b32"
        | "ds_swizzle_b32" => {
            if i.instr.mem.gds || old(0).is_none() || old(1).is_none() {
                return None;
            }
        }
        _ => return None,
    }
    for (k, &(r, v)) in i.dsts.iter().enumerate() {
        let relation = written.get(k).copied().flatten();
        if is_exec(r) && relation.map(|v| v.0) != Some(r) {
            return None;
        }
        masks[v.0 as usize] = relation;
    }
    Some(())
}

fn predicated(f: &Func) -> Option<Func> {
    let end = f.blocks.len() - 1;
    let last = f
        .blocks
        .iter()
        .rposition(|b| b.insts.iter().any(|i| i.instr.name() == "ds_swizzle_b32"))?;
    let first = f.blocks[..last].iter().position(
        |b| matches!(b.term, Term::Branch { op: "s_cbranch_execz", taken, .. } if taken == end),
    )?;
    if !matches!(f.blocks[end].term, Term::End) || !f.blocks[end].insts.is_empty() {
        return None;
    }
    let Term::Branch { cond, fall, .. } = &f.blocks[first].term else {
        return None;
    };
    if *fall != first + 1 || cond.len() != 2 {
        return None;
    }
    let mut masks = vec![None; f.vals.len()];
    for &(half, word) in cond {
        let Src::Val(v) = word else { return None };
        masks[v.0 as usize] = Some((half, true));
    }
    let mut cuts = vec![first];
    for b in first + 1..end {
        let block = &f.blocks[b];
        if block.preds.iter().any(|&p| p < first || p >= b)
            || block.phis.iter().any(|p| is_exec(p.reg))
        {
            return None;
        }
        for i in &block.insts {
            track(f, i, &mut masks)?;
        }
        match &block.term {
            Term::Jump(j) if *j == b + 1 => {}
            Term::Branch {
                op: "s_cbranch_execz",
                cond,
                taken,
                fall,
            } if *fall == b + 1 && *taken > b => {
                if b >= last {
                    continue;
                }
                // Only skip a straight store region. It can narrow EXEC but
                // cannot restore it, synchronize or write a register outside
                // EXEC. Scalar phis would leak the speculative path unless
                // this test is exactly the outer one (already known nonempty).
                let same = cond.iter().all(
                    |&(r, s)| matches!(s, Src::Val(v) if masks[v.0 as usize] == Some((r, true))),
                );
                if !same
                    && f.blocks[*taken]
                        .phis
                        .iter()
                        .any(|p| !matches!(p.reg, Reg::V(_)))
                {
                    return None;
                }
                if *taken > *fall + 2 {
                    return None;
                }
                for inner in &f.blocks[*fall..*taken] {
                    if matches!(inner.term, Term::Branch { taken: t, .. } if t != *taken)
                        || inner.insts.iter().any(|i| {
                            let n = i.instr.name();
                            n == "s_barrier"
                                || n.starts_with("v_readlane")
                                || n.starts_with("v_readfirstlane")
                                || n == "s_mov_b64" && i.dsts.iter().any(|(r, _)| is_exec(*r))
                        })
                    {
                        return None;
                    }
                }
                cuts.push(b);
            }
            _ => return None,
        }
    }
    Some(ir::without_skips(f, &cuts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{ir::EntryRegs, native::CsData};

    // A bounds check, a second guard with the saved launch mask, then
    // a shuffle and a workgroup barrier. The original EXEC stays narrowed.
    const REDUCE: [u32; 12] = [
        0xbe86047e, // s_mov_b64 s[6:7], exec
        0x7c020300, // v_cmp_lt_f32 vcc, v0, v1
        0xbe82246a, // s_and_saveexec_b64 s[2:3], vcc
        0xbf880007, // s_cbranch_execz end
        0xbe842406, // s_and_saveexec_b64 s[4:5], s[6:7]
        0xbf880001, // s_cbranch_execz restore
        0x7e0402f2, // v_mov_b32 v2, 1
        0xbefe0404, // restore: s_mov_b64 exec, s[4:5]
        0xd8d4101f, 0x01000000, // ds_swizzle_b32 v1, v0 swap 4
        0xbf8a0000, // s_barrier
        0xbf810000, // end: s_endpgm
    ];

    fn kernel(words: &[u32]) -> Func {
        kernel_ranged(words, 0..4)
    }

    fn kernel_ranged(words: &[u32], vgprs: std::ops::Range<u16>) -> Func {
        let code: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ir::build(
            &code,
            0,
            false,
            &EntryRegs::new().with_sgprs(8..12).with_vgprs(vgprs),
        )
        .unwrap()
    }

    fn compute(n: u32) -> StageData {
        StageData::Compute(CsData {
            rsrc2: 0,
            group: [n, 1, 1],
        })
    }

    #[test]
    fn empty_waves_still_reach_the_shuffle_and_barrier() {
        let f = kernel(&REDUCE);
        assert!(matches!(structure(&f), Err(StructError::CrossLane(_))));
        assert!(structure_stage(f.clone(), &compute(63)).is_err());
        let (g, st) = structure_stage(f, &compute(256)).unwrap();
        assert!(g
            .blocks
            .iter()
            .all(|b| !matches!(b.term, Term::Branch { .. })));
        assert!(g
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.instr.name() == "s_barrier"));
        assert!(matches!(
            st.masks.lanes.get(&32),
            Some(super::super::LaneUse::Swizzle { .. })
        ));
    }

    #[test]
    fn scalar_surviving_the_join_requires_the_same_mask() {
        let mut words = REDUCE.to_vec();
        words[3] = 0xbf880008;
        words[6] = 0xbe880380; // s_mov_b32 s8, 0
        words.insert(8, 0x7e040208); // v_mov_b32 v2, s8
        let f = kernel(&words);
        assert!(f
            .blocks
            .iter()
            .flat_map(|b| &b.phis)
            .any(|p| p.reg == Reg::S(8)));
        let g = predicated(&f).unwrap();
        assert!(g.blocks.iter().all(|b| b.phis.is_empty()));

        words[4] = 0xbe842408; // s_and_saveexec_b64 s[4:5], s[8:9]
        assert!(predicated(&kernel(&words)).is_none());
    }

    // The accepted shape, with a scalar crossing the inner join: the first
    // skip then lands on the restore block and s8 is defined on the other edge.
    fn with_scalar_phi() -> Vec<u32> {
        let mut words = REDUCE.to_vec();
        words[3] = 0xbf880008;
        words[6] = 0xbe880380; // s_mov_b32 s8, 0
        words.insert(8, 0x7e040208); // v_mov_b32 v2, s8
        words
    }

    #[test]
    fn non_uniform_condition_is_refused() {
        let words = with_scalar_phi();
        // The inner skip tests EXEC narrowed by vcc, not the outer mask.
        let mut narrowed = words.clone();
        narrowed[4] = 0xbe84246a; // s_and_saveexec_b64 s[4:5], vcc
        assert!(predicated(&kernel(&narrowed)).is_none());
        assert!(structure_stage(kernel(&narrowed), &compute(64)).is_err());
        // The same shape with the outer mask is accepted.
        assert!(predicated(&kernel(&words)).is_some());
    }

    #[test]
    fn unchecked_memory_access_is_refused() {
        let mut words = REDUCE.to_vec();
        words[3] = 0xbf880008; // first skip lands on end (now index 12)
        words.remove(6); // v_mov_b32 v2, 1
        words.insert(6, 0x0000_1004); // ds_write_b64 v4, v[16:17] offset:513
        words.insert(6, 0xd934_0201);
        words[5] = 0xbf880002; // inner skip lands on restore (now index 8)
        let f = kernel_ranged(&words, 0..20);
        assert!(predicated(&f).is_none());
        assert!(structure_stage(f, &compute(64)).is_err());
    }

    #[test]
    fn mask_half_of_another_origin_is_refused() {
        let mut words = with_scalar_phi();
        // The inner skip tests a mask saved from s[8:9], not from the entry EXEC.
        words[4] = 0xbe842408; // s_and_saveexec_b64 s[4:5], s[8:9]
        assert!(predicated(&kernel(&words)).is_none());
        assert!(structure_stage(kernel(&words), &compute(64)).is_err());
    }

    #[test]
    fn skips_stay_when_the_body_can_reactivate_lanes_or_skip_a_barrier() {
        for (index, word) in [
            (7, 0xbefe0402), // restore pre-bounds EXEC
            (7, 0xbefe0408), // restore unknown SGPRs
            (6, 0xbf8a0000), // barrier inside the inner skip
        ] {
            let mut words = REDUCE;
            words[index] = word;
            assert!(structure_stage(kernel(&words), &compute(64)).is_err());
        }
    }
}
