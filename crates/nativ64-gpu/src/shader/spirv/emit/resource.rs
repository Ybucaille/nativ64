//! Memory and resources of the vertex and pixel stages (chunk 9a, `docs/shaders.md`,
//! Resources and Chunk 9 design): which SMEM loads read a descriptor table, scalar and buffer
//! loads and stores as bounds-checked device-address accesses, and `image_sample*` on the
//! bindless arrays.
//!
//! A descriptor a table slot holds is never interpreted: the load that reads it writes the
//! slot's registry index into the first dword, reconstructs only proven numeric fields,
//! and leaves other words zero. The
//! operands that use the descriptor find the object by that index. The words of such a
//! descriptor used as numbers require a bit-demand proof and separate view metadata,
//! so nothing can observe the stand-in as native descriptor bytes.

use crate::fx::{HashMap, HashSet};
use std::collections::{BTreeMap, BTreeSet};

use spirv::GlslStd450Op as GL;
use spirv::{Capability, Decoration, Op, StorageClass};

use super::{bad, Gen, Opd, SpirvError, Tr, R};
use crate::shader::gfx10::Enc;
use crate::shader::io::{Class, StageIo};
use crate::shader::ir::{Func, Inst, Reg, Src, Term, Val, ValDef};
use crate::shader::resource::{legacy_typed, unified_typed, SamplerDesc, PACKED};
use crate::shader::spirv::alu::{Backend, Ctx, Unsupported};
use crate::shader::spirv::builder::inst;
use crate::shader::structure::{BranchKind, Guard, LaneUse};

fn refuse<T>(op: &str) -> R<T> {
    Err(SpirvError::Unsupported(Unsupported {
        chunk: 9,
        op: op.to_string(),
    }))
}

// ---------------------------------------------------------------------------------------
// Tracing

/// What the program's SMEM loads and descriptor operands are, found before emission.
pub(in crate::shader::spirv) struct Analysis {
    /// The SMEM loads that read a descriptor table: `(block, instruction)` → user SGPR.
    table_loads: HashMap<(usize, usize), u16>,
    /// Where each loaded descriptor dword comes from: the table's user SGPR and the byte
    /// offset in the table, when the program loads it at a constant one (chunk 10c: the used
    /// rows say whether such a slot is an SRV or a UAV).
    origin: HashMap<Val, (u16, u32)>,
    /// Values carrying the opaque registry index (only the load's first word), and
    /// copies, agreeing phis and scalar spills of those indices.
    loaded: HashSet<Val>,
    /// Table loads whose proven numeric fields must be fetched from view metadata.
    numeric_loads: HashSet<(usize, usize)>,
    /// Four-word table loads of a V# the program uses as numbers (and only as a buffer): they
    /// yield the whole V# of the view record (base, stride, `num_records`, selectors, format)
    /// instead of the registry index, so the program's own arithmetic and its use as a built
    /// buffer agree.
    numeric_buffers: HashSet<(usize, usize)>,
    /// The words of those loads.
    device_words: HashSet<Val>,
    /// A raw scalar load or a built buffer has a base that does not trace to user data: an
    /// address the program read from memory or computed from it, which the backend cannot
    /// translate (`Translated::memory_addresses`).
    memory_addresses: bool,
    /// The SMEM loads that read user dwords past the 16 user SGPRs of a compute program
    /// (`spill_loads`) → the first user dword each reads.
    spill_loads: HashMap<(usize, usize), u32>,
    /// The values those loads define: user data, like the user SGPRs.
    spilled: HashSet<Val>,
    /// The program has an `image_store*` or `image_atomic*`: in a vertex or pixel program, which
    /// carries no used-resource rows, an image load through a descriptor without an origin
    /// might then read a UAV.
    image_writes: bool,
}

/// Whether `s` is computed from user data and constants only (scalar arithmetic, copies and
/// phis of such): a root descriptor's address, or a flag word of a buffer the code builds.
fn user_derived(f: &Func, device: &HashSet<Val>, s: Src, depth: u32) -> bool {
    user_derived_in(f, device, s, depth, &mut HashSet::default())
}

/// `user_derived`, with the values being examined: a cycle (a loop-carried phi) adds nothing
/// of its own, so it is user data when everything that enters it is.
fn user_derived_in(
    f: &Func,
    device: &HashSet<Val>,
    s: Src,
    depth: u32,
    open: &mut HashSet<Val>,
) -> bool {
    let Src::Val(v) = s else {
        return matches!(s, Src::Const(_));
    };
    if depth > 24 {
        return false;
    }
    // a word of a V# we made from a view record: its base is already a device address
    if device.contains(&v) || open.contains(&v) {
        return true;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        ValDef::Arg => matches!(info.reg, Reg::S(_)),
        ValDef::Phi { block, index } => {
            open.insert(v);
            let ok = f.blocks[block].phis[index]
                .args
                .iter()
                .all(|(_, a)| user_derived_in(f, device, *a, depth + 1, open));
            open.remove(&v);
            ok
        }
        ValDef::Inst { .. } => {
            let Some(i) = def_inst(f, v) else {
                return false;
            };
            matches!(i.instr.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk)
                && i.srcs
                    .iter()
                    .flatten()
                    .all(|a| user_derived_in(f, device, *a, depth + 1, open))
        }
    }
}

/// Whether the program reads memory through an address that is not user data: a raw scalar
/// load, or a buffer the code builds (not loaded from a table), whose words are not
/// user-derived.
fn reads_memory_addresses(f: &Func, a: &Analysis) -> bool {
    let (loaded, table_loads) = (&a.loaded, &a.table_loads);
    // the words of a view's V# and the dwords read from the root block are user data
    let device: HashSet<Val> = a.device_words.union(&a.spilled).copied().collect();
    let device = &device;
    let is_loaded = |s: &Src| matches!(s, Src::Val(v) if loaded.contains(v));
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            let name = i.instr.name();
            let words: Option<&[Src]> = match i.instr.enc {
                Enc::Smem if name.starts_with("s_load_dword") => {
                    if table_loads.contains_key(&(b, k))
                        || a.spill_loads.contains_key(&(b, k))
                        || matches!(
                            i.srcs.first().map(Vec::as_slice),
                            Some([Src::CodeLo(_), Src::CodeHi])
                        )
                    {
                        None
                    } else {
                        i.srcs.first().map(Vec::as_slice)
                    }
                }
                Enc::Smem if name.starts_with("s_buffer_load") => i.srcs.first().map(Vec::as_slice),
                Enc::Mubuf | Enc::Mtbuf => {
                    i.srcs.len().checked_sub(2).map(|n| i.srcs[n].as_slice())
                }
                _ => None,
            };
            let Some(w) = words else { continue };
            if w.first().is_some_and(is_loaded) {
                continue;
            }
            if !w.iter().all(|s| user_derived(f, device, *s, 0)) {
                return true;
            }
        }
    }
    false
}

/// `s` with the scalar copies (`s_mov_b32`) it went through taken off.
fn uncopied(f: &Func, mut s: Src) -> Src {
    for _ in 0..24 {
        let Src::Val(v) = s else {
            break;
        };
        match def_inst(f, v) {
            Some(i) if i.instr.name() == "s_mov_b32" => {
                match i.srcs.first().and_then(|w| w.first()) {
                    Some(x) => s = *x,
                    None => break,
                }
            }
            _ => break,
        }
    }
    s
}

/// The entry value of user SGPR `n`.
fn is_user_arg(f: &Func, s: Src, n: u16) -> bool {
    matches!(s, Src::Val(v)
        if f.vals[v.0 as usize].def == ValDef::Arg && f.vals[v.0 as usize].reg == Reg::S(n))
}

/// Compute programs get 16 user SGPRs: one whose layout puts parameters past them reads those
/// through the address in user dwords 0-1 (its high dword masked to 40 bits), user dword 16 at
/// byte 0 (VIctory `resource.rs`, `spill_loads`: facts only). `spill` says the stage is such a
/// program. The SMEM loads through that address, with the first user dword each reads; the
/// root block holds every user dword (`backend/vk/rootblock.rs`), so the loads read it there.
fn spill_loads(f: &Func, spill: bool, tables: &BTreeSet<u16>) -> R<HashMap<(usize, usize), u32>> {
    let mut out = HashMap::default();
    if !spill {
        return Ok(out);
    }
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            let name = i.instr.name();
            if i.instr.enc != Enc::Smem || !name.starts_with("s_load_dword") {
                continue;
            }
            let Some(&[lo, hi]) = i.srcs.first().map(Vec::as_slice) else {
                continue;
            };
            let hi = uncopied(f, hi);
            let masked = match hi {
                Src::Val(v) => def_inst(f, v).is_some_and(|d| {
                    d.instr.name() == "s_and_b32"
                        && matches!(d.srcs.as_slice(),
                            [x, y] if matches!((x.first(), y.first()),
                                (Some(a), Some(Src::Const(_))) | (Some(Src::Const(_)), Some(a))
                                    if is_user_arg(f, uncopied(f, *a), 1)))
                }),
                _ => false,
            };
            if !is_user_arg(f, uncopied(f, lo), 0) || !(masked || is_user_arg(f, hi, 1)) {
                continue;
            }
            let soff = match i.srcs.get(1).and_then(|s| s.first()) {
                None => 0,
                Some(Src::Const(c)) => i64::from(*c as i32),
                Some(_) => return refuse("a computed offset into the user data past 16"),
            };
            let byte = i64::from(i.instr.mem.offset) + soff;
            let dwords = i.dsts.len() as i64;
            let end = 32 + i64::from(super::stage::USER_HIGH_DWORDS);
            if byte < 0 || byte % 4 != 0 || 16 + byte / 4 + dwords > end {
                return refuse("a load of user data outside the root block's user dwords");
            }
            // a table or heap row holds the low half of an address the root block carries in
            // full: read as a plain dword it would be the truncated address
            let first = 16 + byte / 4;
            if tables
                .iter()
                .any(|&t| (first..first + dwords).contains(&i64::from(t)))
            {
                return refuse("a load of a descriptor table row past the 16 user SGPRs");
            }
            out.insert((b, k), 16 + (byte / 4) as u32);
        }
    }
    Ok(out)
}

/// Whether `s` is computed from user dwords 0 or 1, the address of a spilling program's user data.
fn from_spill_address(f: &Func, s: Src, depth: u32) -> bool {
    let Src::Val(v) = s else {
        return false;
    };
    if depth > 24 {
        return true;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        ValDef::Arg => matches!(info.reg, Reg::S(0 | 1)),
        ValDef::Phi { block, index } => f.blocks[block].phis[index]
            .args
            .iter()
            .any(|(_, a)| *a != s && from_spill_address(f, *a, depth + 1)),
        ValDef::Inst { .. } => def_inst(f, v).is_some_and(|i| {
            i.srcs
                .iter()
                .flatten()
                .any(|a| from_spill_address(f, *a, depth + 1))
        }),
    }
}

fn def_inst(f: &Func, v: Val) -> Option<&Inst> {
    match f.vals[v.0 as usize].def {
        ValDef::Inst { block, index } => Some(&f.blocks[block].insts[index]),
        _ => None,
    }
}

/// The table user SGPR whose value `s` is plus an offset: the SGPR itself, copies, additions
/// of anything to such a value, phis whose inputs all agree.
fn table_of(f: &Func, tables: &BTreeSet<u16>, s: Src, depth: u32) -> Option<u16> {
    let Src::Val(v) = s else {
        return None;
    };
    if depth > 24 {
        return None;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        ValDef::Arg => match info.reg {
            Reg::S(n) if tables.contains(&n) => Some(n),
            _ => None,
        },
        ValDef::Phi { block, index } => {
            let mut found: Option<u16> = None;
            for (_, a) in &f.blocks[block].phis[index].args {
                if *a == s {
                    continue;
                }
                let n = table_of(f, tables, *a, depth + 1)?;
                if found.is_some_and(|x| x != n) {
                    return None;
                }
                found = Some(n);
            }
            found
        }
        ValDef::Inst { .. } => {
            let i = def_inst(f, v)?;
            if i.dsts.first().map(|d| d.1) != Some(v) {
                return None;
            }
            let at = |a: usize| i.srcs.get(a).and_then(|s| s.first()).copied();
            match i.instr.name() {
                "s_mov_b32" => table_of(f, tables, at(0)?, depth + 1),
                "s_add_u32" | "s_add_i32" => table_of(f, tables, at(0)?, depth + 1)
                    .or_else(|| table_of(f, tables, at(1)?, depth + 1)),
                _ => None,
            }
        }
    }
}

/// The table user SGPR whose value `s` is and the constant added to it: `table_of` where
/// every addition is of a constant.
fn table_addend(f: &Func, tables: &BTreeSet<u16>, s: Src, depth: u32) -> Option<(u16, u32)> {
    let Src::Val(v) = s else {
        return None;
    };
    if depth > 24 {
        return None;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        ValDef::Arg => match info.reg {
            Reg::S(n) if tables.contains(&n) => Some((n, 0)),
            _ => None,
        },
        ValDef::Phi { block, index } => {
            let mut found: Option<(u16, u32)> = None;
            for (_, a) in &f.blocks[block].phis[index].args {
                if *a == s {
                    continue;
                }
                let t = table_addend(f, tables, *a, depth + 1)?;
                if found.is_some_and(|x| x != t) {
                    return None;
                }
                found = Some(t);
            }
            found
        }
        ValDef::Inst { .. } => {
            let i = def_inst(f, v)?;
            if i.dsts.first().map(|d| d.1) != Some(v) {
                return None;
            }
            let at = |a: usize| i.srcs.get(a).and_then(|s| s.first()).copied();
            match i.instr.name() {
                "s_mov_b32" => table_addend(f, tables, at(0)?, depth + 1),
                "s_add_u32" | "s_add_i32" => {
                    let (a, b) = (at(0)?, at(1)?);
                    match (a, b) {
                        (x, Src::Const(k)) | (Src::Const(k), x) => {
                            let (n, c) = table_addend(f, tables, x, depth + 1)?;
                            Some((n, c.wrapping_add(k)))
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }
    }
}

/// The high dword of a table address is 0: the constant, or the carry of an addition that
/// started from 0.
fn high_is_zero(f: &Func, s: Src, depth: u32) -> bool {
    match s {
        Src::Const(0) => true,
        Src::Val(v) if depth <= 24 => {
            let info = f.vals[v.0 as usize];
            match info.def {
                ValDef::Phi { block, index } => f.blocks[block].phis[index]
                    .args
                    .iter()
                    .all(|(_, a)| *a == s || high_is_zero(f, *a, depth + 1)),
                ValDef::Inst { .. } => {
                    let Some(i) = def_inst(f, v) else {
                        return false;
                    };
                    let at = |a: usize| i.srcs.get(a).and_then(|s| s.first()).copied();
                    match i.instr.name() {
                        "s_mov_b32" => at(0).is_some_and(|a| high_is_zero(f, a, depth + 1)),
                        "s_addc_u32" => [at(0), at(1)]
                            .into_iter()
                            .all(|a| a.is_some_and(|a| high_is_zero(f, a, depth + 1))),
                        _ => false,
                    }
                }
                ValDef::Arg => false,
            }
        }
        _ => false,
    }
}

fn is_copy(i: &Inst) -> bool {
    matches!(i.instr.name(), "s_mov_b32" | "s_mov_b64")
}

/// Prove opaque indices through cycles of scalar copies, phis and spill slots. A forward
/// least fixed point alone cannot enter a loop-carried phi. First find values reachable
/// from a table index, then remove every value with any unproved input, including its
/// dependent cycles. Thus neither a rootless cycle nor a mixed numeric phi is an index.
fn index_closure(roots: &HashSet<Val>, flow: &HashMap<Val, Vec<Src>>) -> HashSet<Val> {
    let mut users: HashMap<Val, Vec<Val>> = HashMap::default();
    for (&dst, srcs) in flow {
        for src in srcs {
            if let Src::Val(v) = src {
                users.entry(*v).or_default().push(dst);
            }
        }
    }
    let mut indices = roots.clone();
    let mut work: Vec<_> = roots.iter().copied().collect();
    while let Some(v) = work.pop() {
        for &dst in users.get(&v).into_iter().flatten() {
            if indices.insert(dst) {
                work.push(dst);
            }
        }
    }
    work.extend(indices.iter().filter(|v| !roots.contains(*v)).copied());
    while let Some(v) = work.pop() {
        if !indices.contains(&v) || roots.contains(&v) {
            continue;
        }
        if !flow[&v]
            .iter()
            .all(|s| matches!(s, Src::Val(src) if indices.contains(src)))
        {
            indices.remove(&v);
            work.extend(users.get(&v).into_iter().flatten().copied());
        }
    }
    indices
}

/// Whether operand `j` of `i` (of `n`) is a place a descriptor goes.
fn descriptor_operand(i: &Inst, j: usize, n: usize) -> bool {
    match i.instr.enc {
        Enc::Smem => i.instr.name().starts_with("s_buffer_load") && j == 0,
        Enc::Mubuf | Enc::Mtbuf => j + 2 == n,
        Enc::Mimg => {
            let descriptors = 1 + usize::from(
                i.instr
                    .info
                    .slots
                    .contains(&crate::shader::gfx10::Slot::ImgSamp),
            );
            j + descriptors >= n
        }
        _ => false,
    }
}

/// Buffer, image and sampler operand roles, traced back to the load's first word.
/// A four-word load alone does not distinguish a V# from an S#.
fn descriptor_roles(
    f: &Func,
    lanes: &HashMap<usize, LaneUse>,
    slot_writes: &HashMap<(u16, u8), Vec<Src>>,
    slot_reads: &[(Val, (u16, u8))],
) -> HashMap<Val, u32> {
    let mut roles = HashMap::<Val, u32>::default();
    let mut stack = Vec::new();
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
        for (j, srcs) in i.srcs.iter().enumerate() {
            if !descriptor_operand(i, j, i.srcs.len()) {
                continue;
            }
            let role = if i.instr.enc != Enc::Mimg {
                1
            } else if j + 1 == i.srcs.len()
                && i.instr
                    .info
                    .slots
                    .contains(&crate::shader::gfx10::Slot::ImgSamp)
            {
                4
            } else if !matches!(i.instr.img.dim, 0..=5) {
                16 // The backend has no numeric record for this image dimension.
            } else {
                2 // Numeric metadata is available for both SRV and UAV image views.
            };
            if let Some(Src::Val(v)) = srcs.first() {
                stack.push((*v, role));
            }
        }
    }
    let reads: HashMap<_, _> = slot_reads.iter().copied().collect();
    while let Some((v, role)) = stack.pop() {
        let bits = roles.entry(v).or_default();
        if *bits & role == role {
            continue;
        }
        *bits |= role;
        let mut push = |s: Src| {
            if let Src::Val(v) = s {
                stack.push((v, role));
            }
        };
        if let Some(writes) = reads.get(&v).and_then(|slot| slot_writes.get(slot)) {
            writes.iter().copied().for_each(&mut push);
            continue;
        }
        match f.vals[v.0 as usize].def {
            ValDef::Phi { block, index } => f.blocks[block].phis[index]
                .args
                .iter()
                .for_each(|(_, s)| push(*s)),
            ValDef::Inst { block, index } => {
                let i = &f.blocks[block].insts[index];
                if is_copy(i) || matches!(lanes.get(&i.instr.at), Some(LaneUse::Copy)) {
                    if let Some(k) = i.dsts.iter().position(|d| d.1 == v) {
                        if let Some(s) = i.srcs.first().and_then(|srcs| srcs.get(k)) {
                            push(*s);
                        }
                    }
                }
            }
            ValDef::Arg => {}
        }
    }
    roles
}

/// Bits backed by the view record, not by the opaque heap tag/index. Layout facts:
/// VIctory-mirror `emit/mod.rs` documents the console's 16-bit image dimensions;
/// xcl-mirror `gpu/desc.rs` describes the V# stride and generic GFX10 T# fields.
/// Eight-word table loads use the T# metadata path even for size-only queries,
/// which need no image operand. The metadata reader checks the view's image kind.
/// Bound-range counts likewise retain their guarded metadata path without a buffer
/// operand. An incompatible operand role still refuses the read. Buffer stride and
/// selectors require a proven buffer use, since a four-word load also fits a sampler.
fn numeric_fields(width: usize, word: usize, role: u32) -> u32 {
    match (width, word, role) {
        (8, 1, 0 | 2) => 0xc000_0000, // WIDTH low two bits
        (8, 2, 0 | 2) => 0x3fff_ffff, // console WIDTH high fourteen bits, HEIGHT
        (8, 3, 0 | 2) => 0xf00f_f000, // BASE_LEVEL, LAST_LEVEL, TYPE
        (8, 4, 0 | 2) => 0xffff_1fff, // DEPTH, BASE_ARRAY
        (4, 1, 1) => 0x3fff_0000,     // STRIDE
        (4, 2, 0 | 1) => u32::MAX,    // NUM_RECORDS
        (4, 3, 1) => 0x0000_0fff,     // DST_SEL
        _ => 0,
    }
}

fn numeric_field_name(width: usize, word: usize, mask: u32, role: u32) -> &'static str {
    if role == 4 {
        return match word {
            0 => "sampler clamp/filter/aniso fields",
            1 => "sampler MIN_LOD/MAX_LOD",
            2 => "sampler LOD_BIAS/filter fields",
            _ => "sampler border/metadata fields",
        };
    }
    match (width, word) {
        (_, 0) => "BASE_ADDRESS",
        (8, 1) if mask & 0xff != 0 => "BASE_ADDRESS_HI",
        (8, 1) if mask & 0x1ff0_0000 != 0 => "FORMAT",
        (8, 1) if mask & 0xc000_0000 != 0 => "WIDTH",
        (8, 1) => "MIN_LOD or resource flags",
        (8, 2) if mask & 0x3fff_ffff != 0 => "WIDTH/HEIGHT",
        (8, 2) => "resource flags or reserved bits",
        (8, 3) if mask & 0xfff != 0 => "DST_SEL",
        (8, 3) if mask & 0xf000_0000 != 0 => "TYPE",
        (8, 3) if mask & 0x000f_f000 != 0 => "BASE_LEVEL/LAST_LEVEL",
        (8, 3) => "SW_MODE or resource flags",
        (8, 4) => "DEPTH or BASE_ARRAY",
        (8, 5) => "MAX_MIP or metadata flags",
        (8, _) => "metadata address or compression flags",
        (4, 1) if mask & 0xffff != 0 => "BASE_ADDRESS_HI",
        (4, 1) if mask & 0x3fff_0000 != 0 => "STRIDE",
        (4, 1) => "buffer flags",
        (4, 2) => "NUM_RECORDS",
        (4, 3) if mask & 0xfff != 0 => "DST_SEL",
        (4, 3) if mask & 0x7f000 != 0 => "FORMAT",
        (4, 3) => "buffer flags",
        _ => "unknown descriptor field",
    }
}

/// Transfer the demanded result bits through simple integer operations. Anything else
/// consumes all operand bits. In particular arithmetic, compares and dynamic extracts do
/// not constitute a proof that an opaque address/format bit is irrelevant.
fn bit_inputs(i: &Inst, result: u32) -> Option<Vec<u32>> {
    if i.instr.sdwa.is_some() || i.instr.dpp.is_some() || i.instr.mods != Default::default() {
        return None;
    }
    let at = |n: usize| i.srcs.get(n)?.first().copied();
    let constant = |n: usize| match at(n) {
        Some(Src::Const(k)) => Some(k),
        _ => None,
    };
    let name = i.instr.name();
    if is_copy(i) || name == "v_mov_b32" {
        return Some(vec![result; i.srcs.len()]);
    }
    let pair = match name {
        "s_and_b32" | "v_and_b32" => [
            result & constant(1).unwrap_or(u32::MAX),
            result & constant(0).unwrap_or(u32::MAX),
        ],
        "s_or_b32" | "v_or_b32" => [
            result & !constant(1).unwrap_or(0),
            result & !constant(0).unwrap_or(0),
        ],
        "s_xor_b32" | "v_xor_b32" => [result; 2],
        "s_lshr_b32" => [result << (constant(1)? & 31), 0],
        "s_lshl_b32" => [result >> (constant(1)? & 31), 0],
        "s_bfe_u32" => {
            let control = constant(1)?;
            let offset = control & 31;
            let width = ((control >> 16) & 0x7f).min(32 - offset);
            let field = u32::MAX.checked_shr(32 - width).unwrap_or(0);
            [(result & field) << offset, 0]
        }
        "v_alignbit_b32" => {
            let shift = constant(2)? & 31;
            return Some(vec![
                result.checked_shr(32 - shift).unwrap_or(0),
                result << shift,
                0,
            ]);
        }
        _ => return None,
    };
    Some(pair.to_vec())
}

/// A backwards bit-demand fixed point. Only shader-local analysis data is retained, and
/// every value's mask grows monotonically (at most 32 bits). Copies, agreeing or mixed
/// phis, and spills all transfer demand, including cycles; unused joins need no bytes.
fn numeric_demand(
    f: &Func,
    loaded: &HashSet<Val>,
    lanes: &HashMap<usize, LaneUse>,
    slot_writes: &HashMap<(u16, u8), Vec<Src>>,
    slot_reads: &[(Val, (u16, u8))],
    image_words: &HashMap<Val, u32>,
    constants: &HashSet<Val>,
) -> HashMap<Val, u32> {
    let mut demand: HashMap<Val, u32> = HashMap::default();
    loop {
        let mut changed = false;
        let mut next = Vec::new();
        for blk in &f.blocks {
            for p in &blk.phis {
                let mask = demand.get(&p.dst).copied().unwrap_or(0);
                // A word of a loaded image or sampler descriptor that joins a value the code
                // computed is a register the compiler reused: the number read after the
                // join is the computed one. No shader can observe the base address, the
                // array base or the filter and clamp state of a view, so the opaque bits of
                // the descriptor edge are never read as numbers (the source's value there
                // is undefined); only the bits a view record reconstructs (sizes, mips,
                // type, depth and array base) keep their demand. A constant on the other edge is no computed
                // value: phi(word, 0) tested against zero is a null-descriptor test, which
                // reads the descriptor itself, so such a join keeps its whole demand.
                let mixed = p
                    .args
                    .iter()
                    .any(|(_, s)| matches!(s, Src::Val(v) if image_words.contains_key(v)))
                    && p.args.iter().any(|(_, s)| {
                        matches!(s, Src::Val(v) if !image_words.contains_key(v)
                        && *v != p.dst
                        && !constants.contains(v))
                    });
                next.extend(p.args.iter().map(|(_, s)| match s {
                    Src::Val(v) if mixed => {
                        (*s, mask & image_words.get(v).copied().unwrap_or(u32::MAX))
                    }
                    _ => (*s, mask),
                }));
            }
            for i in &blk.insts {
                if matches!(
                    lanes.get(&i.instr.at),
                    Some(LaneUse::SlotWrite { .. } | LaneUse::SlotRead { .. })
                ) {
                    continue;
                }
                let result = i.dsts.iter().fold(0, |mask, (reg, v)| {
                    let bits = demand.get(v).copied().unwrap_or(0);
                    // SCC observes whether the entire integer result is zero.
                    mask | if *reg == Reg::Scc && bits != 0 {
                        u32::MAX
                    } else {
                        bits
                    }
                });
                let masks = if matches!(
                    lanes.get(&i.instr.at),
                    Some(LaneUse::Copy | LaneUse::FirstLane | LaneUse::Waterfall)
                ) {
                    Some(vec![result; i.srcs.len()])
                } else {
                    bit_inputs(i, result)
                };
                for (j, srcs) in i.srcs.iter().enumerate() {
                    let symbolic = descriptor_operand(i, j, i.srcs.len())
                        && matches!(srcs.first(), Some(Src::Val(v)) if loaded.contains(v));
                    if symbolic {
                        continue;
                    }
                    if is_copy(i) {
                        // A 64-bit copy has separate demand for its two dwords.
                        for (k, s) in srcs.iter().enumerate() {
                            let mask = i
                                .dsts
                                .get(k)
                                .and_then(|d| demand.get(&d.1))
                                .copied()
                                .unwrap_or(0);
                            next.push((*s, mask));
                        }
                    } else {
                        let mask = masks.as_ref().map_or(u32::MAX, |m| m[j]);
                        next.extend(srcs.iter().map(|s| (*s, mask)));
                    }
                }
                // A masked vector write may preserve its old value. Other implicit
                // operands (EXEC, carry, condition) conservatively consume all bits.
                for (reg, s) in &i.imps {
                    let mask = i
                        .dsts
                        .iter()
                        .find(|d| d.0 == *reg)
                        .map(|d| demand.get(&d.1).copied().unwrap_or(0))
                        .unwrap_or(u32::MAX);
                    next.push((*s, mask));
                }
            }
            if let Term::Branch { cond, .. } = &blk.term {
                next.extend(cond.iter().map(|(_, s)| (*s, u32::MAX)));
            }
        }
        for (dst, slot) in slot_reads {
            let mask = demand.get(dst).copied().unwrap_or(0);
            if let Some(writes) = slot_writes.get(slot) {
                next.extend(writes.iter().map(|s| (*s, mask)));
            }
        }
        for (s, mask) in next {
            if mask == 0 {
                continue;
            }
            if let Src::Val(v) = s {
                let bits = demand.entry(v).or_default();
                if mask & !*bits != 0 {
                    *bits |= mask;
                    changed = true;
                }
            }
        }
        if !changed {
            return demand;
        }
    }
}

pub(in crate::shader::spirv) fn analyze(
    f: &Func,
    tables: &BTreeSet<u16>,
    spill: bool,
    lanes: &HashMap<usize, LaneUse>,
) -> Result<Analysis, SpirvError> {
    let spill_loads = spill_loads(f, spill, tables)?;
    let spilled = spill_loads
        .keys()
        .flat_map(|&(b, k)| f.blocks[b].insts[k].dsts.iter().map(|d| d.1))
        .collect();
    let mut a = Analysis {
        spill_loads,
        spilled,
        table_loads: HashMap::default(),
        origin: HashMap::default(),
        loaded: HashSet::default(),
        numeric_loads: HashSet::default(),
        numeric_buffers: HashSet::default(),
        device_words: HashSet::default(),
        memory_addresses: false,
        image_writes: f.blocks.iter().any(|blk| {
            blk.insts.iter().any(|i| {
                let n = i.instr.name();
                n.starts_with("image_store") || n.starts_with("image_atomic")
            })
        }),
    };
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            let name = i.instr.name();
            if i.instr.enc != Enc::Smem
                || !name.starts_with("s_load_dword")
                || a.spill_loads.contains_key(&(b, k))
            {
                continue;
            }
            let Some(&[lo, hi]) = i.srcs.first().map(Vec::as_slice) else {
                continue;
            };
            let Some(n) = table_of(f, tables, lo, 0) else {
                if spill && (from_spill_address(f, lo, 0) || from_spill_address(f, hi, 0)) {
                    return refuse("a scalar load through the address of the user data past 16");
                }
                continue;
            };
            if !high_is_zero(f, hi, 0) {
                return refuse("a table address with a high dword");
            }
            a.table_loads.insert((b, k), n);
            a.loaded.insert(i.dsts[0].1);
            // the slot's constant offset: what the program added to the table's address,
            // the immediate and a constant SGPR offset
            let soff = match i.srcs.get(1).and_then(|s| s.first()) {
                None => Some(0),
                Some(Src::Const(k)) => Some(*k),
                Some(_) => None,
            };
            if let (Some((t, add)), Some(soff)) = (table_addend(f, tables, lo, 0), soff) {
                let at = add
                    .wrapping_add(soff)
                    .wrapping_add(i.instr.mem.offset as u32);
                a.origin.extend(i.dsts.iter().map(|d| (d.1, (t, at))));
            }
        }
    }
    if a.loaded.is_empty() {
        a.memory_addresses = reads_memory_addresses(f, &a);
        return Ok(a);
    }
    // Spill slots (`LaneUse::SlotWrite` / `SlotRead`, an SGPR spilled to a VGPR lane): a slot
    // every write of which is a loaded descriptor dword passes it on like a copy.
    let mut slot_writes: HashMap<(u16, u8), Vec<Src>> = HashMap::default();
    let mut slot_reads: Vec<(Val, (u16, u8))> = Vec::new();
    for i in f.blocks.iter().flat_map(|blk| &blk.insts) {
        match lanes.get(&i.instr.at) {
            Some(&LaneUse::SlotWrite { vgpr, lane }) => {
                if let Some(&s) = i.srcs.first().and_then(|s| s.first()) {
                    slot_writes.entry((vgpr, lane)).or_default().push(s);
                }
            }
            Some(&LaneUse::SlotRead { vgpr, lane }) => {
                if let Some(d) = i.dsts.first() {
                    slot_reads.push((d.1, (vgpr, lane)));
                }
            }
            _ => {}
        }
    }
    let mut flow: HashMap<Val, Vec<Src>> = HashMap::default();
    for blk in &f.blocks {
        for p in &blk.phis {
            if !p.args.is_empty() {
                flow.insert(p.dst, p.args.iter().map(|(_, s)| *s).collect());
            }
        }
        for i in blk.insts.iter().filter(|i| is_copy(i)) {
            for (j, (reg, val)) in i.dsts.iter().enumerate() {
                if *reg != Reg::Scc {
                    if let Some(s) = i.srcs.first().and_then(|s| s.get(j)) {
                        flow.insert(*val, vec![*s]);
                    }
                }
            }
        }
    }
    for (dst, slot) in &slot_reads {
        if let Some(writes) = slot_writes.get(slot).filter(|w| !w.is_empty()) {
            flow.insert(*dst, writes.clone());
        }
    }
    let roles = descriptor_roles(f, lanes, &slot_writes, &slot_reads);
    // The words of the image and sampler descriptors, and the copies and joins of only such
    // words, with the bits a view record gives.
    let mut image_words: HashMap<Val, u32> = HashMap::default();
    for &(b, k) in a.table_loads.keys() {
        let i = &f.blocks[b].insts[k];
        let role = roles.get(&i.dsts[0].1).copied().unwrap_or(0);
        if role == 2 || role == 4 {
            for (word, (_, v)) in i.dsts.iter().enumerate() {
                image_words.insert(*v, numeric_fields(i.dsts.len(), word, role));
            }
        }
    }
    loop {
        let before = image_words.len();
        for (dst, srcs) in &flow {
            if image_words.contains_key(dst) {
                continue;
            }
            let mut keep = u32::MAX;
            let mut any = false;
            let all = srcs.iter().all(|s| match s {
                Src::Val(v) if v == dst => true,
                Src::Val(v) => image_words.get(v).is_some_and(|m| {
                    keep &= m;
                    any = true;
                    true
                }),
                _ => false,
            });
            if all && any {
                image_words.insert(*dst, keep);
            }
        }
        if image_words.len() == before {
            break;
        }
    }
    // Values that are copies and joins of constants only: not a value the code computed.
    let mut constants: HashSet<Val> = HashSet::default();
    loop {
        let before = constants.len();
        for (dst, srcs) in &flow {
            if constants.contains(dst) {
                continue;
            }
            let all = srcs.iter().all(|s| match s {
                Src::Val(v) if v == dst => true,
                Src::Val(v) => constants.contains(v),
                Src::Const(_) => true,
                _ => false,
            });
            if all && srcs.iter().any(|s| !matches!(s, Src::Val(v) if v == dst)) {
                constants.insert(*dst);
            }
        }
        if constants.len() == before {
            break;
        }
    }
    // Numeric demand follows copies, phis and scalar spills even when they also carry
    // ordinary numbers. A dead phi reads no bits; a descriptor operand still needs its
    // symbolic identity, so a mixed phi must not silently become a built descriptor.
    // A V# that is only ever a buffer and whose opaque words are read is not symbolic: its
    // load gives the whole V# of the view record (a device address, not a title one), the
    // loads it joins with go the same way, and the program's arithmetic and its use as a
    // built buffer then agree. Loop until no further load switches.
    let mut seeds = a.loaded.clone();
    let demand = loop {
        a.loaded = index_closure(&seeds, &flow);
        let demand = numeric_demand(
            f,
            &a.loaded,
            lanes,
            &slot_writes,
            &slot_reads,
            &image_words,
            &constants,
        );
        let mut grew = false;
        for (b, blk) in f.blocks.iter().enumerate() {
            for (k, i) in blk.insts.iter().enumerate() {
                if !a.table_loads.contains_key(&(b, k))
                    || a.numeric_buffers.contains(&(b, k))
                    || i.dsts.len() != 4
                    || roles.get(&i.dsts[0].1) != Some(&1)
                {
                    continue;
                }
                let opaque = i.dsts.iter().enumerate().any(|(word, (_, v))| {
                    demand.get(v).copied().unwrap_or(0) & !numeric_fields(4, word, 1) != 0
                });
                if opaque {
                    a.numeric_buffers.insert((b, k));
                    seeds.remove(&i.dsts[0].1);
                    a.device_words.extend(i.dsts.iter().map(|d| d.1));
                    grew = true;
                }
            }
        }
        if !grew {
            break demand;
        }
    };
    // A table index may have several origins. Keep an exact table offset only when
    // all inputs agree; a cyclic or disagreeing origin can still use the run-time view.
    loop {
        let before = a.origin.len();
        for (&dst, srcs) in &flow {
            if !a.loaded.contains(&dst) || a.origin.contains_key(&dst) {
                continue;
            }
            let mut from = srcs.iter().filter_map(|s| match s {
                Src::Val(v) if *v != dst => Some(a.origin.get(v).copied()),
                Src::Val(_) => None,
                _ => Some(None),
            });
            if let Some(Some(o)) = from.next() {
                if from.all(|x| x == Some(o)) {
                    a.origin.insert(dst, o);
                }
            }
        }
        if a.origin.len() == before {
            break;
        }
    }
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, i) in blk.insts.iter().enumerate() {
            if !a.table_loads.contains_key(&(b, k)) || a.numeric_buffers.contains(&(b, k)) {
                continue;
            }
            let role = roles.get(&i.dsts[0].1).copied().unwrap_or(0);
            for (word, (_, v)) in i.dsts.iter().enumerate() {
                let mask = demand.get(v).copied().unwrap_or(0);
                let missing = mask & !numeric_fields(i.dsts.len(), word, role);
                if missing != 0 {
                    let slot = match a.origin.get(v) {
                        Some((sgpr, offset)) => format!("table s{sgpr}+{offset:#x}"),
                        None => "a dynamic or merged table slot".into(),
                    };
                    let kind = match role {
                        1 => "buffer operand",
                        2 => "image operand",
                        4 => "sampler operand",
                        16 => "image dimension has no numeric view record",
                        0 => "descriptor kind not proven",
                        _ => "inconsistent descriptor operand kinds",
                    };
                    return refuse(&format!(
                        "the words of a loaded descriptor used as numbers: word {word} \
                         ({}) bits {missing:#010x}, s_load_dwordx{} at +{:#x}, {slot}; \
                         the requested field is not reconstructed; {kind}",
                        numeric_field_name(i.dsts.len(), word, missing, role),
                        i.dsts.len(),
                        i.instr.at
                    ));
                }
                if mask != 0 {
                    a.numeric_loads.insert((b, k));
                }
            }
        }
    }
    a.memory_addresses = reads_memory_addresses(f, &a);
    Ok(a)
}

// ---------------------------------------------------------------------------------------
// Emission state

/// The resource variables of the entry point, created on first use.
pub(in crate::shader::spirv) struct Res {
    analysis: Analysis,
    /// The root block pointer, computed in the entry block.
    pub(super) root: Option<u32>,
    /// Sampled-image arrays by image dimension: `(variable, image type)`.
    textures: BTreeMap<u8, (u32, u32)>,
    sampler_array: Option<u32>,
    /// The comparison variants (binding 4), read by the depth compares.
    sampler_cmp_array: Option<u32>,
    /// Storage-image arrays by image dimension: `(variable, image type)` (set 0, binding 1).
    images: BTreeMap<u8, (u32, u32)>,
    /// The same binding seen as `R32ui` images for the atomics, by image dimension.
    atomic_images: BTreeMap<u8, (u32, u32)>,
    /// The same, binding 3's `R64ui` views, for the 64-bit atomics.
    atomic64_images: BTreeMap<u8, (u32, u32)>,
    /// The workgroup memory (compute) and its size in dwords.
    lds: Option<u32>,
    /// The entry point needs linear groups of four for implicit compute derivatives.
    pub(super) compute_derivatives: bool,
    /// Static samplers: set 1, binding k = `samplers[k]`.
    pub(super) samplers: Vec<SamplerDesc>,
    static_vars: Vec<u32>,
    /// The constant array of the unified formats' element decodings.
    formats: Option<u32>,
    /// A `Function` variable the guarded loads write their result to.
    tmp: Option<u32>,
    /// The same for the high dword of a 64-bit result.
    tmp_hi: Option<u32>,
    /// One vec4 result shared by image loads with run-time binding selection.
    tmp_image: Option<u32>,
}

impl Res {
    /// Whether the entry reads a texture or a sampler of the bindless set, and whether it reads
    /// memory through an address that is not user data.
    pub(in crate::shader::spirv) fn flags(&self) -> (bool, bool, bool) {
        (
            !self.textures.is_empty()
                || !self.images.is_empty()
                || !self.atomic_images.is_empty()
                || !self.atomic64_images.is_empty()
                || self.sampler_array.is_some()
                || self.sampler_cmp_array.is_some()
                || !self.samplers.is_empty(),
            self.analysis.memory_addresses,
            !self.images.is_empty()
                || !self.atomic_images.is_empty()
                || !self.atomic64_images.is_empty(),
        )
    }

    pub(super) fn new(analysis: Analysis) -> Self {
        Self {
            analysis,
            root: None,
            textures: BTreeMap::new(),
            sampler_array: None,
            sampler_cmp_array: None,
            images: BTreeMap::new(),
            atomic_images: BTreeMap::new(),
            atomic64_images: BTreeMap::new(),
            lds: None,
            compute_derivatives: false,
            formats: None,
            samplers: Vec::new(),
            static_vars: Vec::new(),
            tmp: None,
            tmp_hi: None,
            tmp_image: None,
        }
    }
}

/// A buffer: base address and size in bytes (both 64-bit), stride (32-bit).
struct Buf {
    base: u32,
    size: u32,
    stride: u32,
}

/// `(set, binding)` of the bindless arrays (`docs/shaders.md`, Resources).
const SET_BINDLESS: u32 = 0;
const BIND_SAMPLED: u32 = 0;
const BIND_STORAGE: u32 = 1;
const BIND_SAMPLERS: u32 = 2;
/// The `R64_UINT` views of the 64-bit storage images (atomics only).
const BIND_ATOMIC64: u32 = 3;
/// The comparison variants of the heap samplers (`image_sample_c*`).
const BIND_SAMPLERS_CMP: u32 = 4;
/// The set of the static samplers.
const SET_STATIC: u32 = 1;

impl<'a> Tr<'a> {
    fn res(&mut self) -> &mut Res {
        &mut self.st().res
    }

    fn t64(&mut self) -> u32 {
        self.g.m.capability(Capability::Int64);
        self.g.m.global(Op::TypeInt, None, &[64, 0])
    }

    fn k64(&mut self, v: u64) -> u32 {
        let t = self.t64();
        self.g
            .m
            .global(Op::Constant, Some(t), &[v as u32, (v >> 32) as u32])
    }

    fn zext(&mut self, x: u32) -> u32 {
        let t = self.t64();
        self.g.op(Op::UConvert, t, &[x])
    }

    /// A 64-bit address as the 48 bits the console's address words hold, sign-extended from
    /// bit 47: the title is handed addresses with bits 63:48 cleared (RADV puts its memory in
    /// the upper half, `0xffff8...`; the title ORs flags into the high word), so a device
    /// address is rebuilt from the words it holds with this.
    fn sign_extend_48(&mut self, a: u32) -> u32 {
        let t64 = self.t64();
        let sixteen = self.k64(16);
        let up = self.g.op(Op::ShiftLeftLogical, t64, &[a, sixteen]);
        self.g.op(Op::ShiftRightArithmetic, t64, &[up, sixteen])
    }

    fn add64(&mut self, a: u32, b: u32) -> u32 {
        let t = self.t64();
        self.g.op(Op::IAdd, t, &[a, b])
    }

    fn add_k64(&mut self, a: u32, k: u64) -> u32 {
        let k = self.k64(k);
        self.add64(a, k)
    }

    fn root(&self) -> u32 {
        self.stage
            .as_ref()
            .and_then(|s| s.res.root)
            .expect("the root block")
    }

    /// A `u32` at a device address.
    fn bda_u32(&mut self, addr: u32) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[addr]);
        // MemoryAccess Aligned, 4
        self.g.op(Op::Load, tu, &[ptr, 2, 4])
    }

    fn bda_store_u32(&mut self, addr: u32, v: u32) {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[addr]);
        self.g.op0(Op::Store, &[ptr, v, 2, 4]);
    }

    /// `table_base[n]` (member 1 of the root block).
    fn table_base(&mut self, n: u16) -> u32 {
        let t = self.t64();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, t);
        let root = self.root();
        let (one, k) = (self.g.k(1), self.g.k(u32::from(n)));
        let a = self.g.op(Op::AccessChain, p, &[root, one, k]);
        self.g.op(Op::Load, t, &[a, 2, 8])
    }

    /// `table_reach[n]` (member 3 of the root block): the bytes imported from `table_base[n]`.
    fn table_reach(&mut self, n: u16) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let root = self.root();
        let (three, k) = (self.g.k(3), self.g.k(u32::from(n)));
        let a = self.g.op(Op::AccessChain, p, &[root, three, k]);
        self.g.op(Op::Load, tu, &[a, 2, 4])
    }

    /// `view_table` (member 2 of the root block).
    fn view_table(&mut self) -> u32 {
        let t = self.t64();
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, t);
        let root = self.root();
        let two = self.g.k(2);
        let a = self.g.op(Op::AccessChain, p, &[root, two]);
        self.g.op(Op::Load, t, &[a, 2, 8])
    }

    /// The `Function` variable a guarded access writes its result to.
    fn tmp_var(&mut self) -> u32 {
        if let Some(v) = self.res().tmp {
            return v;
        }
        let tu = self.g.t_u32();
        let pf = self.g.t_ptr(StorageClass::Function, tu);
        let v = self.g.m.id();
        self.g
            .locals
            .extend(inst(Op::Variable, &[pf, v, StorageClass::Function as u32]));
        self.res().tmp = Some(v);
        v
    }

    /// The `Function` variable of the high dword of a 64-bit result.
    fn tmp_hi_var(&mut self) -> u32 {
        if let Some(v) = self.res().tmp_hi {
            return v;
        }
        let tu = self.g.t_u32();
        let pf = self.g.t_ptr(StorageClass::Function, tu);
        let v = self.g.m.id();
        self.g
            .locals
            .extend(inst(Op::Variable, &[pf, v, StorageClass::Function as u32]));
        self.res().tmp_hi = Some(v);
        v
    }

    /// The value at `addr` when `valid`, else 0.
    fn guarded_load(&mut self, addr: u32, valid: u32) -> R<u32> {
        let tmp = self.tmp_var();
        let tu = self.g.t_u32();
        let zero = self.g.k(0);
        self.g.store(tmp, zero);
        self.guarded(Some(valid), |t| {
            let v = t.bda_u32(addr);
            t.g.store(tmp, v);
            Ok(())
        })?;
        Ok(self.g.load(tu, tmp))
    }

    fn and(&mut self, a: u32, b: Option<u32>) -> u32 {
        match b {
            Some(b) => {
                let tb = self.g.t_bool();
                self.g.op(Op::LogicalAnd, tb, &[a, b])
            }
            None => a,
        }
    }

    // -----------------------------------------------------------------------------------
    // Buffers

    /// A buffer a registry index names: the view table's record (`{kind, format, address,
    /// size, stride, 0, 0}`, 32 bytes). A record of another kind is an empty buffer.
    fn loaded_buf(&mut self, index: u32) -> Buf {
        let (tb, t64) = (self.g.t_bool(), self.t64());
        let rec = self.record(index);
        let at = |t: &mut Self, o: u64| {
            let a = t.add_k64(rec, o);
            t.bda_u32(a)
        };
        let kind = at(self, 0);
        let (lo, hi) = (at(self, 8), at(self, 12));
        let (size32, stride) = (at(self, 16), at(self, 20));
        let (lo, hi) = (self.zext(lo), self.zext(hi));
        let thirty_two = self.g.k(32);
        let hi = self.g.op(Op::ShiftLeftLogical, t64, &[hi, thirty_two]);
        let base = self.g.op(Op::BitwiseOr, t64, &[lo, hi]);
        let (all, one) = (self.g.k(u32::MAX), self.g.k(1));
        let unbounded = self.g.op(Op::IEqual, tb, &[size32, all]);
        let (s64, max) = (self.zext(size32), self.k64(u64::MAX));
        let size = self.g.op(Op::Select, t64, &[unbounded, max, s64]);
        let is_buf = self.g.op(Op::IEqual, tb, &[kind, one]);
        let none = self.k64(0);
        let size = self.g.op(Op::Select, t64, &[is_buf, size, none]);
        Buf { base, size, stride }
    }

    /// Proven size/type/mip fields of the image descriptor the registry index names,
    /// from its numeric view record (kind 2 or 3), independent of SRV/UAV image binding.
    fn texture_words(&mut self, index: u32) -> [u32; 4] {
        let rec = self.record(index);
        let tb = self.g.t_bool();
        let tu = self.g.t_u32();
        let kind = self.bda_u32(rec);
        let two = self.g.k(2);
        let three = self.g.k(3);
        let sampled = self.g.op(Op::IEqual, tb, &[kind, two]);
        let storage = self.g.op(Op::IEqual, tb, &[kind, three]);
        let is_texture = self.g.op(Op::LogicalOr, tb, &[sampled, storage]);
        [8, 12, 16, 20].map(|o| {
            let a = self.add_k64(rec, o);
            let w = self.bda_u32(a);
            let zero = self.g.k(0);
            self.g.op(Op::Select, tu, &[is_texture, w, zero])
        })
    }

    /// The four words of the V# of the view the registry index names, as the console would
    /// hold it, for a program that uses them as numbers and as a buffer: the base address
    /// (the device address of the record, which is what a built V# or a root descriptor
    /// holds here), the stride, `num_records`, the component selectors and the element
    /// format. Everything else (swizzling, tid, cache bits) is 0. A record that is not a
    /// buffer gives four zeros, a buffer of no bytes, as the symbolic path does.
    fn numeric_v_sharp(&mut self, index: u32) -> [u32; 4] {
        let rec = self.record(index);
        let kind = self.bda_u32(rec);
        let (tb, tu) = (self.g.t_bool(), self.g.t_u32());
        let one = self.g.k(1);
        let buffer = self.g.op(Op::IEqual, tb, &[kind, one]);
        let zero = self.g.k(0);
        let at = self.add_k64(rec, 8);
        let lo = self.bda_u32(at);
        let w0 = self.g.select(buffer, lo, zero);
        let at = self.add_k64(rec, 12);
        let hi = self.bda_u32(at);
        let mask = self.g.k(0xffff);
        let hi = self.g.op(Op::BitwiseAnd, tu, &[hi, mask]);
        let hi = self.g.select(buffer, hi, zero);
        let stride = self.buffer_field(index, 20, 0x3fff, 16);
        let w1 = self.g.op(Op::BitwiseOr, tu, &[hi, stride]);
        let w2 = self.num_records(index);
        let selectors = self.buffer_field(index, 28, 0xfff, 0);
        let format = self.buffer_field(index, 4, 0x0107_f000, 0);
        let w3 = self.g.op(Op::BitwiseOr, tu, &[selectors, format]);
        [w0, w1, w2, w3]
    }

    /// One exact field of a V# from registered buffer-view metadata. This cannot
    /// expose the host address stored in the same record as a native numeric address.
    fn buffer_field(&mut self, index: u32, offset: u64, mask: u32, shift: u32) -> u32 {
        let rec = self.record(index);
        let kind = self.bda_u32(rec);
        let at = self.add_k64(rec, offset);
        let value = self.bda_u32(at);
        let (tb, tu) = (self.g.t_bool(), self.g.t_u32());
        let one = self.g.k(1);
        let buffer = self.g.op(Op::IEqual, tb, &[kind, one]);
        let mask = self.g.k(mask);
        let value = self.g.op(Op::BitwiseAnd, tu, &[value, mask]);
        let shift = self.g.k(shift);
        let word = self.g.op(Op::ShiftLeftLogical, tu, &[value, shift]);
        let zero = self.g.k(0);
        self.g.select(buffer, word, zero)
    }

    /// Word 2 of the buffer descriptor of the registry index `index` names, from its view
    /// record (kind 1): the console's `num_records`, the size in bytes for a raw view (stride
    /// 0), else in elements of the stride (rounded up: a constant buffer's 16-byte rows);
    /// all ones for an unbounded size, 0 for a record of another kind.
    fn num_records(&mut self, index: u32) -> u32 {
        let rec = self.record(index);
        let (tb, tu) = (self.g.t_bool(), self.g.t_u32());
        let kind = self.bda_u32(rec);
        let at = self.add_k64(rec, 16);
        let size = self.bda_u32(at);
        let at = self.add_k64(rec, 20);
        let stride = self.bda_u32(at);
        let (zero, one, all) = (self.g.k(0), self.g.k(1), self.g.k(u32::MAX));
        // (size + stride - 1) / stride in 64 bits, a stride of 0 dividing by 1
        let raw = self.g.op(Op::IEqual, tb, &[stride, zero]);
        let div = self.g.select(raw, one, stride);
        let (s64, d64) = (self.zext(size), self.zext(div));
        let t64 = self.t64();
        let up = self.g.op(Op::IAdd, t64, &[s64, d64]);
        let k1 = self.k64(1);
        let up = self.g.op(Op::ISub, t64, &[up, k1]);
        let q = self.g.op(Op::UDiv, t64, &[up, d64]);
        let q = self.g.op(Op::UConvert, tu, &[q]);
        let unbounded = self.g.op(Op::IEqual, tb, &[size, all]);
        let q = self.g.select(unbounded, all, q);
        let is_buf = self.g.op(Op::IEqual, tb, &[kind, one]);
        self.g.select(is_buf, q, zero)
    }

    /// The address of view record `index`.
    fn record(&mut self, index: u32) -> u32 {
        let t64 = self.t64();
        let table = self.view_table();
        let i64 = self.zext(index);
        let five = self.g.k(5);
        let off = self.g.op(Op::ShiftLeftLogical, t64, &[i64, five]);
        self.add64(table, off)
    }

    /// A buffer built by the program: its four words are an RDNA2 V# (base in word 0 and
    /// the low 16 bits of word 1, stride in bits 16-29 of word 1, `num_records` in word 2;
    /// a stride scales `num_records`, -1 is unbounded).
    fn built_buf(&mut self, w: [u32; 4]) -> Buf {
        let (tb, tu, t64) = (self.g.t_bool(), self.g.t_u32(), self.t64());
        let (mask16, sixteen, mask14) = (self.g.k(0xffff), self.g.k(16), self.g.k(0x3fff));
        let hi = self.g.op(Op::BitwiseAnd, tu, &[w[1], mask16]);
        let (lo, hi) = (self.zext(w[0]), self.zext(hi));
        let thirty_two = self.g.k(32);
        let hi = self.g.op(Op::ShiftLeftLogical, t64, &[hi, thirty_two]);
        let base = self.g.op(Op::BitwiseOr, t64, &[lo, hi]);
        let base = self.sign_extend_48(base);
        let sh = self.g.op(Op::ShiftRightLogical, tu, &[w[1], sixteen]);
        let stride = self.g.op(Op::BitwiseAnd, tu, &[sh, mask14]);
        let (all, zero) = (self.g.k(u32::MAX), self.g.k(0));
        let unbounded = self.g.op(Op::IEqual, tb, &[w[2], all]);
        let raw = self.g.op(Op::IEqual, tb, &[stride, zero]);
        let (n64, s64) = (self.zext(w[2]), self.zext(stride));
        let scaled = self.g.op(Op::IMul, t64, &[n64, s64]);
        let bytes = self.g.op(Op::Select, t64, &[raw, n64, scaled]);
        let max = self.k64(u64::MAX);
        let size = self.g.op(Op::Select, t64, &[unbounded, max, bytes]);
        Buf { base, size, stride }
    }

    /// The buffer a descriptor operand names: loaded from a table, or built by the code.
    fn buffer_of(&mut self, rsrc: &[Src], vals: &[Opd<Gen>]) -> R<Buf> {
        let loaded =
            matches!(rsrc.first(), Some(Src::Val(v)) if self.res().analysis.loaded.contains(v));
        if loaded {
            let index = self.bits_of(vals[0]);
            return Ok(self.loaded_buf(index));
        }
        if vals.len() < 4 {
            return bad("a buffer resource of fewer than four dwords");
        }
        let w = [0, 1, 2, 3].map(|k| self.bits_of(vals[k]));
        Ok(self.built_buf(w))
    }

    /// The element decoding (`typed_code`) of the buffer a descriptor operand names: the view
    /// record's for a loaded one, else from the format of the V#'s word 3.
    fn resource_format(&mut self, rsrc: &[Src], vals: &[Opd<Gen>]) -> R<u32> {
        let loaded =
            matches!(rsrc.first(), Some(Src::Val(v)) if self.res().analysis.loaded.contains(v));
        if loaded {
            let index = self.bits_of(vals[0]);
            let rec = self.record(index);
            let at = self.add_k64(rec, 24);
            return Ok(self.bda_u32(at));
        }
        let Some(&w3) = vals.get(3) else {
            return bad("a buffer resource of fewer than four dwords");
        };
        let w3 = self.bits_of(w3);
        let tu = self.g.t_u32();
        let table = self.format_table();
        let (twelve, mask) = (self.g.k(12), self.g.k(0x7f));
        let x = self.g.op(Op::ShiftRightLogical, tu, &[w3, twelve]);
        let format = self.g.op(Op::BitwiseAnd, tu, &[x, mask]);
        let (level_bit, legacy_base) = (self.g.k(1 << 24), self.g.k(128));
        let level = self.g.op(Op::BitwiseAnd, tu, &[w3, level_bit]);
        let tb = self.g.t_bool();
        let zero = self.g.k(0);
        let unified = self.g.op(Op::INotEqual, tb, &[level, zero]);
        let legacy = self.g.op(Op::IAdd, tu, &[format, legacy_base]);
        let format = self.g.select(unified, format, legacy);
        let p = self.g.t_ptr(StorageClass::Private, tu);
        let a = self.g.op(Op::AccessChain, p, &[table, format]);
        Ok(self.g.load(tu, a))
    }

    /// DST_SEL from the original V# or the registered D3D12 view's component mapping.
    fn resource_selectors(&mut self, rsrc: &[Src], vals: &[Opd<Gen>]) -> R<u32> {
        let loaded =
            matches!(rsrc.first(), Some(Src::Val(v)) if self.res().analysis.loaded.contains(v));
        if loaded {
            let index = self.bits_of(vals[0]);
            let rec = self.record(index);
            let at = self.add_k64(rec, 28);
            return Ok(self.bda_u32(at));
        }
        let Some(&w3) = vals.get(3) else {
            return bad("a buffer resource of fewer than four dwords");
        };
        Ok(self.bits_of(w3))
    }

    /// Unified and legacy element decodings, selected by RESOURCE_LEVEL.
    fn format_table(&mut self) -> u32 {
        if let Some(v) = self.res().formats {
            return v;
        }
        let tu = self.g.t_u32();
        let n = self.g.k(256);
        let arr = self.g.m.global(Op::TypeArray, None, &[tu, n]);
        let codes: Vec<u32> = (0..128)
            .map(unified_typed)
            .chain((0..128).map(legacy_typed))
            .map(|code| self.g.k(code))
            .collect();
        let init = self.g.m.global(Op::ConstantComposite, Some(arr), &codes);
        let p = self.g.t_ptr(StorageClass::Private, arr);
        let var = self.g.m.global_var(p, StorageClass::Private, Some(init));
        self.g.m.name(var, "buffer_formats");
        self.st().vars.push(var);
        self.res().formats = Some(var);
        var
    }

    /// Component `j` of the element of decoding `format` at byte `off` of `buf` (address
    /// `at`; `address` is `(off, at)`), as the register's bits: converted from its numeric type; a component the format
    /// has not is 0, or 1 for the fourth; one outside the buffer reads as 0 bytes.
    fn typed_load(
        &mut self,
        buf: &Buf,
        address: (u32, u32),
        format: u32,
        j: u32,
        active: Option<u32>,
        d16: bool,
    ) -> R<u32> {
        let (off, at) = address;
        let (tu, tb, tf, t64) = (self.g.t_u32(), self.g.t_bool(), self.g.t_f32(), self.t64());
        let field = |t: &mut Self, shift: u32, mask: u32| {
            let (s, m) = (t.g.k(shift), t.g.k(mask));
            let x = t.g.op(Op::ShiftRightLogical, tu, &[format, s]);
            t.g.op(Op::BitwiseAnd, tu, &[x, m])
        };
        let count = field(self, 0, 7);
        let log2 = field(self, 3, 3);
        let numeric = field(self, 5, 7);
        let (one, jj) = (self.g.k(1), self.g.k(j));
        let present = self.g.op(Op::ULessThan, tb, &[jj, count]);
        // packed: one dword holds the four, 10, 10, 10 and 2 bits from bit 0
        let packed_log2 = self.g.k(PACKED);
        let packed = self.g.op(Op::IEqual, tb, &[log2, packed_log2]);
        let (four, zero) = (self.g.k(4), self.g.k(0));
        let size = self.g.op(Op::ShiftLeftLogical, tu, &[one, log2]);
        let size = self.g.select(packed, four, size);
        let skip = self.g.op(Op::IMul, tu, &[jj, size]);
        let skip = self.g.select(packed, zero, skip);
        let skip64 = self.zext(skip);
        let from = self.add64(off, skip64);
        let size64 = self.zext(size);
        let end = self.add64(from, size64);
        let inside = self.g.op(Op::ULessThanEqual, tb, &[end, buf.size]);
        let ok = self.g.op(Op::LogicalAnd, tb, &[present, inside]);
        let ok = self.and(ok, active);
        // the aligned dword that holds the component
        let at = self.add64(at, skip64);
        let mask = self.k64(!3);
        let aligned = self.g.op(Op::BitwiseAnd, t64, &[at, mask]);
        let word = self.guarded_load(aligned, ok)?;
        let low = self.g.op(Op::UConvert, tu, &[at]);
        let (three, eight, all) = (self.g.k(3), self.g.k(8), self.g.k(u32::MAX));
        let byte = self.g.op(Op::BitwiseAnd, tu, &[low, three]);
        let shift = self.g.op(Op::IMul, tu, &[byte, eight]);
        let packed_shift = self.g.k(10 * j);
        let shift = self.g.select(packed, packed_shift, shift);
        let x = self.g.op(Op::ShiftRightLogical, tu, &[word, shift]);
        let bits = self.g.op(Op::ShiftLeftLogical, tu, &[eight, log2]);
        let packed_bits = self.g.k(if j == 3 { 2 } else { 10 });
        let bits = self.g.select(packed, packed_bits, bits);
        let word_bits = self.g.k(32);
        let unused = self.g.op(Op::ISub, tu, &[word_bits, bits]);
        let ones = self.g.op(Op::ShiftRightLogical, tu, &[all, unused]);
        let raw = self.g.op(Op::BitwiseAnd, tu, &[x, ones]);
        let signed = self.g.op(Op::BitFieldSExtract, tu, &[raw, zero, bits]);
        // the conversions
        let max = self.g.op(Op::ConvertUToF, tf, &[ones]);
        let f = self.g.op(Op::ConvertUToF, tf, &[raw]);
        let unorm = self.g.op(Op::FDiv, tf, &[f, max]);
        let unorm = self.g.as_bits(unorm);
        let half_max = self.g.op(Op::ShiftRightLogical, tu, &[ones, one]);
        let half_max = self.g.op(Op::ConvertUToF, tf, &[half_max]);
        let f = self.g.op(Op::ConvertSToF, tf, &[signed]);
        let snorm = self.g.op(Op::FDiv, tf, &[f, half_max]);
        let low = self.g.fconst(-1.0);
        let snorm = self.g.ext(tf, GL::FMax, &[snorm, low]);
        let snorm = self.g.as_bits(snorm);
        let half = self.g.unpack_half(raw);
        let is_half = self.g.op(Op::IEqual, tb, &[log2, one]);
        let float = self.g.select(is_half, half, raw);
        let mut value = raw; // uint
        for (kind, v) in [(0, unorm), (1, snorm), (3, signed), (4, float)] {
            let k = self.g.k(kind);
            let is = self.g.op(Op::IEqual, tb, &[numeric, k]);
            value = self.g.select(is, v, value);
        }
        if d16 {
            value = self.typed_half(raw, bits, numeric, value);
        }
        // the default of a component the format has not
        let missing = if j == 3 {
            // uint (2) and sint (3) are the numeric types whose half is 1
            let half = self.g.op(Op::ShiftRightLogical, tu, &[numeric, one]);
            let integer = self.g.op(Op::IEqual, tb, &[half, one]);
            let float_one = self.g.k(if d16 { 0x3c00 } else { 1.0f32.to_bits() });
            let v = self.g.select(integer, one, float_one);
            let any = self.g.op(Op::INotEqual, tb, &[count, zero]);
            self.g.select(any, v, zero)
        } else {
            zero
        };
        Ok(self.g.select(present, value, missing))
    }

    /// Convert a decoded channel to the d16 register representation. Normalized integers
    /// round directly to half: an intermediate f32 can double-round a 16-bit UNORM/SNORM.
    fn typed_half(&mut self, raw: u32, bits: u32, numeric: u32, value: u32) -> u32 {
        let (tu, tb, t64) = (self.g.t_u32(), self.g.t_bool(), self.t64());
        let (zero, one) = (self.g.k(0), self.g.k(1));
        let signed = self.g.op(Op::BitFieldSExtract, tu, &[raw, zero, bits]);
        let max_u16 = self.g.k(0xffff);
        let uint = self.g.ext(tu, GL::UMin, &[value, max_u16]);
        let (min_i16, max_i16) = (self.g.k((-32768i32) as u32), self.g.k(32767));
        let sint = self.g.ext(tu, GL::SClamp, &[value, min_i16, max_i16]);
        let sint = self.g.op(Op::BitwiseAnd, tu, &[sint, max_u16]);
        let float = self.g.pack_half(value);
        let is_signed = self.g.op(Op::IEqual, tb, &[numeric, one]);
        let negative = self.g.op(Op::SLessThan, tb, &[signed, zero]);
        let abs = self.g.ext(tu, GL::SAbs, &[signed]);
        let magnitude = self.g.select(is_signed, abs, raw);
        let signed_bits = self.g.op(Op::ISub, tu, &[bits, one]);
        let width = self.g.select(is_signed, signed_bits, bits);
        let sixteen = self.g.k(16);
        let width = self.g.ext(tu, GL::UMin, &[width, sixteen]);
        let max = self.g.op(Op::ShiftLeftLogical, tu, &[one, width]);
        let max = self.g.op(Op::ISub, tu, &[max, one]);
        let magnitude = self.g.ext(tu, GL::UMin, &[magnitude, max]);
        let msb = self.g.ext(tu, GL::FindUMsb, &[magnitude]);
        let shift = self.g.op(Op::ISub, tu, &[width, msb]);
        let ten = self.g.k(10);
        let shift = self.g.op(Op::IAdd, tu, &[shift, ten]);
        let twenty_four = self.g.k(24);
        let shift = self.g.ext(tu, GL::UMin, &[shift, twenty_four]);
        let mag64 = self.zext(magnitude);
        let scaled = self.g.op(Op::ShiftLeftLogical, t64, &[mag64, shift]);
        let max64 = self.zext(max);
        let q = self.g.op(Op::UDiv, t64, &[scaled, max64]);
        let rem = self.g.op(Op::UMod, t64, &[scaled, max64]);
        let twice = self.g.op(Op::ShiftLeftLogical, t64, &[rem, one]);
        let above = self.g.op(Op::UGreaterThan, tb, &[twice, max64]);
        let tie = self.g.op(Op::IEqual, tb, &[twice, max64]);
        let q = self.g.op(Op::UConvert, tu, &[q]);
        let odd = self.g.op(Op::BitwiseAnd, tu, &[q, one]);
        let odd = self.g.op(Op::INotEqual, tb, &[odd, zero]);
        let tie_odd = self.g.op(Op::LogicalAnd, tb, &[tie, odd]);
        let up = self.g.op(Op::LogicalOr, tb, &[above, tie_odd]);
        let up = self.g.select(up, one, zero);
        let q = self.g.op(Op::IAdd, tu, &[q, up]);
        let exponent = self.g.op(Op::ISub, tu, &[twenty_four, shift]);
        let exponent = self.g.op(Op::ShiftLeftLogical, tu, &[exponent, ten]);
        let norm = self.g.op(Op::IAdd, tu, &[exponent, q]);
        let is_zero = self.g.op(Op::IEqual, tb, &[magnitude, zero]);
        let norm = self.g.select(is_zero, zero, norm);
        let sign = self.g.op(Op::LogicalAnd, tb, &[is_signed, negative]);
        let sign_bit = self.g.k(0x8000);
        let sign = self.g.select(sign, sign_bit, zero);
        let norm = self.g.op(Op::BitwiseOr, tu, &[norm, sign]);
        let mut result = norm;
        for (kind, v) in [(2, uint), (3, sint), (4, float)] {
            let k = self.g.k(kind);
            let is = self.g.op(Op::IEqual, tb, &[numeric, k]);
            result = self.g.select(is, v, result);
        }
        // PackHalf2x16 already supplies a zero upper half.
        result
    }

    /// Format-store selection is a component-swap rule, rather than the inverse of a load
    /// swizzle. Facts: RDNA2 hardware measurements in AnyPS5's docs/dev/debt/shader.md,
    /// StoreTexel (commit c8b83bac8b); no implementation code used.
    fn typed_store_channels(&mut self, data: [u32; 4], format: u32, selectors: u32) -> [u32; 4] {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let (zero, one, four, five, seven) = (
            self.g.k(0),
            self.g.k(1),
            self.g.k(4),
            self.g.k(5),
            self.g.k(7),
        );
        let count = self.g.op(Op::BitwiseAnd, tu, &[format, seven]);
        let six = self.g.k(6);
        let numeric = self.g.op(Op::ShiftRightLogical, tu, &[format, six]);
        let integer = self.g.op(Op::IEqual, tb, &[numeric, one]);
        let float_one = self.g.k(1.0f32.to_bits());
        let constant_one = self.g.select(integer, one, float_one);
        let sels = [0, 1, 2, 3].map(|j| {
            let shift = self.g.k(3 * j);
            let sel = self.g.op(Op::ShiftRightLogical, tu, &[selectors, shift]);
            self.g.op(Op::BitwiseAnd, tu, &[sel, seven])
        });
        let x = self.g.op(Op::IEqual, tb, &[sels[0], four]);
        let forward = self.g.op(Op::IEqual, tb, &[sels[1], five]);
        let y_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sels[1], four]);
        let z_constant = self.g.op(Op::ULessThanEqual, tb, &[sels[2], one]);
        let use_y = self.g.op(Op::LogicalAnd, tb, &[y_channel, z_constant]);
        let z_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sels[2], four]);
        let reversed = self.g.op(Op::LogicalOr, tb, &[use_y, z_channel]);
        let single = self.g.op(Op::IEqual, tb, &[count, one]);
        let two = self.g.k(2);
        let pair = self.g.op(Op::IEqual, tb, &[count, two]);
        let three = self.g.k(3);
        let vector_ty = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
        let vector = self.g.op(Op::CompositeConstruct, vector_ty, &data);
        [0, 1, 2, 3].map(|j| {
            let sel = self.g.select(forward, sels[j], sels[3 - j]);
            let index = self.g.op(Op::BitwiseAnd, tu, &[sel, three]);
            let rev = self.g.op(Op::ISub, tu, &[three, index]);
            let index = self.g.select(forward, index, rev);
            let channel = self.g.op(Op::VectorExtractDynamic, tu, &[vector, index]);
            let is_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sel, four]);
            let is_one = self.g.op(Op::IEqual, tb, &[sel, one]);
            let constant = self.g.select(is_one, constant_one, zero);
            let value = self.g.select(is_channel, channel, constant);
            let single_value = self.g.select(x, data[0], data[3]);
            let other = self.g.select(use_y, data[1], data[3]);
            let pair_value = if j == 0 {
                let rev = self.g.select(reversed, other, data[0]);
                self.g.select(x, data[0], rev)
            } else {
                let rev = self.g.select(reversed, data[0], data[3]);
                self.g.select(x, other, rev)
            };
            let value = self.g.select(pair, pair_value, value);
            self.g.select(single, single_value, value)
        })
    }

    /// Scale an f16 to a normalized integer with one RNE rounding. Multiplying in f32
    /// first can land on a false tie (e.g. 0x3801 * 65535). The half significand times
    /// a 16-bit format's maximum fits in 27 bits, with a binary denominator of 2^10..24.
    fn normalized_half_store(&mut self, half: u32, max: u32, signed: bool) -> u32 {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let (zero, one, ten) = (self.g.k(0), self.g.k(1), self.g.k(10));
        let (abs_mask, sign_mask) = (self.g.k(0x7fff), self.g.k(0x8000));
        let magnitude = self.g.op(Op::BitwiseAnd, tu, &[half, abs_mask]);
        let infinity = self.g.k(0x7c00);
        let nan = self.g.op(Op::UGreaterThan, tb, &[magnitude, infinity]);
        let magnitude = self.g.select(nan, zero, magnitude);
        let unit = self.g.k(0x3c00);
        let magnitude = self.g.ext(tu, GL::UMin, &[magnitude, unit]);
        let sign = self.g.op(Op::BitwiseAnd, tu, &[half, sign_mask]);
        let negative = self.g.op(Op::INotEqual, tb, &[sign, zero]);
        let magnitude = if signed {
            magnitude
        } else {
            self.g.select(negative, zero, magnitude)
        };
        let exponent = self.g.op(Op::ShiftRightLogical, tu, &[magnitude, ten]);
        let normal = self.g.op(Op::INotEqual, tb, &[exponent, zero]);
        let mantissa_mask = self.g.k(0x3ff);
        let mantissa = self.g.op(Op::BitwiseAnd, tu, &[magnitude, mantissa_mask]);
        let hidden = self.g.k(0x400);
        let hidden = self.g.select(normal, hidden, zero);
        let mantissa = self.g.op(Op::BitwiseOr, tu, &[mantissa, hidden]);
        let exponent = self.g.ext(tu, GL::UMax, &[exponent, one]);
        let twenty_five = self.g.k(25);
        let shift = self.g.op(Op::ISub, tu, &[twenty_five, exponent]);
        let product = self.g.op(Op::IMul, tu, &[mantissa, max]);
        let quotient = self.g.op(Op::ShiftRightLogical, tu, &[product, shift]);
        let denominator = self.g.op(Op::ShiftLeftLogical, tu, &[one, shift]);
        let mask = self.g.op(Op::ISub, tu, &[denominator, one]);
        let remainder = self.g.op(Op::BitwiseAnd, tu, &[product, mask]);
        let midpoint = self.g.op(Op::ShiftRightLogical, tu, &[denominator, one]);
        let above = self.g.op(Op::UGreaterThan, tb, &[remainder, midpoint]);
        let tie = self.g.op(Op::IEqual, tb, &[remainder, midpoint]);
        let odd = self.g.op(Op::BitwiseAnd, tu, &[quotient, one]);
        let odd = self.g.op(Op::INotEqual, tb, &[odd, zero]);
        let tie_odd = self.g.band(tie, odd);
        let up = self.g.bor(above, tie_odd);
        let up = self.g.select(up, one, zero);
        let rounded = self.g.op(Op::IAdd, tu, &[quotient, up]);
        if signed {
            let negated = self.g.op(Op::ISub, tu, &[zero, rounded]);
            self.g.select(negative, negated, rounded)
        } else {
            rounded
        }
    }

    /// Encode one component using the same descriptor formats as typed_load. Subword
    /// updates use CAS so adjacent lanes can write distinct bytes/halves of one dword.
    /// `address` is the byte offset in the buffer and its device address.
    fn typed_store(
        &mut self,
        buf: &Buf,
        address: (u32, u32),
        format: u32,
        j: u32,
        source: (u32, bool),
        active: Option<u32>,
    ) -> R<()> {
        let (value, d16) = source;
        let (off, at) = address;
        let (tu, tb, tf, t64) = (self.g.t_u32(), self.g.t_bool(), self.g.t_f32(), self.t64());
        let field = |t: &mut Self, shift: u32, mask: u32| {
            let (s, m) = (t.g.k(shift), t.g.k(mask));
            let x = t.g.op(Op::ShiftRightLogical, tu, &[format, s]);
            t.g.op(Op::BitwiseAnd, tu, &[x, m])
        };
        let count = field(self, 0, 7);
        let log2 = field(self, 3, 3);
        let numeric = field(self, 5, 7);
        let (zero, one, jj) = (self.g.k(0), self.g.k(1), self.g.k(j));
        let present = self.g.op(Op::ULessThan, tb, &[jj, count]);
        let packed_log2 = self.g.k(PACKED);
        let packed = self.g.op(Op::IEqual, tb, &[log2, packed_log2]);
        let four = self.g.k(4);
        let size = self.g.op(Op::ShiftLeftLogical, tu, &[one, log2]);
        let size = self.g.select(packed, four, size);
        let skip = self.g.op(Op::IMul, tu, &[jj, size]);
        let skip = self.g.select(packed, zero, skip);
        let skip64 = self.zext(skip);
        let from = self.add64(off, skip64);
        let size64 = self.zext(size);
        let end = self.add64(from, size64);
        let inside = self.g.op(Op::ULessThanEqual, tb, &[end, buf.size]);
        let valid = self.g.op(Op::LogicalAnd, tb, &[present, inside]);
        let valid = self.and(valid, active);
        let at = self.add64(at, skip64);
        let align = self.k64(!3);
        let aligned = self.g.op(Op::BitwiseAnd, t64, &[at, align]);
        let low = self.g.op(Op::UConvert, tu, &[at]);
        let (three, eight, all) = (self.g.k(3), self.g.k(8), self.g.k(u32::MAX));
        let byte = self.g.op(Op::BitwiseAnd, tu, &[low, three]);
        let shift = self.g.op(Op::IMul, tu, &[byte, eight]);
        let packed_shift = self.g.k(10 * j);
        let shift = self.g.select(packed, packed_shift, shift);
        let bits = self.g.op(Op::ShiftLeftLogical, tu, &[eight, log2]);
        let packed_bits = self.g.k(if j == 3 { 2 } else { 10 });
        let bits = self.g.select(packed, packed_bits, bits);
        let thirty_two = self.g.k(32);
        let unused = self.g.op(Op::ISub, tu, &[thirty_two, bits]);
        let ones = self.g.op(Op::ShiftRightLogical, tu, &[all, unused]);
        let half_max = self.g.op(Op::ShiftRightLogical, tu, &[ones, one]);
        let min = self.g.op(Op::Not, tu, &[half_max]);
        let sint = self.g.ext(tu, GL::SClamp, &[value, min, half_max]);
        let uint = self.g.ext(tu, GL::UMin, &[value, ones]);
        let half = self.g.pack_half(value);
        let (unorm, snorm) = if d16 {
            (
                self.normalized_half_store(half, ones, false),
                self.normalized_half_store(half, half_max, true),
            )
        } else {
            let f = self.g.as_f32(value);
            let (fzero, fone, flow) = (self.g.fconst(0.0), self.g.fconst(1.0), self.g.fconst(-1.0));
            // NaNs become zero before either normalized conversion.
            let nan = self.g.op(Op::IsNan, tb, &[f]);
            let f = self.g.op(Op::Select, tf, &[nan, fzero, f]);
            let u = self.g.ext(tf, GL::FClamp, &[f, fzero, fone]);
            let maxf = self.g.op(Op::ConvertUToF, tf, &[ones]);
            let u = self.g.op(Op::FMul, tf, &[u, maxf]);
            let u = self.g.ext(tf, GL::RoundEven, &[u]);
            let unorm = self.g.op(Op::ConvertFToU, tu, &[u]);
            let sn = self.g.ext(tf, GL::FClamp, &[f, flow, fone]);
            let maxf = self.g.op(Op::ConvertUToF, tf, &[half_max]);
            let sn = self.g.op(Op::FMul, tf, &[sn, maxf]);
            let sn = self.g.ext(tf, GL::RoundEven, &[sn]);
            let snorm = self.g.op(Op::ConvertFToS, tu, &[sn]);
            (unorm, snorm)
        };
        let is_half = self.g.op(Op::IEqual, tb, &[log2, one]);
        let float = self.g.select(is_half, half, value);
        let mut raw = uint;
        for (kind, v) in [(0, unorm), (1, snorm), (3, sint), (4, float)] {
            let kind = self.g.k(kind);
            let is = self.g.op(Op::IEqual, tb, &[numeric, kind]);
            raw = self.g.select(is, v, raw);
        }
        let raw = self.g.op(Op::BitwiseAnd, tu, &[raw, ones]);
        let raw = self.g.op(Op::ShiftLeftLogical, tu, &[raw, shift]);
        let mask = self.g.op(Op::ShiftLeftLogical, tu, &[ones, shift]);
        let keep = self.g.op(Op::Not, tu, &[mask]);
        self.guarded(Some(valid), |t| {
            let full = t.g.op(Op::IEqual, tb, &[bits, thirty_two]);
            t.guarded(Some(full), |t| {
                t.bda_store_u32(aligned, raw);
                Ok(())
            })?;
            let subword = t.g.bnot(full);
            t.guarded(Some(subword), |t| t.bda_store_bits(aligned, keep, raw))
        })
    }

    /// Atomically replace the selected bits of an aligned dword, with relaxed device scope.
    fn bda_store_bits(&mut self, at: u32, keep: u32, value: u32) -> R<()> {
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let ptr = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
        let ptr = self.g.op(Op::ConvertUToPtr, ptr, &[at]);
        let (scope, relaxed) = (self.g.k(1), self.g.k(0));
        let tmp = self.tmp_var();
        let old = self.g.op(Op::AtomicLoad, tu, &[ptr, scope, relaxed]);
        self.g.store(tmp, old);
        let (header, body, cont, merge) =
            (self.g.m.id(), self.g.m.id(), self.g.m.id(), self.g.m.id());
        self.g.branch(header);
        self.g.label(header);
        self.g.op0(Op::LoopMerge, &[merge, cont, 0]);
        self.g.term(Op::Branch, &[body]);
        self.g.label(body);
        let old = self.g.load(tu, tmp);
        let new = self.g.op(Op::BitwiseAnd, tu, &[old, keep]);
        let new = self.g.op(Op::BitwiseOr, tu, &[new, value]);
        let seen = self.g.op(
            Op::AtomicCompareExchange,
            tu,
            &[ptr, scope, relaxed, relaxed, new, old],
        );
        self.g.store(tmp, seen);
        let done = self.g.op(Op::IEqual, tb, &[seen, old]);
        self.g.term(Op::BranchConditional, &[done, merge, cont]);
        self.g.label(cont);
        self.g.branch(header);
        self.g.label(merge);
        Ok(())
    }

    /// Whether the dword at byte `off + 4 * k` of `buf` is inside it.
    fn in_range(&mut self, buf: &Buf, off: u32, k: u64) -> u32 {
        let tb = self.g.t_bool();
        let end = self.add_k64(off, 4 * k + 4);
        self.g.op(Op::ULessThanEqual, tb, &[end, buf.size])
    }

    /// The SMEM address operands: the immediate plus the optional SGPR offset, as a `u64`.
    fn smem_offset(&mut self, c: &Ctx<Gen>) -> u32 {
        let imm = i64::from(c.inst.instr.mem.offset) as u64;
        let mut off = self.k64(imm);
        if let Some(&s) = c.srcs.get(1).and_then(|s| s.first()) {
            let s = self.bits_of(s);
            let z = self.zext(s);
            off = self.add64(off, z);
        }
        off
    }

    // -----------------------------------------------------------------------------------
    // Instructions

    /// The memory and resource instructions this chunk translates; `None` leaves the rest to
    /// the table, which refuses them as chunk 9.
    pub(super) fn resource_exec(
        &mut self,
        c: &Ctx<Gen>,
        b: usize,
        k: usize,
    ) -> R<Option<Vec<Opd<Gen>>>> {
        match c.inst.instr.enc {
            Enc::Smem => self.smem(c, b, k),
            Enc::Mubuf | Enc::Mtbuf => self.mubuf(c),
            Enc::Mimg if c.inst.instr.name().starts_with("image_load") => self.image_load(c),
            Enc::Mimg if c.inst.instr.name().starts_with("image_store") => self.image_store(c),
            Enc::Mimg if c.inst.instr.name().starts_with("image_atomic") => self.image_atomic(c),
            Enc::Mimg => self.image_sample(c),
            Enc::Ds => self.ds(c),
            _ => Ok(None),
        }
    }

    /// `x` of `s_load_dwordx` / `s_buffer_load_dwordx`: the dwords loaded.
    fn dwords(name: &str, prefix: &str) -> Option<usize> {
        match name.strip_prefix(prefix)? {
            "" => Some(1),
            "x2" => Some(2),
            "x4" => Some(4),
            "x8" => Some(8),
            "x16" => Some(16),
            _ => None,
        }
    }

    fn smem(&mut self, c: &Ctx<Gen>, b: usize, k: usize) -> R<Option<Vec<Opd<Gen>>>> {
        let name = c.inst.instr.name();
        let buffer = name.starts_with("s_buffer_load");
        let Some(n) = Self::dwords(
            name,
            if buffer {
                "s_buffer_load_dword"
            } else {
                "s_load_dword"
            },
        ) else {
            return Ok(None);
        };
        if c.inst.dsts.len() != n {
            return bad("an SMEM load whose results do not match its width");
        }
        let tu = self.g.t_u32();
        let off = self.smem_offset(c);
        let mut out = Vec::new();
        if buffer {
            let buf = self.buffer_of(&c.inst.srcs[0], &c.srcs[0])?;
            for j in 0..n {
                let valid = self.in_range(&buf, off, j as u64);
                let a = self.add_k64(buf.base, 4 * j as u64);
                let a = self.add64(a, off);
                out.push(Opd::V(self.guarded_load(a, valid)?));
            }
            return Ok(Some(out));
        }
        if let Some(first) = self.res().analysis.spill_loads.get(&(b, k)).copied() {
            // user data past the 16 user SGPRs: the root block holds it
            let root = self.root();
            for j in 0..n as u32 {
                out.push(Opd::V(self.user_dword(root, first + j)));
            }
            return Ok(Some(out));
        }
        if let Some(t) = self.res().analysis.table_loads.get(&(b, k)).copied() {
            // the slot: the table's base plus what the program added to its low dword
            let lo = self.bits_of(c.srcs[0][0]);
            let root = self.root();
            let index = self.io().root_index(t);
            let user = self.user_dword(root, u32::from(index));
            let delta = self.g.op(Op::ISub, tu, &[lo, user]);
            let delta = self.zext(delta);
            let base = self.table_base(index);
            let from = self.add64(delta, off);
            let slot = self.add64(base, from);
            // a slot past what is imported from the table base was never written (the import
            // holds every page the title touched there): it reads as zeros, and its device
            // address may not be mapped
            let reach = self.table_reach(index);
            let reach = self.zext(reach);
            let end = self.add_k64(from, 8);
            let tb = self.g.t_bool();
            let inside = self.g.op(Op::ULessThanEqual, tb, &[end, reach]);
            // our slots hold `"nVEW"` and the registry index; any other slot (never written,
            // a null descriptor, bytes the title wrote itself) names the null view, index 0:
            // its index would be any number, and the view table and descriptor arrays are only
            // as long as the registry
            let tag = self.guarded_load(slot, inside)?;
            let at = self.add_k64(slot, 4);
            let raw = self.guarded_load(at, inside)?;
            let ours = self.g.k(crate::d3d12::descriptor::VIEW_TAG);
            let tagged = self.g.op(Op::IEqual, tb, &[tag, ours]);
            let null = self.g.k(crate::d3d12::descriptor::NULL_VIEW);
            let index = self.g.select(tagged, raw, null);
            if self.res().analysis.numeric_buffers.contains(&(b, k)) {
                return Ok(Some(self.numeric_v_sharp(index).map(Opd::V).to_vec()));
            }
            out.push(Opd::V(index));
            if self.res().analysis.numeric_loads.contains(&(b, k)) {
                if n == 8 {
                    out.extend(self.texture_words(index).map(Opd::V));
                } else {
                    let stride = self.buffer_field(index, 20, 0x3fff, 16);
                    let records = self.num_records(index);
                    let selectors = self.buffer_field(index, 28, 0xfff, 0);
                    out.extend([Opd::V(stride), Opd::V(records), Opd::V(selectors)]);
                }
            }
            while out.len() < n {
                out.push(Opd::V(self.g.k(0)));
            }
            return Ok(Some(out));
        }
        // a raw load from an address the program has: a root descriptor or computed
        let (lo, hi) = (self.bits_of(c.srcs[0][0]), self.bits_of(c.srcs[0][1]));
        let (lo, hi) = (self.zext(lo), self.zext(hi));
        let t64 = self.t64();
        let thirty_two = self.g.k(32);
        let hi = self.g.op(Op::ShiftLeftLogical, t64, &[hi, thirty_two]);
        let base = self.g.op(Op::BitwiseOr, t64, &[lo, hi]);
        let base = self.sign_extend_48(base);
        let base = self.add64(base, off);
        for j in 0..n {
            let a = self.add_k64(base, 4 * j as u64);
            out.push(Opd::V(self.bda_u32(a)));
        }
        Ok(Some(out))
    }

    /// The result `new` of a vector instruction: the old value in the lanes that are off.
    fn lane_result(&mut self, c: &Ctx<Gen>, j: usize, new: u32) -> Opd<Gen> {
        let Some(act) = c.active else {
            return Opd::V(new);
        };
        let reg = c.inst.dsts[j].0;
        let old = match c.imps.iter().find(|(r, _)| *r == reg) {
            Some((_, Opd::V(v))) => *v,
            _ => new,
        };
        Opd::V(self.g.select(act, new, old))
    }

    fn mubuf(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        // d16 counts components, while the IR counts packed VGPR dwords.
        let tail = name.strip_prefix('t').unwrap_or(name);
        let store_format = matches!(
            tail,
            "buffer_store_format_xyzw" | "buffer_store_format_d16_xyzw"
        );
        let typed = tail.strip_prefix("buffer_load_format_").and_then(|tail| {
            let tail = tail.strip_prefix("d16_").unwrap_or(tail);
            ["x", "xy", "xyz", "xyzw"].iter().position(|&x| x == tail)
        });
        let d16 = tail.contains("_format_d16_");
        // the 32-bit read-modify-write atomics with a native SPIR-V operation
        let atomic = match name {
            "buffer_atomic_add" => Some(Op::AtomicIAdd),
            "buffer_atomic_sub" => Some(Op::AtomicISub),
            "buffer_atomic_smin" => Some(Op::AtomicSMin),
            "buffer_atomic_umin" => Some(Op::AtomicUMin),
            "buffer_atomic_smax" => Some(Op::AtomicSMax),
            "buffer_atomic_umax" => Some(Op::AtomicUMax),
            "buffer_atomic_and" => Some(Op::AtomicAnd),
            "buffer_atomic_or" => Some(Op::AtomicOr),
            "buffer_atomic_xor" => Some(Op::AtomicXor),
            "buffer_atomic_cmpswap" if matches!(self.io(), StageIo::Compute(_)) => {
                Some(Op::AtomicCompareExchange)
            }
            _ => None,
        };
        let (load, n) = match name {
            _ if typed.is_some() => (true, typed.unwrap_or(0) + 1),
            _ if store_format => (false, 4),
            "buffer_load_dword" => (true, 1),
            "buffer_load_dwordx2" => (true, 2),
            "buffer_load_dwordx3" => (true, 3),
            "buffer_load_dwordx4" => (true, 4),
            _ if atomic.is_some() => (false, 1),
            "buffer_store_dword" => (false, 1),
            "buffer_store_dwordx2" => (false, 2),
            "buffer_store_dwordx3" => (false, 3),
            "buffer_store_dwordx4" => (false, 4),
            _ => return Ok(None),
        };
        let m = i.mem;
        if m.tfe {
            return refuse(&format!("{name} with tfe"));
        }
        let ns = c.srcs.len();
        let ndst = if d16 { n.div_ceil(2) } else { n };
        if ns < 2 || (load && c.inst.dsts.len() != ndst) {
            return bad("a buffer instruction whose operands do not match its width");
        }
        let buf = self.buffer_of(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?;
        let t64 = self.t64();
        // offset = soffset + inst_offset + voffset (offen) + index * stride (idxen)
        let soff = self.bits_of(c.srcs[ns - 1][0]);
        let mut off = self.zext(soff);
        off = self.add_k64(off, u64::from(m.offset as u32));
        let addr = if load { 0 } else { 1 };
        let mut at = c
            .srcs
            .get(addr)
            .filter(|_| m.offen || m.idxen)
            .map(|v| v.iter());
        if m.idxen {
            let Some(&ix) = at.as_mut().and_then(|a| a.next()) else {
                return bad("a buffer index operand is missing");
            };
            let ix = self.bits_of(ix);
            let (ix, st) = (self.zext(ix), self.zext(buf.stride));
            let scaled = self.g.op(Op::IMul, t64, &[ix, st]);
            off = self.add64(off, scaled);
        }
        if m.offen {
            let Some(&vo) = at.as_mut().and_then(|a| a.next()) else {
                return bad("a buffer offset operand is missing");
            };
            let vo = self.bits_of(vo);
            let vo = self.zext(vo);
            off = self.add64(off, vo);
        }
        let base = self.add64(buf.base, off);
        let mut out = Vec::new();
        if let Some(op) = atomic {
            let Some(&data) = c.srcs[0].first() else {
                return bad("a buffer atomic without data");
            };
            let data = self.bits_of(data);
            // RDNA2 BUFFER_ATOMIC_CMPSWAP uses VDATA = {replacement, comparison}.
            // Its result (with GLC) replaces only the first VGPR, as lowered by the IR.
            let compare = if op == Op::AtomicCompareExchange {
                if c.srcs[0].len() != 2 || c.inst.dsts.len() != usize::from(m.glc) {
                    return bad("a buffer compare-exchange with the wrong operand width");
                }
                Some(self.bits_of(c.srcs[0][1]))
            } else {
                None
            };
            let tu = self.g.t_u32();
            let tmp = self.tmp_var();
            let zero = self.g.k(0);
            self.g.store(tmp, zero);
            let valid = self.in_range(&buf, off, 0);
            let ok = self.and(valid, c.active);
            self.guarded(Some(ok), |t| {
                let pt = t.g.t_ptr(StorageClass::PhysicalStorageBuffer, tu);
                let ptr = t.g.op(Op::ConvertUToPtr, pt, &[base]);
                // Device scope, relaxed, as for image atomics. glc only controls the result.
                let (scope, sem) = (t.g.k(1), t.g.k(0));
                let old = if let Some(compare) = compare {
                    t.g.op(op, tu, &[ptr, scope, sem, sem, data, compare])
                } else {
                    t.g.op(op, tu, &[ptr, scope, sem, data])
                };
                t.g.store(tmp, old);
                Ok(())
            })?;
            if !c.inst.dsts.is_empty() {
                let old = self.g.load(tu, tmp);
                out.push(self.lane_result(c, 0, old));
            }
            return Ok(Some(out));
        }
        if typed.is_some() || store_format {
            let format = if i.enc == Enc::Mtbuf {
                // the instruction's format overrides the resource's
                let code = unified_typed(m.format);
                if code == 0 {
                    return refuse(&format!("{name} of format {}", m.format));
                }
                self.g.k(code)
            } else {
                self.resource_format(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?
            };
            if store_format {
                if c.srcs[0].len() != if d16 { 2 } else { 4 } {
                    return bad("a format store whose data does not match its width");
                }
                let selectors = if i.enc == Enc::Mtbuf {
                    self.g.k(0xfac) // MTBUF uses identity selection
                } else {
                    self.resource_selectors(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?
                };
                let data = if d16 {
                    // RDNA2 8.1.4: x,y in the first VGPR, z,w in the second.
                    // Integer formats interpret the halves as u16/i16; other formats
                    // take f16, widened exactly before the existing store conversion.
                    let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
                    let (five, seven, two, three, sixteen) = (
                        self.g.k(5),
                        self.g.k(7),
                        self.g.k(2),
                        self.g.k(3),
                        self.g.k(16),
                    );
                    let numeric = self.g.op(Op::ShiftRightLogical, tu, &[format, five]);
                    let numeric = self.g.op(Op::BitwiseAnd, tu, &[numeric, seven]);
                    let uint = self.g.op(Op::IEqual, tb, &[numeric, two]);
                    let sint = self.g.op(Op::IEqual, tb, &[numeric, three]);
                    let mask = self.g.k(0xffff);
                    [0, 1, 2, 3].map(|j| {
                        let raw = self.bits_of(c.srcs[0][j / 2]);
                        let raw = if j % 2 == 0 {
                            raw
                        } else {
                            self.g.op(Op::ShiftRightLogical, tu, &[raw, sixteen])
                        };
                        let half = self.g.op(Op::BitwiseAnd, tu, &[raw, mask]);
                        let signed = self.g.op(Op::ShiftLeftLogical, tu, &[half, sixteen]);
                        let signed = self.g.op(Op::ShiftRightArithmetic, tu, &[signed, sixteen]);
                        let float = self.g.unpack_half(half);
                        let value = self.g.select(sint, signed, float);
                        self.g.select(uint, half, value)
                    })
                } else {
                    [0, 1, 2, 3].map(|j| self.bits_of(c.srcs[0][j]))
                };
                let data = if i.enc == Enc::Mtbuf {
                    data
                } else {
                    self.typed_store_channels(data, format, selectors)
                };
                let active = if d16 {
                    // A formatted access is all-or-nothing (RDNA2 8.1.5), unlike a
                    // raw dwordxN store. Check the complete encoded element first.
                    let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
                    let (three, seven, packed, four, one) = (
                        self.g.k(3),
                        self.g.k(7),
                        self.g.k(PACKED),
                        self.g.k(4),
                        self.g.k(1),
                    );
                    let count = self.g.op(Op::BitwiseAnd, tu, &[format, seven]);
                    let log2 = self.g.op(Op::ShiftRightLogical, tu, &[format, three]);
                    let log2 = self.g.op(Op::BitwiseAnd, tu, &[log2, three]);
                    let is_packed = self.g.op(Op::IEqual, tb, &[log2, packed]);
                    let size = self.g.op(Op::ShiftLeftLogical, tu, &[one, log2]);
                    let size = self.g.op(Op::IMul, tu, &[size, count]);
                    let size = self.g.select(is_packed, four, size);
                    let size = self.zext(size);
                    let end = self.add64(off, size);
                    let valid = self.g.op(Op::ULessThanEqual, tb, &[end, buf.size]);
                    Some(self.and(valid, c.active))
                } else {
                    c.active
                };
                for (j, value) in data.into_iter().enumerate() {
                    self.typed_store(&buf, (off, base), format, j as u32, (value, d16), active)?;
                }
                return Ok(Some(out));
            }
            // Decode before swizzling: even an x-only load can select w or a constant.
            let selectors = if i.enc == Enc::Mtbuf {
                self.g.k(0xfac)
            } else {
                self.resource_selectors(&c.inst.srcs[ns - 2], &c.srcs[ns - 2])?
            };
            let mut decoded = Vec::new();
            for j in 0..4 {
                decoded.push(self.typed_load(&buf, (off, base), format, j, c.active, d16)?);
            }
            let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
            let tv = self.g.m.global(Op::TypeVector, None, &[tu, 4]);
            let vector = self.g.op(Op::CompositeConstruct, tv, &decoded);
            let (zero, one, three, four, seven) = (
                self.g.k(0),
                self.g.k(1),
                self.g.k(3),
                self.g.k(4),
                self.g.k(7),
            );
            let six = self.g.k(6);
            let numeric = self.g.op(Op::ShiftRightLogical, tu, &[format, six]);
            let integer = self.g.op(Op::IEqual, tb, &[numeric, one]);
            let float_one = self.g.k(if d16 { 0x3c00 } else { 1.0f32.to_bits() });
            let constant_one = self.g.select(integer, one, float_one);
            let mut values = Vec::new();
            for j in 0..n {
                let shift = self.g.k(3 * j as u32);
                let sel = self.g.op(Op::ShiftRightLogical, tu, &[selectors, shift]);
                let sel = self.g.op(Op::BitwiseAnd, tu, &[sel, seven]);
                let index = self.g.op(Op::BitwiseAnd, tu, &[sel, three]);
                let channel = self.g.op(Op::VectorExtractDynamic, tu, &[vector, index]);
                let is_channel = self.g.op(Op::UGreaterThanEqual, tb, &[sel, four]);
                let is_one = self.g.op(Op::IEqual, tb, &[sel, one]);
                let constant = self.g.select(is_one, constant_one, zero);
                let v = self.g.select(is_channel, channel, constant);
                values.push(v);
            }
            if d16 {
                let sixteen = self.g.k(16);
                let high_mask = self.g.k(0xffff0000);
                for (j, pair) in values.chunks(2).enumerate() {
                    let high = match pair.get(1) {
                        Some(&v) => self.g.op(Op::ShiftLeftLogical, tu, &[v, sixteen]),
                        None => {
                            // Odd component counts leave the last VGPR's upper half intact.
                            let reg = c.inst.dsts[j].0;
                            let old = c
                                .imps
                                .iter()
                                .find(|(r, _)| *r == reg)
                                .map(|(_, v)| self.bits_of(*v))
                                .unwrap_or(zero);
                            self.g.op(Op::BitwiseAnd, tu, &[old, high_mask])
                        }
                    };
                    let packed = self.g.op(Op::BitwiseOr, tu, &[pair[0], high]);
                    out.push(self.lane_result(c, j, packed));
                }
            } else {
                for (j, value) in values.into_iter().enumerate() {
                    out.push(self.lane_result(c, j, value));
                }
            }
            return Ok(Some(out));
        }
        if !load && matches!(n, 2 | 4) {
            let Some(data) = c.srcs[0].get(..n) else {
                return bad("a buffer store with too few data dwords");
            };
            let data: Vec<u32> = data.iter().map(|&d| self.bits_of(d)).collect();
            self.wide_store(&buf, (off, base), &data, c.active)?;
            return Ok(Some(out));
        }
        for j in 0..n {
            let valid = self.in_range(&buf, off, j as u64);
            let a = self.add_k64(base, 4 * j as u64);
            if load {
                let ok = self.and(valid, c.active);
                let v = self.guarded_load(a, ok)?;
                out.push(self.lane_result(c, j, v));
            } else {
                let Some(&d) = c.srcs[0].get(j) else {
                    return bad("a buffer store with too few data dwords");
                };
                let d = self.bits_of(d);
                let ok = self.and(valid, c.active);
                self.guarded(Some(ok), |t| {
                    t.bda_store_u32(a, d);
                    Ok(())
                })?;
            }
        }
        Ok(Some(out))
    }

    /// Stores `data` (2 or 4 dwords) at byte `off` of `buf` (address `base`): one vector
    /// store when the whole of it is inside the buffer at an address aligned to its size,
    /// else dword by dword, each one checked. Title memory is imported host memory, where the
    /// NVIDIA GPU measured wrote 16 aligned bytes at once tens of times faster than the same
    /// bytes in four stores (loads cost the same either way).
    fn wide_store(
        &mut self,
        buf: &Buf,
        (off, base): (u32, u32),
        data: &[u32],
        active: Option<u32>,
    ) -> R<()> {
        let n = data.len() as u32;
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let last = self.in_range(buf, off, u64::from(n - 1));
        let low = self.g.op(Op::UConvert, tu, &[base]);
        let (mask, zero) = (self.g.k(4 * n - 1), self.g.k(0));
        let low = self.g.op(Op::BitwiseAnd, tu, &[low, mask]);
        let aligned = self.g.op(Op::IEqual, tb, &[low, zero]);
        let whole = self.and(last, Some(aligned));
        let whole = self.and(whole, active);
        let (wide, narrow, merge) = (self.g.m.id(), self.g.m.id(), self.g.m.id());
        self.g.op0(Op::SelectionMerge, &[merge, 0]);
        self.g.term(Op::BranchConditional, &[whole, wide, narrow]);
        self.g.label(wide);
        let tv = self.g.m.global(Op::TypeVector, None, &[tu, n]);
        let p = self.g.t_ptr(StorageClass::PhysicalStorageBuffer, tv);
        let ptr = self.g.op(Op::ConvertUToPtr, p, &[base]);
        let v = self.g.op(Op::CompositeConstruct, tv, data);
        // MemoryAccess Aligned
        self.g.op0(Op::Store, &[ptr, v, 2, 4 * n]);
        self.g.branch(merge);
        self.g.label(narrow);
        for (j, &d) in data.iter().enumerate() {
            let valid = self.in_range(buf, off, j as u64);
            let ok = self.and(valid, active);
            let a = self.add_k64(base, 4 * j as u64);
            self.guarded(Some(ok), |t| {
                t.bda_store_u32(a, d);
                Ok(())
            })?;
        }
        self.g.branch(merge);
        self.g.label(merge);
        Ok(())
    }

    // -----------------------------------------------------------------------------------
    // Images

    /// The `Dim` and arrayed flag of a MIMG dimension, and its coordinate count.
    fn image_dim(dim: u8) -> Option<(u32, u32, u32)> {
        // (SPIR-V Dim, arrayed, coordinates the address holds)
        match dim {
            0 => Some((0, 0, 1)),
            1 => Some((1, 0, 2)),
            2 => Some((2, 0, 3)),
            3 => Some((3, 0, 3)),
            5 => Some((1, 1, 3)),
            _ => None,
        }
    }

    /// The array of sampled images of this dimension (set 0, binding 0).
    fn texture_array(&mut self, dim: u8) -> (u32, u32) {
        if let Some(&t) = self.res().textures.get(&dim) {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        self.g.m.capability(Capability::RuntimeDescriptorArray);
        self.g
            .m
            .capability(Capability::SampledImageArrayNonUniformIndexing);
        self.g.m.capability(Capability::ShaderNonUniform);
        if d == 0 {
            self.g.m.capability(Capability::Sampled1D);
        }
        let tf = self.g.t_f32();
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[tf, d, 0, arrayed, 0, 1, 0]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g.m.decorate(var, Decoration::Binding, &[BIND_SAMPLED]);
        self.g.m.name(var, &format!("textures_dim{dim}"));
        self.res().textures.insert(dim, (var, img));
        (var, img)
    }

    fn t_sampler(&mut self) -> u32 {
        self.g.m.global(Op::TypeSampler, None, &[])
    }

    /// The array of samplers (set 0, binding 2), or (`cmp`) of their comparison variants
    /// (binding 4): a depth compare through a plain sampler is undefined.
    fn sampler_array(&mut self, cmp: bool) -> u32 {
        let have = if cmp {
            self.res().sampler_cmp_array
        } else {
            self.res().sampler_array
        };
        if let Some(v) = have {
            return v;
        }
        self.g.m.capability(Capability::RuntimeDescriptorArray);
        self.g
            .m
            .capability(Capability::SampledImageArrayNonUniformIndexing);
        self.g.m.capability(Capability::ShaderNonUniform);
        let s = self.t_sampler();
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[s]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g.m.decorate(
            var,
            Decoration::Binding,
            &[if cmp {
                BIND_SAMPLERS_CMP
            } else {
                BIND_SAMPLERS
            }],
        );
        self.g
            .m
            .name(var, if cmp { "samplers_cmp" } else { "samplers" });
        if cmp {
            self.res().sampler_cmp_array = Some(var);
        } else {
            self.res().sampler_array = Some(var);
        }
        var
    }

    /// The variable of static sampler `k` (set 1, binding k).
    fn static_sampler(&mut self, desc: SamplerDesc) -> u32 {
        let k = match self.res().samplers.iter().position(|d| *d == desc) {
            Some(k) => k,
            None => {
                self.res().samplers.push(desc);
                self.res().samplers.len() - 1
            }
        };
        if let Some(&v) = self.res().static_vars.get(k) {
            return v;
        }
        let s = self.t_sampler();
        let var = self.global(StorageClass::UniformConstant, s);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_STATIC]);
        self.g.m.decorate(var, Decoration::Binding, &[k as u32]);
        self.g.m.name(var, &format!("static_sampler{k}"));
        self.res().static_vars.push(var);
        var
    }

    fn non_uniform(&mut self, id: u32) -> u32 {
        self.g.m.decorate(id, Decoration::NonUniform, &[]);
        id
    }

    /// Element `index` of a descriptor array, loaded.
    fn array_element(&mut self, var: u32, elem: u32, index: u32) -> u32 {
        let p = self.g.t_ptr(StorageClass::UniformConstant, elem);
        let a = self.g.op(Op::AccessChain, p, &[var, index]);
        self.non_uniform(a);
        let v = self.g.load(elem, a);
        self.non_uniform(v)
    }

    /// The direction a cube face coordinate triple `(s, t, face)` stands for: the hardware's
    /// face coordinates are `sc / |ma| / 2 + 1.5` and `tc / |ma| / 2 + 1.5`, so the face
    /// plane coordinates in [-1, 1] are `2 * (x - 1.5)`; the face order is +X, -X, +Y, -Y,
    /// +Z, -Z with the usual `sc`, `tc` and `ma` of each.
    fn cube_direction(&mut self, s: u32, t: u32, face: u32) -> u32 {
        let (tf, tb) = (self.g.t_f32(), self.g.t_bool());
        let (c15, c2) = (self.g.fconst(1.5), self.g.fconst(2.0));
        let one = self.g.fconst(1.0);
        let plane = |t: &mut Self, x: u32| {
            let d = t.g.op(Op::FSub, tf, &[x, c15]);
            t.g.op(Op::FMul, tf, &[d, c2])
        };
        let (a, b) = (plane(self, s), plane(self, t));
        let (na, nb) = (
            self.g.op(Op::FNegate, tf, &[a]),
            self.g.op(Op::FNegate, tf, &[b]),
        );
        let mone = self.g.op(Op::FNegate, tf, &[one]);
        let tu = self.g.t_u32();
        let fi = self.g.op(Op::ConvertFToU, tu, &[face]);
        let pick = |t: &mut Self, vals: [u32; 6]| {
            let mut r = vals[5];
            for f in (0..5).rev() {
                let k = t.g.k(f as u32);
                let is = t.g.op(Op::IEqual, tb, &[fi, k]);
                r = t.g.op(Op::Select, tf, &[is, vals[f], r]);
            }
            r
        };
        // (x, y, z) of each face with |major| = 1 (sc: +X -z, -X +z, +Y +x, -Y +x, +Z +x, -Z -x;
        // tc: +X -y, -X -y, +Y +z, -Y -z, +Z -y, -Z -y)
        let x = pick(self, [one, mone, a, a, a, na]);
        let y = pick(self, [nb, nb, one, mone, nb, nb]);
        let z = pick(self, [na, a, b, nb, one, mone]);
        let v3 = self.g.m.global(Op::TypeVector, None, &[tf, 3]);
        self.g.op(Op::CompositeConstruct, v3, &[x, y, z])
    }

    /// Component `k` of a group of float address components starting at dword `at`: a dword
    /// each, or with `a16` two f16 per dword, the first in the low half.
    fn address_f32(&mut self, addr: &[Opd<Gen>], a16: bool, at: usize, k: usize) -> u32 {
        let tf = self.g.t_f32();
        if !a16 {
            let bits = self.bits_of(addr[at + k]);
            return self.g.as_f32(bits);
        }
        let w = self.bits_of(addr[at + k / 2]);
        let v2 = self.g.m.global(Op::TypeVector, None, &[tf, 2]);
        let pair = self.g.ext(v2, GL::UnpackHalf2x16, &[w]);
        self.g.op(Op::CompositeExtract, tf, &[pair, (k % 2) as u32])
    }

    /// The results of an image read in its destination dwords: one per channel, or with `d16`
    /// two f16 per dword, the first in the low half (the high half of an odd last dword 0).
    fn image_results(
        &mut self,
        c: &Ctx<Gen>,
        vals: Vec<u32>,
        d16: bool,
        what: &str,
    ) -> R<Vec<Opd<Gen>>> {
        let ndst = if d16 {
            vals.len().div_ceil(2)
        } else {
            vals.len()
        };
        if ndst != c.inst.dsts.len() {
            return bad(&format!("{what} whose results do not match its dmask"));
        }
        let mut out = Vec::new();
        if d16 {
            let (tf, tu) = (self.g.t_f32(), self.g.t_u32());
            let v2 = self.g.m.global(Op::TypeVector, None, &[tf, 2]);
            let zero = self.g.fconst(0.0);
            for (j, pair) in vals.chunks(2).enumerate() {
                let hi = pair.get(1).copied().unwrap_or(zero);
                let v = self.g.op(Op::CompositeConstruct, v2, &[pair[0], hi]);
                let packed = self.g.ext(tu, GL::PackHalf2x16, &[v]);
                out.push(self.lane_result(c, j, packed));
            }
        } else {
            for (j, x) in vals.into_iter().enumerate() {
                let bits = self.g.as_bits(x);
                out.push(self.lane_result(c, j, bits));
            }
        }
        Ok(out)
    }

    fn image_sample(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let (explicit, zero_lod) = match name {
            "image_sample" | "image_sample_b" => (false, false),
            "image_sample_l" => (true, false),
            "image_sample_lz" => (true, true),
            // depth compare at level 0
            "image_sample_c_lz" => (true, true),
            // base level, whatever the stage: nothing to derive
            "image_gather4_lz" | "image_gather4_lz_o" => (true, true),
            // an explicit level, which a Vulkan gather does not take: four texel fetches
            "image_gather4_l" | "image_gather4_l_o" => (true, false),
            // explicit gradients, no level
            "image_sample_d" => (true, false),
            // the level an implicit sample would take
            "image_get_lod" => (false, false),
            _ => return Ok(None),
        };
        let grad = name == "image_sample_d";
        let bias = name == "image_sample_b";
        let fetch4 = matches!(name, "image_gather4_l" | "image_gather4_l_o");
        let gather = fetch4 || matches!(name, "image_gather4_lz" | "image_gather4_lz_o");
        let offset = matches!(name, "image_gather4_lz_o" | "image_gather4_l_o");
        let cmp = name == "image_sample_c_lz";
        let query = name == "image_get_lod";
        let m = i.img;
        if m.tfe || m.lwe || m.unorm {
            return refuse(&format!("{name} with tfe, lwe or unorm"));
        }
        let Some((_, _, ncoord)) = Self::image_dim(m.dim) else {
            return refuse(&format!("{name} on dimension {}", m.dim));
        };
        let ncoord = ncoord as usize;
        // a gather reads the four texels of a 2D footprint: not on a 1D or 3D image; SPIR-V has
        // no depth compare on a 3D image
        if (gather && !matches!(m.dim, 1 | 3 | 5)) || (cmp && m.dim == 2) {
            return refuse(&format!("{name} on dimension {}", m.dim));
        }
        if (offset || fetch4) && m.dim == 3 {
            return refuse(&format!("{name} on dimension {}", m.dim));
        }
        let ns = c.srcs.len();
        if ns < 3 || c.srcs[ns - 2].len() < 8 || c.srcs[ns - 1].len() < 4 {
            return bad("an image sample whose operands do not match its form");
        }
        let nlod = usize::from(name == "image_sample_l" || fetch4);
        // the gradients: dx then dy, one component per dimension of the footprint
        let ngrad = match (grad, m.dim) {
            (false, _) => 0,
            (true, 0) => 1,
            (true, 1 | 5) => 2,
            (true, 2) => 3,
            // a cube's gradients are in face space, which is not decoded
            (true, d) => return refuse(&format!("{name} on dimension {d}")),
        };
        // the address: the compare value, the gradients dx then dy, the coordinates and the
        // level, a dword each; with a16 the coordinates and the level are f16 pairs, the
        // compare value and the gradients keep their dwords (16-bit gradients are the `_g16`
        // opcodes; llvm-mc takes 5 dwords for a 2D `image_sample_d ... a16`)
        let extra = usize::from(cmp);
        // RDNA2 8.2.5: offset, bias, comparison, gradients, then the coordinate body.
        // Bias remains a full f32 dword even when a16 packs the coordinates.
        let at_coord = usize::from(offset) + usize::from(bias) + extra + 2 * ngrad;
        let ncl = ncoord + nlod;
        let addr = &c.srcs[ns - 3];
        if addr.len() != at_coord + if m.a16 { ncl.div_ceil(2) } else { ncl } {
            return refuse(&format!("{name} with an address of {} dwords", addr.len()));
        }
        let texel_offset = if offset && !fetch4 {
            let Some(word) = self.image_constant(c.inst.srcs[ns - 3][0], c.inst, 0) else {
                return refuse(&format!("{name} with a nonconstant texel offset"));
            };
            // RDNA packs signed six-bit offsets in successive bytes. ConstOffset needs
            // no optional gather feature; keep to Vulkan's portable [-8, 7] range.
            let xy = [0, 8].map(|shift| ((word << (26 - shift)) as i32) >> 26);
            if xy.iter().any(|&x| !(-8..=7).contains(&x)) {
                return refuse(&format!("{name} with a texel offset outside -8..7"));
            }
            let ti = self.g.m.global(Op::TypeInt, None, &[32, 1]);
            let v2 = self.g.m.global(Op::TypeVector, None, &[ti, 2]);
            let ks = xy.map(|x| self.g.m.global(Op::Constant, Some(ti), &[x as u32]));
            Some(self.g.m.global(Op::ConstantComposite, Some(v2), &ks))
        } else {
            None
        };
        let is_vertex = matches!(self.io(), StageIo::Vertex(_));
        if is_vertex && !explicit {
            return refuse("image_sample in a vertex stage");
        }
        if !explicit {
            match self.io() {
                StageIo::Compute(cs) => {
                    // Console compute quads are lanes 4k..4k+3; console lanes here are
                    // LocalInvocationIndex modulo wave size. QuadsKHR instead groups x/y
                    // coordinates, which disagrees for most workgroup shapes.
                    if !cs.group.iter().product::<u32>().is_multiple_of(4) {
                        return refuse(&format!("{name} with implicit compute derivatives requires a workgroup size divisible by four"));
                    }
                    let Some(extension) = self.host.compute_derivatives else {
                        return refuse(&format!("{name} with implicit compute derivatives requires KHR/NV computeDerivativeGroupLinear"));
                    };
                    // A surviving lane branch may have returned or bypassed the definitions
                    // used by another member of this quad. Do not invent helper invocations.
                    if c.active.is_some() || self.s.branches.iter().flatten().any(|b| !matches!(b, BranchKind::Uniform)) {
                        return refuse(&format!("{name} with implicit compute derivatives: complete lane quads are not proven under EXEC or lane branches"));
                    }
                    self.g.m.extension(extension.spirv_extension());
                    self.g.m.capability(Capability::ComputeDerivativeGroupLinearKHR);
                    self.res().compute_derivatives = true;
                }
                StageIo::Mesh(_) => return refuse(&format!("{name} with implicit mesh derivatives: console lane quad mapping and mesh derivative support are not proven")),
                _ => {}
            }
        }
        let chans: Vec<u32> = (0..4).filter(|ch| m.dmask >> ch & 1 != 0).collect();
        if gather {
            // one channel, four texels
            if chans.len() != 1 {
                return refuse(&format!("{name} with dmask {:#x}", m.dmask));
            }
        } else if cmp && m.dmask != 1 {
            // the comparison result is one value, in the first channel
            return refuse(&format!("{name} with dmask {:#x}", m.dmask));
        }
        // the resource: only a table slot has an image we can name
        let rsrc = &c.inst.srcs[ns - 2];
        let loaded = |t: &mut Self, s: Option<&Src>| matches!(s, Some(Src::Val(v)) if t.res().analysis.loaded.contains(v));
        if !loaded(self, rsrc.first()) {
            return refuse("an image that is not loaded from a table");
        }
        let (tex, img) = self.texture_array(m.dim);
        let index = self.bits_of(c.srcs[ns - 2][0]);
        self.non_uniform(index);
        let image = self.array_element(tex, img, index);
        // the sampler: loaded from a table, or four constant words (a comparison sampler for a
        // depth compare)
        let samp = &c.inst.srcs[ns - 1];
        // the address modes (2 edge, 6 border) and the border colour of a gather with a level
        let mut edge = ([2u8; 2], 0u8);
        let ts = self.t_sampler();
        let sampler = if loaded(self, samp.first()) {
            let arr = self.sampler_array(cmp);
            let si = self.bits_of(c.srcs[ns - 1][0]);
            self.non_uniform(si);
            self.array_element(arr, ts, si)
        } else if let [Src::Const(a), Src::Const(b), Src::Const(c2), Src::Const(d)] = &samp[..4] {
            let mut desc = SamplerDesc::from_words([*a, *b, *c2, *d]);
            // the texel fetches of a gather with a level scale normalized coordinates and
            // clamp to the edge or to the border (a depth pyramid's out-of-range texels); a
            // table S# is not known here and stays accepted, assumed to clamp to the edge
            if fetch4 {
                let modes = [desc.address[0], desc.address[1]];
                if modes.iter().any(|m| !matches!(m, 2 | 6))
                    || a >> 15 & 1 != 0
                    || (modes.contains(&6) && desc.border == 3)
                {
                    return refuse(&format!(
                        "{name} with a constant sampler that does not clamp to the edge or the \
                         border or reads unnormalized coordinates"
                    ));
                }
                edge = (modes, desc.border);
            }
            desc.depth = cmp;
            let var = self.static_sampler(desc);
            self.g.load(ts, var)
        } else {
            return refuse("a sampler that is neither constant nor loaded from a table");
        };
        let tsi = self.g.m.global(Op::TypeSampledImage, None, &[img]);
        let si = self.g.op(Op::SampledImage, tsi, &[image, sampler]);
        self.non_uniform(si);
        // the coordinates
        let tf = self.g.t_f32();
        let mut cs = Vec::new();
        for k in 0..ncoord {
            cs.push(self.address_f32(addr, m.a16, at_coord, k));
        }
        // the level of an array's image takes no layer
        if query && m.dim == 5 {
            cs.pop();
        }
        let coord = if m.dim == 3 {
            self.cube_direction(cs[0], cs[1], cs[2])
        } else if cs.len() == 1 {
            cs[0]
        } else {
            let tv = self
                .g
                .m
                .global(Op::TypeVector, None, &[tf, cs.len() as u32]);
            self.g.op(Op::CompositeConstruct, tv, &cs)
        };
        let v4 = self.vec4(Class::Float);
        let res = if query {
            // x the level the sampler's clamps give, y the unclamped one (as D3D's
            // CalculateLevelOfDetail and ...Unclamped); z and w read 0
            self.g.m.capability(Capability::ImageQuery);
            let v2 = self.g.m.global(Op::TypeVector, None, &[tf, 2]);
            let q = self.g.op(Op::ImageQueryLod, v2, &[si, coord]);
            let x = self.g.op(Op::CompositeExtract, tf, &[q, 0]);
            let y = self.g.op(Op::CompositeExtract, tf, &[q, 1]);
            let zero = self.g.fconst(0.0);
            self.g.op(Op::CompositeConstruct, v4, &[x, y, zero, zero])
        } else if fetch4 {
            let lod = self.address_f32(addr, m.a16, at_coord, ncoord);
            let word = offset.then(|| self.bits_of(addr[0]));
            self.gather_at_level(image, &cs, lod, word, chans[0], edge)
        } else if gather {
            let comp = self.g.k(chans[0]);
            match texel_offset {
                Some(off) => self.g.op(Op::ImageGather, v4, &[si, coord, comp, 8, off]),
                None => self.g.op(Op::ImageGather, v4, &[si, coord, comp]),
            }
        } else if cmp {
            let bits = self.bits_of(addr[0]);
            let dref = self.g.as_f32(bits);
            let lod = self.g.fconst(0.0);
            // ImageOperands Lod; the result is the comparison's, one value
            self.g.op(
                Op::ImageSampleDrefExplicitLod,
                tf,
                &[si, coord, dref, 2, lod],
            )
        } else if !explicit {
            if bias {
                let bits = self.bits_of(addr[usize::from(offset)]);
                let bias = self.g.as_f32(bits);
                // ImageOperands Bias: preserve implicit derivatives and sampler clamps.
                self.g
                    .op(Op::ImageSampleImplicitLod, v4, &[si, coord, 1, bias])
            } else {
                self.g.op(Op::ImageSampleImplicitLod, v4, &[si, coord])
            }
        } else if grad {
            let mut d = [0; 2];
            for (j, v) in d.iter_mut().enumerate() {
                let mut comps = Vec::new();
                for k in 0..ngrad {
                    comps.push(self.address_f32(addr, false, extra + j * ngrad, k));
                }
                *v = if ngrad == 1 {
                    comps[0]
                } else {
                    let tv = self.g.m.global(Op::TypeVector, None, &[tf, ngrad as u32]);
                    self.g.op(Op::CompositeConstruct, tv, &comps)
                };
            }
            // ImageOperands Grad
            self.g
                .op(Op::ImageSampleExplicitLod, v4, &[si, coord, 4, d[0], d[1]])
        } else {
            let lod = if zero_lod {
                self.g.fconst(0.0)
            } else {
                self.address_f32(addr, m.a16, at_coord, ncoord)
            };
            // ImageOperands Lod
            self.g
                .op(Op::ImageSampleExplicitLod, v4, &[si, coord, 2, lod])
        };
        // a gather returns all four texels, the sample the channels of dmask
        let vals: Vec<u32> = if cmp {
            vec![res]
        } else {
            let picked: Vec<u32> = if gather { (0..4).collect() } else { chans };
            picked
                .into_iter()
                .map(|ch| self.g.op(Op::CompositeExtract, tf, &[res, ch]))
                .collect()
        };
        let what = if gather {
            "an image gather"
        } else {
            "an image sample"
        };
        Ok(Some(self.image_results(c, vals, m.d16, what)?))
    }

    /// `image_gather4_l` and `_l_o`: channel `chan` of the four texels around `coords` (u, v
    /// and, on an array, the layer) at level `lod`, in a gather's order. Vulkan has no gather
    /// with a level (NVIDIA lacks the AMD extension), so the texels are fetched.
    ///
    /// shortcuts: the level is the nearest one the image has; coordinates are normalized and
    /// clamp to the edge, and the sampler's level clamps are not applied. A constant S# that
    /// wraps, mirrors or reads unnormalized coordinates is refused; a table S# is not known
    /// at translation and is assumed to clamp.
    fn gather_at_level(
        &mut self,
        image: u32,
        coords: &[u32],
        lod: u32,
        offset: Option<u32>,
        chan: u32,
        (modes, border): ([u8; 2], u8),
    ) -> u32 {
        self.g.m.capability(Capability::ImageQuery);
        let tf = self.g.t_f32();
        let ti = self.g.m.global(Op::TypeInt, None, &[32, 1]);
        let n = coords.len() as u32;
        let tiv = self.g.m.global(Op::TypeVector, None, &[ti, n]);
        let v4 = self.vec4(Class::Float);
        let [zero, one] = [0u32, 1].map(|k| self.g.m.global(Op::Constant, Some(ti), &[k]));
        let half = self.g.fconst(0.5);
        let fzero = self.g.fconst(0.0);
        let levels = self.g.op(Op::ImageQueryLevels, ti, &[image]);
        let last = self.g.op(Op::ISub, ti, &[levels, one]);
        let flast = self.g.op(Op::ConvertSToF, tf, &[last]);
        let near = self.g.op(Op::FAdd, tf, &[lod, half]);
        let near = self.g.ext(tf, GL::Floor, &[near]);
        let near = self.g.ext(tf, GL::FClamp, &[near, fzero, flast]);
        let level = self.g.op(Op::ConvertFToS, ti, &[near]);
        let size = self.g.op(Op::ImageQuerySizeLod, tiv, &[image, level]);
        let size: Vec<u32> = (0..n)
            .map(|k| self.g.op(Op::CompositeExtract, ti, &[size, k]))
            .collect();
        // the texel offset: signed six-bit fields in the successive bytes of its dword
        let offset: Option<[u32; 2]> = offset.map(|word| {
            let six = self.g.k(6);
            [0, 8].map(|at| {
                let at = self.g.k(at);
                let tu = self.g.t_u32();
                let v = self.g.op(Op::BitFieldSExtract, tu, &[word, at, six]);
                self.g.op(Op::Bitcast, ti, &[v])
            })
        });
        // the lower texel of the footprint per axis; the layer is the nearest one
        let base: Vec<u32> = (0..coords.len())
            .map(|k| {
                let p = if k < 2 {
                    let s = self.g.op(Op::ConvertSToF, tf, &[size[k]]);
                    let p = self.g.op(Op::FMul, tf, &[coords[k], s]);
                    self.g.op(Op::FSub, tf, &[p, half])
                } else {
                    self.g.op(Op::FAdd, tf, &[coords[k], half])
                };
                let p = self.g.ext(tf, GL::Floor, &[p]);
                let x = self.g.op(Op::ConvertFToS, ti, &[p]);
                match offset {
                    Some(o) if k < 2 => self.g.op(Op::IAdd, ti, &[x, o[k]]),
                    _ => x,
                }
            })
            .collect();
        let texels: Vec<u32> = [[0, 1], [1, 1], [1, 0], [0, 0]]
            .iter()
            .map(|step| {
                let mut inside: Option<u32> = None;
                let at: Vec<u32> = (0..coords.len())
                    .map(|k| {
                        let x = if k < 2 && step[k] == 1 {
                            self.g.op(Op::IAdd, ti, &[base[k], one])
                        } else {
                            base[k]
                        };
                        let max = self.g.op(Op::ISub, ti, &[size[k], one]);
                        if k < 2 && modes[k] == 6 {
                            // a texel outside the level reads the border colour
                            let tb = self.g.t_bool();
                            let low = self.g.op(Op::SGreaterThanEqual, tb, &[x, zero]);
                            let high = self.g.op(Op::SLessThanEqual, tb, &[x, max]);
                            let ok = self.g.op(Op::LogicalAnd, tb, &[low, high]);
                            inside = Some(match inside {
                                Some(i) => self.g.op(Op::LogicalAnd, tb, &[i, ok]),
                                None => ok,
                            });
                        }
                        self.g.ext(ti, GL::SClamp, &[x, zero, max])
                    })
                    .collect();
                let at = self.g.op(Op::CompositeConstruct, tiv, &at);
                // ImageOperands Lod
                let t = self.g.op(Op::ImageFetch, v4, &[image, at, 2, level]);
                let v = self.g.op(Op::CompositeExtract, tf, &[t, chan]);
                match inside {
                    Some(ok) => {
                        // transparent black, opaque black (alpha 1) or opaque white
                        let b = match (border, chan) {
                            (0, _) | (1, 0..=2) => 0.0,
                            _ => 1.0,
                        };
                        let b = self.g.fconst(b);
                        self.g.op(Op::Select, tf, &[ok, v, b])
                    }
                    None => v,
                }
            })
            .collect();
        self.g.op(Op::CompositeConstruct, v4, &texels)
    }

    /// A constant address word, including a VGPR copy that the sampling lanes all wrote.
    /// A predicated move can keep an old value: only use it when its EXEC is the sample's,
    /// or the structurer proved its write active on every path through the definition.
    fn image_constant(&self, s: Src, sample: &Inst, depth: u32) -> Option<u32> {
        if let Src::Const(k) = s {
            return Some(k);
        }
        let Src::Val(v) = s else { return None };
        if depth >= 24 {
            return None;
        }
        let ValDef::Inst { block, index } = self.f.vals[v.0 as usize].def else {
            return None;
        };
        let i = &self.f.blocks[block].insts[index];
        if i.instr.name() != "v_mov_b32" || i.instr.dpp.is_some() || i.instr.sdwa.is_some() {
            return None;
        }
        let exec = |i: &Inst| {
            i.imps
                .iter()
                .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
                .copied()
                .collect::<Vec<_>>()
        };
        if self.s.guards[block][index] != Guard::Proved && exec(i) != exec(sample) {
            return None;
        }
        self.image_constant(*i.srcs.first()?.first()?, sample, depth + 1)
    }

    // -----------------------------------------------------------------------------------
    // Image loads and stores (chunk 10c)

    /// The array of storage images of this dimension (set 0, binding 1): the sampled type
    /// `f32`, no format (`StorageImageReadWithoutFormat` / `WriteWithoutFormat`).
    fn storage_array(&mut self, dim: u8) -> (u32, u32) {
        if let Some(&t) = self.res().images.get(&dim) {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        for cap in [
            Capability::RuntimeDescriptorArray,
            Capability::StorageImageArrayNonUniformIndexing,
            Capability::ShaderNonUniform,
            Capability::StorageImageReadWithoutFormat,
            Capability::StorageImageWriteWithoutFormat,
        ] {
            self.g.m.capability(cap);
        }
        if d == 0 {
            self.g.m.capability(Capability::Image1D);
        }
        let tf = self.g.t_f32();
        // sampled 2 (storage), format Unknown
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[tf, d, 0, arrayed, 0, 2, 0]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g.m.decorate(var, Decoration::Binding, &[BIND_STORAGE]);
        self.g.m.name(var, &format!("images_dim{dim}"));
        self.res().images.insert(dim, (var, img));
        (var, img)
    }

    /// `image_load*` / `image_store*` on a table slot: an SRV is fetched (`OpImageFetch`) and a
    /// UAV read (`OpImageRead`) or written (`OpImageWrite`), by the registry index in the slot.
    fn image_ls(&mut self, c: &Ctx<Gen>, store: bool) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let mip = name.ends_with("_mip");
        let base = if store { "image_store" } else { "image_load" };
        if name.strip_suffix("_mip").unwrap_or(name) != base {
            return Ok(None);
        }
        let m = i.img;
        // d16 loads pack the channels as half pairs; a d16 store and the status dword of tfe
        // and lwe are not translated
        if (m.d16 && store) || m.tfe || m.lwe {
            return refuse(&format!("{name} with d16, tfe or lwe"));
        }
        let dim = match m.dim {
            0 | 1 | 2 | 5 => m.dim,
            d => return refuse(&format!("{name} on dimension {d}")),
        };
        let (_, _, ncoord) = Self::image_dim(dim).expect("a dimension that was checked");
        if store && m.dmask != 0xf {
            return refuse(&format!("{name} with dmask {:#x}", m.dmask));
        }
        let ns = c.srcs.len();
        let need = if store { 3 } else { 2 };
        if ns != need || c.srcs[ns - 1].len() < 8 {
            return bad("an image load or store whose operands do not match its form");
        }
        let addr = &c.srcs[ns - 2];
        let ncomp = ncoord as usize + usize::from(mip);
        let words = if m.a16 { ncomp.div_ceil(2) } else { ncomp };
        if addr.len() != words {
            return refuse(&format!("{name} with an address of {} dwords", addr.len()));
        }
        // the slot's kind: the used-resource row at the offset the descriptor was loaded from
        let rsrc = &c.inst.srcs[ns - 1];
        let first = match rsrc.first() {
            Some(Src::Val(v)) => Some(*v),
            _ => None,
        };
        let origin = first.and_then(|v| self.res().analysis.origin.get(&v).copied());
        let loaded = first.is_some_and(|v| self.res().analysis.loaded.contains(&v));
        if origin.is_none() && !loaded {
            return refuse("an image that is not loaded from a table slot at a constant offset");
        }
        // Only compute and mesh programs carry used-resource rows. A load in a vertex or pixel
        // program is taken as a read of an SRV (a typed texture fetch) [unverified: a UAV
        // load in a graphics stage would be read through the wrong binding].
        let kind = match origin {
            Some((sgpr, offset)) => self.io().descriptor_kind(sgpr, offset).or_else(|| {
                let graphics = matches!(self.io(), StageIo::Vertex(_) | StageIo::Pixel(_));
                (!store && graphics).then_some(0)
            }),
            // a slot the program indexes at run time: a read is an SRV's when no row of the
            // program is a UAV (the rows do not say which slot is which)
            None => {
                let graphics = matches!(self.io(), StageIo::Vertex(_) | StageIo::Pixel(_));
                // a graphics stage has no rows to say the slot is an SRV: with an image write in
                // the program it may be the UAV that is written, which a fetch would misread
                (!store
                    && !self.io().has_uav_rows()
                    && !(graphics && self.res().analysis.image_writes))
                    .then_some(0)
            }
        };
        // A storage view exposes just one mip. Until explicit mip access on that binding
        // is implemented, a run-time tag cannot make an ambiguous *_mip access safe.
        if kind.is_none() && mip {
            let slot = match origin {
                Some((sgpr, offset)) => format!("table s{sgpr}+{offset:#x}"),
                None => "a dynamic or merged table slot".into(),
            };
            return refuse(&format!("an image whose table slot no used-resource row names: {name} at +{:#x}, {slot}; SRV/UAV kind is unproved", c.inst.instr.at));
        }
        if let Some(kind) = kind {
            if (store && kind != 3) || !matches!(kind, 0 | 3) {
                return refuse(&format!("{name} on a resource of kind {kind}"));
            }
        }
        if kind == Some(3) && mip {
            return refuse(&format!("{name} on a UAV"));
        }
        // the coordinates (and the mip level)
        let tu = self.g.t_u32();
        let mut comps = Vec::new();
        for k in 0..ncomp {
            let w = self.bits_of(addr[if m.a16 { k / 2 } else { k }]);
            comps.push(if m.a16 {
                let sh = self.g.k(16 * (k as u32 % 2));
                let x = self.g.op(Op::ShiftRightLogical, tu, &[w, sh]);
                let mask = self.g.k(0xffff);
                self.g.op(Op::BitwiseAnd, tu, &[x, mask])
            } else {
                w
            });
        }
        let coord = if ncoord == 1 {
            comps[0]
        } else {
            let tv = self.g.m.global(Op::TypeVector, None, &[tu, ncoord]);
            self.g
                .op(Op::CompositeConstruct, tv, &comps[..ncoord as usize])
        };
        let index = self.bits_of(c.srcs[ns - 1][0]);
        self.non_uniform(index);
        let tf = self.g.t_f32();
        let v4 = self.vec4(Class::Float);
        // Unknown/merged slots use replay's explicit image tag, never the absence of a
        // used-resource row. Do not dereference an inactive lane's descriptor index.
        let runtime_kind = if kind.is_none() {
            let rec = self.record(index);
            Some(match c.active {
                Some(active) => self.guarded_load(rec, active)?,
                None => self.bda_u32(rec),
            })
        } else {
            None
        };
        if store {
            if c.srcs[0].len() != 4 {
                return bad("an image store whose data is not four dwords");
            }
            let mut chans = Vec::new();
            for &d in &c.srcs[0] {
                let bits = self.bits_of(d);
                chans.push(self.g.as_f32(bits));
            }
            let texel = self.g.op(Op::CompositeConstruct, v4, &chans);
            let active = if let Some(tag) = runtime_kind {
                let tb = self.g.t_bool();
                let three = self.g.k(3);
                let storage = self.g.op(Op::IEqual, tb, &[tag, three]);
                Some(self.and(storage, c.active))
            } else {
                c.active
            };
            self.guarded(active, |t| {
                let (var, img) = t.storage_array(dim);
                let image = t.array_element(var, img, index);
                t.g.op0(Op::ImageWrite, &[image, coord, texel]);
                Ok(())
            })?;
            return Ok(Some(Vec::new()));
        }
        let lod = if mip {
            comps[ncoord as usize]
        } else {
            self.g.k(0)
        };
        let res = if let Some(tag) = runtime_kind {
            let tmp = if let Some(tmp) = self.res().tmp_image {
                tmp
            } else {
                let ptr = self.g.t_ptr(StorageClass::Function, v4);
                let tmp = self.g.m.id();
                self.g.locals.extend(inst(
                    Op::Variable,
                    &[ptr, tmp, StorageClass::Function as u32],
                ));
                self.res().tmp_image = Some(tmp);
                tmp
            };
            let zero = self.g.m.global(Op::ConstantNull, Some(v4), &[]);
            self.g.store(tmp, zero);
            for (value, storage) in [(2, false), (3, true)] {
                let tb = self.g.t_bool();
                let value = self.g.k(value);
                let matches = self.g.op(Op::IEqual, tb, &[tag, value]);
                let active = self.and(matches, c.active);
                self.guarded(Some(active), |t| {
                    let texel = t.image_read_at(dim, index, coord, storage, lod);
                    t.g.store(tmp, texel);
                    Ok(())
                })?;
            }
            self.g.load(v4, tmp)
        } else {
            self.image_read_at(dim, index, coord, kind == Some(3), lod)
        };
        let mut vals = Vec::new();
        for ch in (0..4).filter(|ch| m.dmask >> ch & 1 != 0) {
            vals.push(self.g.op(Op::CompositeExtract, tf, &[res, ch]));
        }
        Ok(Some(self.image_results(c, vals, m.d16, "an image load")?))
    }

    /// Fetch through the sampled binding or read through the storage binding. Keep the
    /// descriptor load inside the selected branch: the other binding may have no image.
    fn image_read_at(&mut self, dim: u8, index: u32, coord: u32, storage: bool, lod: u32) -> u32 {
        let (var, img) = if storage {
            self.storage_array(dim)
        } else {
            self.texture_array(dim)
        };
        let image = self.array_element(var, img, index);
        let v4 = self.vec4(Class::Float);
        if storage {
            self.g.op(Op::ImageRead, v4, &[image, coord])
        } else {
            // ImageOperands Lod
            self.g.op(Op::ImageFetch, v4, &[image, coord, 2, lod])
        }
    }

    fn image_load(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        self.image_ls(c, false)
    }

    fn image_store(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        self.image_ls(c, true)
    }

    /// The storage-image array of this dimension seen as `R32ui` images (set 0, binding 1,
    /// aliasing `storage_array`'s): atomics need a 32-bit integer format and sampled type.
    fn atomic_array(&mut self, dim: u8) -> (u32, u32) {
        if let Some(&t) = self.res().atomic_images.get(&dim) {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        for cap in [
            Capability::RuntimeDescriptorArray,
            Capability::StorageImageArrayNonUniformIndexing,
            Capability::ShaderNonUniform,
        ] {
            self.g.m.capability(cap);
        }
        if d == 0 {
            self.g.m.capability(Capability::Image1D);
        }
        let tu = self.g.t_u32();
        // sampled 2 (storage), format R32ui (33)
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[tu, d, 0, arrayed, 0, 2, 33]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g.m.decorate(var, Decoration::Binding, &[BIND_STORAGE]);
        self.g.m.name(var, &format!("atomic_images_dim{dim}"));
        self.res().atomic_images.insert(dim, (var, img));
        (var, img)
    }

    /// The storage views of binding 3 as `R64ui` images: 64-bit atomics take a 64-bit integer
    /// sampled type and format.
    fn atomic64_array(&mut self, dim: u8) -> (u32, u32) {
        if let Some(&t) = self.res().atomic64_images.get(&dim) {
            return t;
        }
        let (d, arrayed, _) = Self::image_dim(dim).expect("a dimension that was checked");
        for cap in [
            Capability::RuntimeDescriptorArray,
            Capability::StorageImageArrayNonUniformIndexing,
            Capability::ShaderNonUniform,
            Capability::Int64Atomics,
            Capability::Int64ImageEXT,
        ] {
            self.g.m.capability(cap);
        }
        self.g.m.extension("SPV_EXT_shader_image_int64");
        if d == 0 {
            self.g.m.capability(Capability::Image1D);
        }
        let t = self.t64();
        // sampled 2 (storage), format R64ui (40)
        let img = self
            .g
            .m
            .global(Op::TypeImage, None, &[t, d, 0, arrayed, 0, 2, 40]);
        let arr = self.g.m.global(Op::TypeRuntimeArray, None, &[img]);
        let var = self.global(StorageClass::UniformConstant, arr);
        self.g
            .m
            .decorate(var, Decoration::DescriptorSet, &[SET_BINDLESS]);
        self.g
            .m
            .decorate(var, Decoration::Binding, &[BIND_ATOMIC64]);
        self.g.m.name(var, &format!("atomic64_images_dim{dim}"));
        self.res().atomic64_images.insert(dim, (var, img));
        (var, img)
    }

    /// `image_atomic_*` of the unsigned and bitwise operations on a UAV: an atomic on the
    /// texel pointer of the `R32ui` image the registry index in the slot names, its old value
    /// returned with glc. The signed, wrapping and float forms are left to the table.
    fn image_atomic(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let op = match name.strip_prefix("image_atomic_") {
            Some("swap") => Op::AtomicExchange,
            Some("cmpswap") => Op::AtomicCompareExchange,
            Some("add") => Op::AtomicIAdd,
            Some("sub") => Op::AtomicISub,
            Some("umin") => Op::AtomicUMin,
            Some("umax") => Op::AtomicUMax,
            Some("and") => Op::AtomicAnd,
            Some("or") => Op::AtomicOr,
            Some("xor") => Op::AtomicXor,
            _ => return Ok(None),
        };
        let cmp = op == Op::AtomicCompareExchange;
        let m = i.img;
        if m.d16 || m.tfe || m.lwe {
            return refuse(&format!("{name} with d16, tfe or lwe"));
        }
        let ndata = 1 + usize::from(cmp);
        // a dmask of twice the data dwords is a 64-bit atomic (an `R64ui` view of the
        // `R32G32` image, binding 3)
        let wide = u32::from(m.dmask) == (1 << (2 * ndata)) - 1;
        if wide && !self.host.image_int64 {
            return refuse(&format!("a 64-bit {name}"));
        }
        if !wide && u32::from(m.dmask) != (1 << ndata) - 1 {
            return refuse(&format!("{name} with dmask {:#x}", m.dmask));
        }
        let dim = match m.dim {
            0 | 1 | 2 | 5 => m.dim,
            d => return refuse(&format!("{name} on dimension {d}")),
        };
        let (_, _, ncoord) = Self::image_dim(dim).expect("a dimension that was checked");
        if c.srcs.len() != 3 || c.srcs[2].len() < 8 || c.srcs[0].len() != ndata << u32::from(wide) {
            return bad("an image atomic whose operands do not match its form");
        }
        if c.inst.dsts.len() > 1 + usize::from(wide) {
            return bad("an image atomic with more than one result");
        }
        let addr = &c.srcs[1];
        let words = if m.a16 {
            (ncoord as usize).div_ceil(2)
        } else {
            ncoord as usize
        };
        if addr.len() != words {
            return refuse(&format!("{name} with an address of {} dwords", addr.len()));
        }
        // the slot: a UAV, as only a UAV takes an atomic; a used-resource row that says
        // otherwise is refused
        let first = match c.inst.srcs[2].first() {
            Some(Src::Val(v)) => Some(*v),
            _ => None,
        };
        let origin = first.and_then(|v| self.res().analysis.origin.get(&v).copied());
        let loaded = first.is_some_and(|v| self.res().analysis.loaded.contains(&v));
        if origin.is_none() && !loaded {
            return refuse("an image that is not loaded from a table slot at a constant offset");
        }
        if let Some(kind) = origin.and_then(|(sgpr, off)| self.io().descriptor_kind(sgpr, off)) {
            if kind != 3 {
                return refuse(&format!("{name} on a resource of kind {kind}"));
            }
        }
        let tu = self.g.t_u32();
        let mut comps = Vec::new();
        for k in 0..ncoord as usize {
            let w = self.bits_of(addr[if m.a16 { k / 2 } else { k }]);
            comps.push(if m.a16 {
                let sh = self.g.k(16 * (k as u32 % 2));
                let x = self.g.op(Op::ShiftRightLogical, tu, &[w, sh]);
                let mask = self.g.k(0xffff);
                self.g.op(Op::BitwiseAnd, tu, &[x, mask])
            } else {
                w
            });
        }
        let coord = if ncoord == 1 {
            comps[0]
        } else {
            let tv = self.g.m.global(Op::TypeVector, None, &[tu, ncoord]);
            self.g.op(Op::CompositeConstruct, tv, &comps)
        };
        let data: Vec<u32> = c.srcs[0].iter().map(|&d| self.bits_of(d)).collect();
        let index = self.bits_of(c.srcs[2][0]);
        self.non_uniform(index);
        let (var, img) = if wide {
            self.atomic64_array(dim)
        } else {
            self.atomic_array(dim)
        };
        let pimg = self.g.t_ptr(StorageClass::UniformConstant, img);
        let pimg = self.g.op(Op::AccessChain, pimg, &[var, index]);
        self.non_uniform(pimg);
        // the element type of the texel pointer, and the data as such values
        let te = if wide { self.t64() } else { tu };
        let data: Vec<u32> = if wide {
            let tv2 = self.g.m.global(Op::TypeVector, None, &[tu, 2]);
            data.chunks(2)
                .map(|p| {
                    let pair = self.g.op(Op::CompositeConstruct, tv2, &[p[0], p[1]]);
                    self.g.op(Op::Bitcast, te, &[pair])
                })
                .collect()
        } else {
            data
        };
        let ret = !c.inst.dsts.is_empty();
        let tmp = if ret { Some(self.tmp_var()) } else { None };
        let tmp_hi = if ret && wide {
            Some(self.tmp_hi_var())
        } else {
            None
        };
        if let Some(tmp) = tmp {
            let zero = self.g.k(0);
            self.g.store(tmp, zero);
        }
        if let Some(tmp) = tmp_hi {
            let zero = self.g.k(0);
            self.g.store(tmp, zero);
        }
        self.guarded(c.active, |t| {
            let pt = t.g.t_ptr(StorageClass::Image, te);
            let sample = t.g.k(0);
            let texel = t.g.op(Op::ImageTexelPointer, pt, &[pimg, coord, sample]);
            t.non_uniform(texel);
            // scope Device, relaxed
            let (scope, sem) = (t.g.k(1), t.g.k(0));
            let old = if cmp {
                // the data is {new value, compared value}
                t.g.op(op, te, &[texel, scope, sem, sem, data[0], data[1]])
            } else {
                t.g.op(op, te, &[texel, scope, sem, data[0]])
            };
            if wide {
                let tv2 = t.g.m.global(Op::TypeVector, None, &[tu, 2]);
                let pair = t.g.op(Op::Bitcast, tv2, &[old]);
                let lo = t.g.op(Op::CompositeExtract, tu, &[pair, 0]);
                let hi = t.g.op(Op::CompositeExtract, tu, &[pair, 1]);
                if let (Some(a), Some(b)) = (tmp, tmp_hi) {
                    t.g.store(a, lo);
                    t.g.store(b, hi);
                }
            } else if let Some(tmp) = tmp {
                t.g.store(tmp, old);
            }
            Ok(())
        })?;
        let Some(tmp) = tmp else {
            return Ok(Some(Vec::new()));
        };
        let lo = self.g.load(tu, tmp);
        let mut out = vec![self.lane_result(c, 0, lo)];
        if let (Some(hi), true) = (tmp_hi, c.inst.dsts.len() > 1) {
            let hi = self.g.load(tu, hi);
            out.push(self.lane_result(c, 1, hi));
        }
        Ok(Some(out))
    }

    // -----------------------------------------------------------------------------------
    // Workgroup memory (chunk 10c)

    /// One backing array keeps ordinary dword accesses and qword atomics on the same bytes.
    /// Use qwords only in programs that need them; no pointer cast or second LDS allocation.
    fn wide_lds(&self) -> bool {
        self.f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| Self::ds_atomic_op(i.instr.name()).is_some())
    }

    fn ds_atomic_op(name: &str) -> Option<&str> {
        let rest = name.strip_prefix("ds_")?;
        let rest = rest
            .strip_suffix("_u64")
            .or_else(|| rest.strip_suffix("_i64"))
            .or_else(|| rest.strip_suffix("_b64"))?;
        let op = rest.strip_suffix("_rtn").unwrap_or(rest);
        matches!(
            op,
            "add"
                | "sub"
                | "rsub"
                | "inc"
                | "dec"
                | "min"
                | "max"
                | "and"
                | "or"
                | "xor"
                | "mskor"
                | "cmpst"
                | "wrxchg"
        )
        .then_some(op)
    }

    /// Prove the low three address bits, without assuming an arbitrary VGPR is aligned.
    /// Copies, shifts, masks and additions cover the usual byte address computations.
    fn lds_low_bits(&self, s: Src, use_inst: &Inst, depth: u32) -> Option<u32> {
        if let Src::Const(k) = s {
            return Some(k & 7);
        }
        if depth >= 24 {
            return None;
        }
        let Src::Val(v) = s else {
            return None;
        };
        let ValDef::Inst { block, index } = self.f.vals[v.0 as usize].def else {
            return None;
        };
        let i = &self.f.blocks[block].insts[index];
        if i.instr.dpp.is_some() || i.instr.sdwa.is_some() || i.instr.mods != Default::default() {
            return None;
        }
        let exec = |i: &Inst| {
            i.imps
                .iter()
                .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
                .copied()
                .collect::<Vec<_>>()
        };
        if self.s.guards[block][index] != Guard::Proved && exec(i) != exec(use_inst) {
            return None;
        }
        let a = *i.srcs.first()?.first()?;
        let low = |s| self.lds_low_bits(s, i, depth + 1);
        match i.instr.name() {
            "v_mov_b32" => low(a),
            "v_lshlrev_b32" => {
                let Src::Const(shift) = a else {
                    return None;
                };
                let shift = shift & 31;
                if shift >= 3 {
                    Some(0)
                } else {
                    Some((low(i.srcs[1][0])? << shift) & 7)
                }
            }
            "v_and_b32" if a == Src::Const(0xffff_fff8) => Some(0),
            "v_add_nc_u32" => Some(low(a)?.wrapping_add(low(i.srcs[1][0])?) & 7),
            "v_sub_nc_u32" => Some(low(a)?.wrapping_sub(low(i.srcs[1][0])?) & 7),
            _ => None,
        }
    }

    /// Atomic read-modify-write for operations without a native SPIR-V instruction.
    /// Retry from the value returned by compare/exchange, so concurrent updates are kept.
    fn lds_update(&mut self, ptr: u32, update: impl FnOnce(&mut Self, u32) -> u32) -> u32 {
        let ty = self.t64();
        let pf = self.g.t_ptr(StorageClass::Function, ty);
        let expected = self.g.m.id();
        self.g.locals.extend(inst(
            Op::Variable,
            &[pf, expected, StorageClass::Function as u32],
        ));
        let (scope, sem) = (self.g.k(2), self.g.k(0)); // Workgroup, relaxed
        let initial = self.g.op(Op::AtomicLoad, ty, &[ptr, scope, sem]);
        self.g.store(expected, initial);
        let (header, body, cont, merge) =
            (self.g.m.id(), self.g.m.id(), self.g.m.id(), self.g.m.id());
        self.g.branch(header);
        self.g.label(header);
        self.g.op0(Op::LoopMerge, &[merge, cont, 0]);
        self.g.branch(body);
        self.g.label(body);
        let old = self.g.load(ty, expected);
        let new = update(self, old);
        let got = self.g.op(
            Op::AtomicCompareExchange,
            ty,
            &[ptr, scope, sem, sem, new, old],
        );
        self.g.store(expected, got);
        let tb = self.g.t_bool();
        let done = self.g.op(Op::IEqual, tb, &[got, old]);
        self.g.term(Op::BranchConditional, &[done, merge, cont]);
        self.g.label(cont);
        self.g.branch(header);
        self.g.label(merge);
        got
    }

    fn lds_dword_ptr(&mut self, var: u32, idx: u32) -> (u32, u32) {
        let (tu, ty) = (self.g.t_u32(), self.t64());
        let one = self.g.k(1);
        let word = self.g.op(Op::ShiftRightLogical, tu, &[idx, one]);
        let half = self.g.op(Op::BitwiseAnd, tu, &[idx, one]);
        let five = self.g.k(5);
        let shift = self.g.op(Op::ShiftLeftLogical, tu, &[half, five]);
        let pt = self.g.t_ptr(StorageClass::Workgroup, ty);
        (self.g.op(Op::AccessChain, pt, &[var, word]), shift)
    }

    fn lds_load_dword(&mut self, var: u32, idx: u32) -> u32 {
        let tu = self.g.t_u32();
        if !self.wide_lds() {
            let pt = self.g.t_ptr(StorageClass::Workgroup, tu);
            let ptr = self.g.op(Op::AccessChain, pt, &[var, idx]);
            return self.g.load(tu, ptr);
        }
        let (ptr, shift) = self.lds_dword_ptr(var, idx);
        let ty = self.t64();
        let (scope, sem) = (self.g.k(2), self.g.k(0));
        let value = self.g.op(Op::AtomicLoad, ty, &[ptr, scope, sem]);
        let value = self.g.op(Op::ShiftRightLogical, ty, &[value, shift]);
        self.g.op(Op::UConvert, tu, &[value])
    }

    fn lds_store_dword(&mut self, var: u32, idx: u32, value: u32) {
        let tu = self.g.t_u32();
        if !self.wide_lds() {
            let pt = self.g.t_ptr(StorageClass::Workgroup, tu);
            let ptr = self.g.op(Op::AccessChain, pt, &[var, idx]);
            self.g.store(ptr, value);
            return;
        }
        let (ptr, shift) = self.lds_dword_ptr(var, idx);
        let ty = self.t64();
        let mask = self.k64(0xffff_ffff);
        let mask = self.g.op(Op::ShiftLeftLogical, ty, &[mask, shift]);
        let keep = self.g.op(Op::Not, ty, &[mask]);
        let value = self.zext(value);
        let value = self.g.op(Op::ShiftLeftLogical, ty, &[value, shift]);
        self.lds_update(ptr, |t, old| {
            let old = t.g.op(Op::BitwiseAnd, ty, &[old, keep]);
            t.g.op(Op::BitwiseOr, ty, &[old, value])
        });
    }

    // RDNA2 DS integer dword operations with a native SPIR-V atomic. The _rtn
    // forms return the value before the update; both forms only affect EXEC lanes.
    fn ds_atomic32_op(name: &str) -> Option<Op> {
        let rest = name.strip_prefix("ds_")?;
        let signed = rest.ends_with("_i32");
        let rest = rest
            .strip_suffix("_u32")
            .or_else(|| rest.strip_suffix("_i32"))
            .or_else(|| rest.strip_suffix("_b32"))?;
        match rest.strip_suffix("_rtn").unwrap_or(rest) {
            "add" => Some(Op::AtomicIAdd),
            "sub" => Some(Op::AtomicISub),
            "min" if signed => Some(Op::AtomicSMin),
            "max" if signed => Some(Op::AtomicSMax),
            "min" => Some(Op::AtomicUMin),
            "max" => Some(Op::AtomicUMax),
            "and" => Some(Op::AtomicAnd),
            "or" => Some(Op::AtomicOr),
            "xor" => Some(Op::AtomicXor),
            "wrxchg" => Some(Op::AtomicExchange),
            _ => None,
        }
    }

    fn ds_atomic32(&mut self, c: &Ctx<Gen>, op: Op) -> R<Vec<Opd<Gen>>> {
        let i = &c.inst.instr;
        if i.mem.gds {
            return refuse(&format!("{} on GDS", i.name()));
        }
        if c.srcs.len() != 2 || c.srcs.iter().any(|s| s.len() != 1) || c.inst.dsts.len() > 1 {
            return bad("a 32-bit DS atomic with the wrong operand width");
        }
        let (var, n) = self.lds()?;
        let (tu, tb) = (self.g.t_u32(), self.g.t_bool());
        let addr = self.bits_of(c.srcs[0][0]);
        let data = self.bits_of(c.srcs[1][0]);
        // DS uses a byte address plus the complete 16-bit offset, wrapping at u32.
        let offset = self.g.k(i.mem.offset as u32 & 0xffff);
        let byte = self.g.op(Op::IAdd, tu, &[addr, offset]);
        let two = self.g.k(2);
        let idx = self.g.op(Op::ShiftRightLogical, tu, &[byte, two]);
        let len = self.g.k(n);
        let valid = self.g.op(Op::ULessThan, tb, &[idx, len]);
        let ok = self.and(valid, c.active);
        let tmp = self.tmp_var();
        let zero = self.g.k(0);
        self.g.store(tmp, zero);
        self.guarded(Some(ok), |t| {
            let old = if t.wide_lds() {
                // A qword-backed LDS cannot alias a u32 pointer. Update only this
                // half with the same CAS loop as dword writes, preserving its neighbour.
                let (ptr, shift) = t.lds_dword_ptr(var, idx);
                let ty = t.t64();
                let mask = t.k64(0xffff_ffff);
                let mask = t.g.op(Op::ShiftLeftLogical, ty, &[mask, shift]);
                let keep = t.g.op(Op::Not, ty, &[mask]);
                let old = t.lds_update(ptr, |t, pair| {
                    let old = t.g.op(Op::ShiftRightLogical, ty, &[pair, shift]);
                    let old = t.g.op(Op::UConvert, tu, &[old]);
                    let new = match op {
                        Op::AtomicIAdd => t.g.op(Op::IAdd, tu, &[old, data]),
                        Op::AtomicISub => t.g.op(Op::ISub, tu, &[old, data]),
                        Op::AtomicAnd => t.g.op(Op::BitwiseAnd, tu, &[old, data]),
                        Op::AtomicOr => t.g.op(Op::BitwiseOr, tu, &[old, data]),
                        Op::AtomicXor => t.g.op(Op::BitwiseXor, tu, &[old, data]),
                        Op::AtomicExchange => data,
                        _ => {
                            let (a, b, cmp) = match op {
                                Op::AtomicSMin | Op::AtomicSMax => {
                                    let ti = t.g.m.global(Op::TypeInt, None, &[32, 1]);
                                    (
                                        t.g.op(Op::Bitcast, ti, &[old]),
                                        t.g.op(Op::Bitcast, ti, &[data]),
                                        Op::SLessThan,
                                    )
                                }
                                _ => (old, data, Op::ULessThan),
                            };
                            let less = t.g.op(cmp, tb, &[a, b]);
                            let (a, b) = if matches!(op, Op::AtomicSMax | Op::AtomicUMax) {
                                (data, old)
                            } else {
                                (old, data)
                            };
                            t.g.select(less, a, b)
                        }
                    };
                    let new = t.zext(new);
                    let new = t.g.op(Op::ShiftLeftLogical, ty, &[new, shift]);
                    let pair = t.g.op(Op::BitwiseAnd, ty, &[pair, keep]);
                    t.g.op(Op::BitwiseOr, ty, &[pair, new])
                });
                let old = t.g.op(Op::ShiftRightLogical, ty, &[old, shift]);
                t.g.op(Op::UConvert, tu, &[old])
            } else {
                let pt = t.g.t_ptr(StorageClass::Workgroup, tu);
                let ptr = t.g.op(Op::AccessChain, pt, &[var, idx]);
                let (scope, sem) = (t.g.k(2), t.g.k(0)); // Workgroup, relaxed
                t.g.op(op, tu, &[ptr, scope, sem, data])
            };
            t.g.store(tmp, old);
            Ok(())
        })?;
        if c.inst.dsts.is_empty() {
            Ok(Vec::new())
        } else {
            let old = self.g.load(tu, tmp);
            Ok(vec![self.lane_result(c, 0, old)])
        }
    }

    fn ds_atomic(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        if let Some(op) = Self::ds_atomic32_op(name) {
            return self.ds_atomic32(c, op).map(Some);
        }
        let Some(op) = Self::ds_atomic_op(name) else {
            if name.starts_with("ds_") && (name.contains("_src2_") || name.contains("condxchg")) {
                return refuse(&format!(
                    "{name}: source2/conditional-exchange LDS semantics are not implemented"
                ));
            }
            return Ok(None);
        };
        if i.mem.gds {
            return refuse(&format!("{name} on GDS"));
        }
        if !self.host.shared_int64 {
            return refuse(&format!("{name} requires shaderSharedInt64Atomics"));
        }
        let offset = i.mem.offset as u32 & 0xffff;
        if self
            .lds_low_bits(c.inst.srcs[0][0], c.inst, 0)
            .is_none_or(|bits| (bits + offset) & 7 != 0)
        {
            return refuse(&format!(
                "{name}: cannot prove an 8-byte-aligned LDS address"
            ));
        }
        let (var, _) = self.lds()?;
        let complete_qwords = match self.io() {
            StageIo::Compute(c) => c.lds_bytes / 8,
            StageIo::Mesh(m) => m.lds_bytes / 8,
            _ => unreachable!("lds checked the stage"),
        };
        let (tu, ty, tb) = (self.g.t_u32(), self.t64(), self.g.t_bool());
        self.g.m.capability(Capability::Int64Atomics);
        let tv = self.g.m.global(Op::TypeVector, None, &[tu, 2]);
        let mut data = Vec::new();
        for src in c.srcs.iter().skip(1) {
            if src.len() != 2 {
                return bad("a 64-bit DS atomic with incomplete data");
            }
            let (lo, hi) = (self.bits_of(src[0]), self.bits_of(src[1]));
            let pair = self.g.op(Op::CompositeConstruct, tv, &[lo, hi]);
            data.push(self.g.op(Op::Bitcast, ty, &[pair]));
        }
        if data.len()
            != if matches!(op, "cmpst" | "mskor") {
                2
            } else {
                1
            }
        {
            return bad("a 64-bit DS atomic with the wrong data count");
        }
        let addr = self.bits_of(c.srcs[0][0]);
        let off = self.g.k(offset);
        let byte = self.g.op(Op::IAdd, tu, &[addr, off]);
        let three = self.g.k(3);
        let idx = self.g.op(Op::ShiftRightLogical, tu, &[byte, three]);
        let len = self.g.k(complete_qwords); // no atomic on a partial final qword
        let valid = self.g.op(Op::ULessThan, tb, &[idx, len]);
        let ok = self.and(valid, c.active);
        let (lo_tmp, hi_tmp) = (self.tmp_var(), self.tmp_hi_var());
        let zero = self.g.k(0);
        self.g.store(lo_tmp, zero);
        self.g.store(hi_tmp, zero);
        self.guarded(Some(ok), |t| {
            let pt = t.g.t_ptr(StorageClass::Workgroup, ty);
            let ptr = t.g.op(Op::AccessChain, pt, &[var, idx]);
            let (scope, sem) = (t.g.k(2), t.g.k(0));
            let native = match op {
                "add" => Some(Op::AtomicIAdd),
                "sub" => Some(Op::AtomicISub),
                "min" if name.ends_with("i64") => Some(Op::AtomicSMin),
                "max" if name.ends_with("i64") => Some(Op::AtomicSMax),
                "min" => Some(Op::AtomicUMin),
                "max" => Some(Op::AtomicUMax),
                "and" => Some(Op::AtomicAnd),
                "or" => Some(Op::AtomicOr),
                "xor" => Some(Op::AtomicXor),
                "wrxchg" => Some(Op::AtomicExchange),
                _ => None,
            };
            let old = if let Some(native) = native {
                t.g.op(native, ty, &[ptr, scope, sem, data[0]])
            } else if op == "cmpst" {
                // DS DATA0 is the comparison; DATA1 is the replacement (unlike MIMG).
                t.g.op(
                    Op::AtomicCompareExchange,
                    ty,
                    &[ptr, scope, sem, sem, data[1], data[0]],
                )
            } else {
                t.lds_update(ptr, |t, old| {
                    let (zero, one) = (t.k64(0), t.k64(1));
                    match op {
                        "rsub" => t.g.op(Op::ISub, ty, &[data[0], old]),
                        "inc" => {
                            let wrap = t.g.op(Op::UGreaterThanEqual, tb, &[old, data[0]]);
                            let inc = t.g.op(Op::IAdd, ty, &[old, one]);
                            t.g.op(Op::Select, ty, &[wrap, zero, inc])
                        }
                        "dec" => {
                            let empty = t.g.op(Op::IEqual, tb, &[old, zero]);
                            let over = t.g.op(Op::UGreaterThan, tb, &[old, data[0]]);
                            let wrap = t.g.op(Op::LogicalOr, tb, &[empty, over]);
                            let dec = t.g.op(Op::ISub, ty, &[old, one]);
                            t.g.op(Op::Select, ty, &[wrap, data[0], dec])
                        }
                        "mskor" => {
                            let keep = t.g.op(Op::Not, ty, &[data[0]]);
                            let masked = t.g.op(Op::BitwiseAnd, ty, &[old, keep]);
                            t.g.op(Op::BitwiseOr, ty, &[masked, data[1]])
                        }
                        _ => unreachable!(),
                    }
                })
            };
            let pair = t.g.op(Op::Bitcast, tv, &[old]);
            let lo = t.g.op(Op::CompositeExtract, tu, &[pair, 0]);
            let hi = t.g.op(Op::CompositeExtract, tu, &[pair, 1]);
            t.g.store(lo_tmp, lo);
            t.g.store(hi_tmp, hi);
            Ok(())
        })?;
        if c.inst.dsts.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if c.inst.dsts.len() != 2 {
            return bad("a 64-bit DS atomic with the wrong result width");
        }
        let lo = self.g.load(tu, lo_tmp);
        let hi = self.g.load(tu, hi_tmp);
        Ok(Some(vec![
            self.lane_result(c, 0, lo),
            self.lane_result(c, 1, hi),
        ]))
    }

    /// The workgroup memory, addressed in dwords, backed by u64 when atomics need it.
    fn lds(&mut self) -> R<(u32, u32)> {
        let bytes = match self.io() {
            StageIo::Compute(c) => c.lds_bytes,
            StageIo::Mesh(m) => m.lds_bytes,
            _ => return refuse("workgroup memory outside a compute or mesh program"),
        };
        let n = bytes.div_ceil(4);
        if n == 0 {
            return refuse("an LDS access in a program with no LDS");
        }
        if let Some(v) = self.res().lds {
            return Ok((v, n));
        }
        let wide = self.wide_lds();
        if wide && !self.host.shared_int64 {
            return refuse("64-bit LDS storage requires shaderSharedInt64Atomics");
        }
        let ty = if wide {
            self.g.m.capability(Capability::Int64Atomics);
            self.t64()
        } else {
            self.g.t_u32()
        };
        let len = self.g.k(if wide { n.div_ceil(2) } else { n });
        let arr = self.g.m.fresh_array(ty, len);
        let var = self.global(StorageClass::Workgroup, arr);
        self.g.m.name(var, "lds");
        self.res().lds = Some(var);
        Ok((var, n))
    }

    /// `ds_read*` / `ds_write*` (b32 to b128, the `2` and `2st64` pairs): byte address plus
    /// offset, divided by 4; a dword past the LDS reads 0 and its write is dropped.
    fn ds(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let name = i.name();
        let Some(rest) = name.strip_prefix("ds_") else {
            return Ok(None);
        };
        if let Some(out) = self.ds_atomic(c)? {
            return Ok(Some(out));
        }
        let (read, rest) = match (rest.strip_prefix("read"), rest.strip_prefix("write")) {
            (Some(r), _) => (true, r),
            (_, Some(r)) => (false, r),
            _ => return Ok(None),
        };
        // (elements, scale of the paired offsets in bytes, dwords per element)
        let (elems, scale, w) = match rest {
            "_b32" => (1, 0, 1),
            "_b64" => (1, 0, 2),
            "_b96" => (1, 0, 3),
            "_b128" => (1, 0, 4),
            "2_b32" => (2, 4, 1),
            "2_b64" => (2, 8, 2),
            "2st64_b32" => (2, 256, 1),
            "2st64_b64" => (2, 512, 2),
            _ => return Ok(None),
        };
        if i.mem.gds {
            return refuse(&format!("{name} on GDS"));
        }
        let (var, n) = self.lds()?;
        let tu = self.g.t_u32();
        let tb = self.g.t_bool();
        let Some(&addr) = c.srcs.first().and_then(|s| s.first()) else {
            return bad("a DS access without its address");
        };
        let addr = self.bits_of(addr);
        let offs: Vec<u32> = if elems == 1 {
            vec![i.mem.offset as u32 & 0xffff]
        } else {
            vec![
                (i.mem.offset as u32 & 0xff) * scale,
                u32::from(i.mem.offset1) * scale,
            ]
        };
        let two = self.g.k(2);
        let nn = self.g.k(n);
        let mut out = Vec::new();
        for (e, off) in offs.into_iter().enumerate() {
            let k = self.g.k(off);
            let byte = self.g.op(Op::IAdd, tu, &[addr, k]);
            let word = self.g.op(Op::ShiftRightLogical, tu, &[byte, two]);
            for j in 0..w {
                let kj = self.g.k(j as u32);
                let idx = self.g.op(Op::IAdd, tu, &[word, kj]);
                let inside = self.g.op(Op::ULessThan, tb, &[idx, nn]);
                if read {
                    let zero = self.g.k(0);
                    let safe = self.g.select(inside, idx, zero);
                    let v = self.lds_load_dword(var, safe);
                    let v = self.g.select(inside, v, zero);
                    out.push(self.lane_result(c, e * w + j, v));
                } else {
                    let Some(&d) = c.srcs.get(1 + e).and_then(|s| s.get(j)) else {
                        return bad("a DS write with too few data dwords");
                    };
                    let d = self.bits_of(d);
                    let ok = self.and(inside, c.active);
                    self.guarded(Some(ok), |t| {
                        t.lds_store_dword(var, idx, d);
                        Ok(())
                    })?;
                }
            }
        }
        if read && out.len() != c.inst.dsts.len() {
            return bad("a DS read whose results do not match its width");
        }
        Ok(Some(out))
    }

    /// Whether the program has workgroup memory accesses or memory writes, which a barrier
    /// may order between threads.
    fn shares_memory(&self) -> bool {
        self.f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.instr.name();
            i.instr.enc == Enc::Ds || ["_store", "_atomic"].iter().any(|p| n.contains(p))
        })
    }

    /// `s_barrier`: every invocation of the group meets here, so the group's memory is
    /// consistent. Refused outside a compute or mesh program and under a per-lane branch.
    pub(super) fn barrier(&mut self) -> R<()> {
        if !matches!(self.io(), StageIo::Compute(_) | StageIo::Mesh(_)) {
            return refuse("s_barrier outside a compute or mesh program");
        }
        // A mesh program that shares no memory between its threads has barriers only to
        // order its allocation and exports, which the entry point does itself.
        if matches!(self.io(), StageIo::Mesh(_)) && !self.shares_memory() {
            return Ok(());
        }
        // Lane-wise branches whose tests are the same in every invocation of the group (a
        // proved `workgroup_flow` block) leave every invocation at the barrier.
        if self.lane_ifs > 0 {
            let (f, s) = (self.f, self.s);
            let flow = self
                .barrier_flow
                .get_or_insert_with(|| crate::shader::structure::workgroup_flow(f, s));
            if !flow.get(self.cur_block).copied().unwrap_or(false) {
                return refuse("s_barrier under a per-lane branch");
            }
        }
        // Execution Workgroup, Memory Workgroup, AcquireRelease | WorkgroupMemory
        let (wg, sem) = (self.g.k(2), self.g.k(0x108));
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        Ok(())
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;

    #[test]
    fn cycles_need_table_roots_and_no_numeric_or_undefined_inputs() {
        let roots = [Val(0), Val(1)].into_iter().collect();
        let flow = [
            (Val(2), vec![Src::Val(Val(0)), Src::Val(Val(3))]),
            (Val(3), vec![Src::Val(Val(2))]),
            (Val(4), vec![Src::Val(Val(4))]), // no table root
            (Val(5), vec![Src::Val(Val(1)), Src::Val(Val(6))]),
            (Val(6), vec![Src::Val(Val(5)), Src::Const(0)]), // poisons the cycle
            (Val(7), vec![Src::Val(Val(2)), Src::Val(Val(1))]),
            (Val(8), vec![Src::Val(Val(7)), Src::Undef]),
            (Val(9), vec![Src::Val(Val(8))]), // poisons downstream copies too
            (Val(10), vec![Src::Val(Val(0)), Src::Val(Val(11))]), // user argument
        ]
        .into_iter()
        .collect();
        assert_eq!(
            index_closure(&roots, &flow),
            [Val(0), Val(1), Val(2), Val(3), Val(7)]
                .into_iter()
                .collect()
        );
    }
}
