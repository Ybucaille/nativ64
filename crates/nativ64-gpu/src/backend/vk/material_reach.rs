//! CPU analysis for a program-cache worker. Build once per (blob, stage), including
//! translation-cache hits. The draw uses NoRecipe until the worker publishes the result.
//! No root values, guest memory or SPIR-V are needed here.

use super::recipe::{Buffer, Descriptor, Node, NodeId, Recipes, Unknown};
use crate::fx::HashMap;
use crate::shader::{
    self,
    gfx10::{self, Enc, Slot},
    io,
    ir::{self, EntryRegs, Func, Inst, Reg, Src, Val, ValDef},
    native::{RootLayout, UsedResource},
};
use std::sync::{mpsc, Arc, Mutex, OnceLock};

pub(super) fn recipes(blob: &[u8], stage: &str) -> Recipes {
    let unavailable = || Recipes {
        unknown: vec![Unknown::NoRecipe],
        ..Recipes::default()
    };
    let Ok(p) = shader::parse(blob) else {
        return unavailable();
    };
    let Some(rec) = p.record() else {
        return unavailable();
    };
    if p.kind.name() != stage {
        return unavailable();
    }
    let code = io::stage_code(&p, rec);
    let Ok(f) = ir::build(
        &code,
        gfx10::ENTRY,
        rec.wave32(),
        &EntryRegs::from_stage(rec),
    ) else {
        return unavailable();
    };
    let first = if stage == "mesh" {
        io::MESH_USER_SGPR
    } else {
        0
    };
    Trace::new(&f, &rec.layout, first).images(&rec.used)
}

/// The recipes by blob hash: `None` while the worker has not published them.
static READY: Mutex<Option<std::collections::HashMap<u64, Option<Arc<Recipes>>>>> =
    Mutex::new(None);
static QUEUE: OnceLock<mpsc::Sender<(u64, String, Vec<u8>)>> = OnceLock::new();

/// Asks for the recipes of a program, once per blob hash. Never waits: the analysis runs on a
/// worker thread, whether or not the program's translation came from the cache
/// (`NATIV64_RECIPES_SYNC=1` analyses on the spot, for replays).
pub(super) fn request(hash: u64, stage: &str, blob: &[u8]) {
    {
        // A second pipeline with the same blob must not erase what the first one published.
        let mut ready = READY.lock().unwrap();
        let ready = ready.get_or_insert_default();
        if ready.contains_key(&hash) {
            return;
        }
        ready.insert(hash, None);
    }
    // Replays measure the recipes: there the analysis is done before the draw returns.
    if std::env::var_os("NATIV64_RECIPES_SYNC").is_some() {
        let done = Arc::new(recipes(blob, stage));
        READY
            .lock()
            .unwrap()
            .get_or_insert_default()
            .insert(hash, Some(done));
        return;
    }
    let queue = QUEUE.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<(u64, String, Vec<u8>)>();
        let spawned = std::thread::Builder::new()
            .name("recipes".into())
            .spawn(move || {
                while let Ok((hash, stage, blob)) = rx.recv() {
                    let done = Arc::new(recipes(&blob, &stage));
                    READY
                        .lock()
                        .unwrap()
                        .get_or_insert_default()
                        .insert(hash, Some(done));
                }
            });
        if spawned.is_err() {
            eprintln!("nativ64-gpu: tex-plan: no thread for the recipes");
        }
        tx
    });
    // A failed send leaves the program without recipes, as before.
    let _ = queue.send((hash, stage.to_string(), blob.to_vec()));
}

/// The recipes of the program `hash` once the worker has published them. Read at every draw:
/// a missing answer is not kept anywhere.
pub(super) fn ready(hash: u64) -> Option<Arc<Recipes>> {
    READY.lock().unwrap().as_ref()?.get(&hash)?.clone()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Base {
    Table(u32),
    Heap,
}

impl Base {
    fn at(self, offset: NodeId) -> Descriptor {
        match self {
            Self::Table(param) => Descriptor::Table { param, offset },
            Self::Heap => Descriptor::Heap { offset },
        }
    }
}

// A table address carries just the u32 delta from the original user SGPR.
// A loaded descriptor carries its slot, never the number in the view registry.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Word,
    Address(Base),
    View(Base),
}
type Choices = Vec<(Kind, NodeId)>;

/// The bound of a counted loop.
#[derive(Clone, Copy)]
enum Count {
    Literal(u32),
    /// Read at run time (a root constant or a load): `Node::Bound`.
    Value(Val),
}

/// The most iterations of a loop with a run-time bound that are followed.
const LOOP_MAX: u32 = 8;

// A single-block do { ...; ++i; } while (i < N). Match SSA edges, including
// the SCC consumed by the branch. In particular a compare of the old i fails.
fn counted_loop(block: usize, b: &ir::Block) -> Option<(Val, Count)> {
    let ir::Term::Branch {
        op,
        cond,
        taken,
        fall,
    } = &b.term
    else {
        return None;
    };
    let [.., add, cmp] = b.insts.as_slice() else {
        return None;
    };
    if *taken != block
        || *fall == block
        || !matches!(
            (*op, cmp.instr.name()),
            ("s_cbranch_scc1", "s_cmp_lt_u32") | ("s_cbranch_scc0", "s_cmp_ge_u32")
        )
        || !matches!(add.instr.name(), "s_add_u32" | "s_add_i32")
    {
        return None;
    }
    let &(Reg::Scc, flag) = cmp.dsts.first()? else {
        return None;
    };
    let &(Reg::S(_), next) = add.dsts.first()? else {
        return None;
    };
    let arg = |inst: &Inst, j: usize| inst.srcs.get(j)?.first().copied();
    let Src::Val(i) = arg(add, 0)? else {
        return None;
    };
    let n = match arg(cmp, 1)? {
        Src::Const(n @ 1..=8) => Count::Literal(n),
        // a value computed before the loop (not its own counter)
        Src::Val(n) if n != i && n != next => Count::Value(n),
        _ => return None,
    };
    let phi = b.phis.iter().find(|p| p.dst == i)?;
    (cond.as_slice() == [(Reg::Scc, Src::Val(flag))]
        && arg(cmp, 0)? == Src::Val(next)
        && arg(add, 1)? == Src::Const(1)
        && phi.args.len() == 2
        && phi.args.contains(&(block, Src::Val(next)))
        && phi
            .args
            .iter()
            .any(|&(p, x)| p != block && x == Src::Const(0)))
    .then_some((i, n))
}

/// What the counter of the loop being unrolled stands for.
#[derive(Clone, Copy)]
enum Iteration {
    At(u32),
    /// Every value up to the bound (`Node::Bound`).
    Any(NodeId),
}

struct Trace<'a> {
    f: &'a Func,
    layout: &'a [RootLayout],
    first: u16,
    // None marks the active DFS path. Only completed results are reusable.
    memo: HashMap<Val, Option<Choices>>,
    iteration: Option<(Val, Iteration)>,
    out: Recipes,
}

impl<'a> Trace<'a> {
    fn new(f: &'a Func, layout: &'a [RootLayout], first: u16) -> Self {
        Self {
            f,
            layout,
            first,
            memo: HashMap::default(),
            iteration: None,
            out: Recipes::default(),
        }
    }

    fn fail(&mut self, reason: Unknown) -> Choices {
        if !self.out.unknown.contains(&reason) {
            self.out.unknown.push(reason);
        }
        Vec::new()
    }

    fn images(mut self, used: &[UsedResource]) -> Recipes {
        // ir::lower_mimg puts the resource last, followed only by an optional
        // sampler. Stores and atomics have an extra operand at the front.
        for (block, i) in self
            .f
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(k, b)| b.insts.iter().map(move |i| (k, i)))
        {
            if i.instr.enc != Enc::Mimg || i.instr.name().starts_with("image_bvh") {
                continue;
            }
            let sampler = i.instr.info.slots.contains(&Slot::ImgSamp);
            let Some(&head) = i
                .srcs
                .iter()
                .rev()
                .nth(usize::from(sampler))
                .and_then(|s| s.first())
            else {
                self.fail(Unknown::Dependency);
                continue;
            };
            for (kind, offset) in self.image_choices(block, head) {
                let Kind::View(base) = kind else {
                    self.fail(Unknown::Dependency);
                    continue;
                };
                // Skip only slots already in pipeline::heap_reads.
                if let (Base::Table(param), Node::Const(bytes)) =
                    (base, &self.out.nodes[offset as usize])
                {
                    if used.iter().any(|u| {
                        u.root_type == 3
                            && matches!(u.kind, 0 | 3)
                            && u32::from(u.root_slot) == param
                            && (u.table_offset / 8).checked_mul(32) == Some(*bytes)
                    }) {
                        continue;
                    }
                }
                let image = base.at(offset);
                if !self.out.images.contains(&image) {
                    self.out.images.push(image);
                }
            }
        }
        self.out
    }

    // Substitute one iteration at a time: even i+i must never mix iterations.
    // Keep the normal memo intact for uses after the loop. If any iteration
    // needs another phi or more than one slot, discard the entire attempt.
    fn image_choices(&mut self, block: usize, head: Src) -> Choices {
        let Some((i, n)) = counted_loop(block, &self.f.blocks[block]) else {
            return self.trace(head, 0);
        };
        let n = match n {
            Count::Literal(n) => n,
            Count::Value(count) => {
                return self
                    .bounded_loop(i, count, head)
                    .unwrap_or_else(|| self.trace(head, 0));
            }
        };
        let memo = std::mem::take(&mut self.memo);
        let start = self.out.nodes.len();
        let reasons = std::mem::take(&mut self.out.unknown);
        let mut slots = Vec::new();
        for k in 0..n {
            self.memo.clear();
            self.iteration = Some((i, Iteration::At(k)));
            let choices = self.trace(head, 0);
            let [slot @ (Kind::View(_), offset)] = choices[..] else {
                break;
            };
            if !self.memo.contains_key(&i)
                || !self.out.unknown.is_empty()
                || !singleton(&self.out.nodes, offset, 8)
            {
                break;
            }
            slots.push(slot);
        }
        self.iteration = None;
        self.out.unknown = reasons;
        self.memo = memo;
        if slots.len() == n as usize {
            return slots;
        }
        self.out.nodes.truncate(start);
        self.trace(head, 0)
    }

    // A loop that runs a number of times read at run time: its counter is `Node::Bound` over
    // that number. The slot must be one single view whatever the iteration, without any other
    // reason to doubt; else the attempt is discarded.
    fn bounded_loop(&mut self, i: Val, count: Val, head: Src) -> Option<Choices> {
        let memo = std::mem::take(&mut self.memo);
        let start = self.out.nodes.len();
        let reasons = std::mem::take(&mut self.out.unknown);
        let found = self.bounded_slot(i, count, head);
        self.iteration = None;
        let failed = !self.out.unknown.is_empty();
        self.out.unknown = reasons;
        self.memo = memo;
        match found {
            Some(slot) if !failed => Some(vec![slot]),
            _ => {
                self.out.nodes.truncate(start);
                None
            }
        }
    }

    fn bounded_slot(&mut self, i: Val, count: Val, head: Src) -> Option<(Kind, NodeId)> {
        self.memo.clear();
        let [(Kind::Word, count)] = self.trace(Src::Val(count), 0)[..] else {
            return None;
        };
        if matches!(self.out.nodes[count as usize], Node::Const(_)) {
            return None;
        }
        let bound = self.out.node(Node::Bound {
            count,
            max: LOOP_MAX,
        });
        self.memo.clear();
        self.iteration = Some((i, Iteration::Any(bound)));
        let [slot @ (Kind::View(_), offset)] = self.trace(head, 0)[..] else {
            return None;
        };
        (self.memo.contains_key(&i) && self.upper(offset) < u32::MAX).then_some(slot)
    }

    fn argument(&mut self, reg: Reg) -> Choices {
        let Reg::S(s) = reg else {
            return self.fail(Unknown::Dependency);
        };
        let Some(n) = s.checked_sub(self.first) else {
            return self.fail(Unknown::Dependency);
        };
        for row in self.layout {
            let Some(k) = n.checked_sub(u16::from(row.first_user_dword)) else {
                continue;
            };
            if u32::from(k) >= row.user_sgprs {
                continue;
            }
            let param = u32::from(row.root_slot);
            let (kind, node) = match row.root_type {
                0 => {
                    let Some(dword) = row.table_offset.checked_add(u32::from(k)) else {
                        return self.fail(Unknown::Overflow);
                    };
                    (Kind::Word, Node::RootConstant { param, dword })
                }
                3 if k == 0 => (Kind::Address(Base::Table(param)), Node::Const(0)),
                5 if k == 0 => (Kind::Address(Base::Heap), Node::Const(0)),
                _ => continue,
            };
            return vec![(kind, self.out.node(node))];
        }
        self.fail(Unknown::Dependency)
    }

    fn trace(&mut self, src: Src, depth: usize) -> Choices {
        if depth >= 64 || self.out.nodes.len() >= 8192 || self.memo.len() >= 8192 {
            return self.fail(Unknown::Limit);
        }
        let v = match src {
            Src::Const(x) => return vec![(Kind::Word, self.out.node(Node::Const(x)))],
            Src::Val(v) => v,
            _ => return self.fail(Unknown::Dependency),
        };
        match self.memo.get(&v) {
            Some(Some(done)) => return done.clone(),
            Some(None) => return self.fail(Unknown::Cycle),
            None => {}
        }
        self.memo.insert(v, None);
        let info = self.f.vals[v.0 as usize];
        let choices = match info.def {
            ValDef::Arg => self.argument(info.reg),
            ValDef::Phi { block, index } => match self.iteration {
                Some((i, Iteration::At(k))) if i == v => {
                    vec![(Kind::Word, self.out.node(Node::Const(k)))]
                }
                Some((i, Iteration::Any(bound))) if i == v => vec![(Kind::Word, bound)],
                Some(_) => self.fail(Unknown::Cycle),
                None => {
                    let args = &self.f.blocks[block].phis[index].args;
                    self.union(args.iter().map(|&(_, s)| s), depth + 1)
                }
            },
            ValDef::Inst { block, index } => {
                let i = &self.f.blocks[block].insts[index];
                let lane = i.dsts.iter().position(|&(_, dst)| dst == v).unwrap();
                self.inst(i, lane, depth + 1)
            }
        };
        let choices = if choices.len() > 64 {
            self.fail(Unknown::Limit)
        } else {
            choices
        };
        self.memo.insert(v, Some(choices.clone()));
        choices
    }

    // Keep distinct bases separate, including across descriptor phis. One union
    // node per kind avoids expanding a chain of selects into a Cartesian product.
    fn union(&mut self, sources: impl Iterator<Item = Src>, depth: usize) -> Choices {
        let mut groups: Vec<(Kind, Vec<NodeId>)> = Vec::new();
        for (n, src) in sources.enumerate() {
            if n == 64 {
                self.fail(Unknown::Limit);
                break;
            }
            for (kind, id) in self.trace(src, depth) {
                if let Some((_, ids)) = groups.iter_mut().find(|(k, _)| *k == kind) {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                } else {
                    groups.push((kind, vec![id]));
                }
            }
        }
        groups
            .into_iter()
            .map(|(kind, ids)| {
                (
                    kind,
                    if ids.len() == 1 {
                        ids[0]
                    } else {
                        self.out.node(Node::Union(ids))
                    },
                )
            })
            .collect()
    }

    fn inst(&mut self, i: &Inst, lane: usize, depth: usize) -> Choices {
        let name = i.instr.name();
        let at = |j: usize| {
            i.srcs
                .get(j)
                .and_then(|s| s.get(lane))
                .copied()
                .unwrap_or(Src::Undef)
        };
        match name {
            "s_mov_b32" | "s_mov_b64" => self.trace(at(0), depth),
            "s_cselect_b32" | "s_cselect_b64" => self.union([at(0), at(1)].into_iter(), depth),
            _ if i.instr.enc == Enc::Smem => self.load(i, lane, depth),
            // SCC and other secondary results are not the arithmetic result.
            _ if lane != 0 => self.fail(Unknown::Dependency),
            "s_add_i32" | "s_add_u32" | "s_lshl_b32" | "s_lshr_b32" | "s_and_b32" | "s_or_b32"
            | "s_mul_i32" => {
                let left = self.trace(at(0), depth);
                let right = self.trace(at(1), depth);
                if left.len() * right.len() > 64 {
                    return self.fail(Unknown::Limit);
                }
                let mut out = Vec::new();
                for (a, x) in left {
                    for &(b, y) in &right {
                        let kind = match (a, b) {
                            (Kind::Word, Kind::Word) => Kind::Word,
                            (Kind::Address(base), Kind::Word)
                            | (Kind::Word, Kind::Address(base))
                                if matches!(name, "s_add_i32" | "s_add_u32") =>
                            {
                                Kind::Address(base)
                            }
                            _ => {
                                self.fail(Unknown::Dependency);
                                continue;
                            }
                        };
                        let node = match name {
                            "s_lshl_b32" | "s_lshr_b32" => {
                                let count = match self.out.nodes[y as usize] {
                                    Node::Const(c) => self.out.node(Node::Const(c & 31)),
                                    _ => {
                                        let mask = self.out.node(Node::Const(31));
                                        self.out.node(Node::And(y, mask))
                                    }
                                };
                                if name == "s_lshl_b32" {
                                    Node::Shl(x, count)
                                } else {
                                    Node::Shr(x, count)
                                }
                            }
                            "s_and_b32" => Node::And(x, y),
                            "s_or_b32" => Node::Or(x, y),
                            "s_mul_i32" => Node::Mul(x, y),
                            _ => match (&self.out.nodes[x as usize], &self.out.nodes[y as usize]) {
                                (Node::Const(a), Node::Const(b)) => Node::Const(a.wrapping_add(*b)),
                                (Node::Const(0), _) => {
                                    out.push((kind, y));
                                    continue;
                                }
                                (_, Node::Const(0)) => {
                                    out.push((kind, x));
                                    continue;
                                }
                                _ => Node::Add(x, y),
                            },
                        };
                        out.push((kind, self.out.node(node)));
                    }
                }
                out
            }
            _ => self.fail(Unknown::Dependency),
        }
    }

    fn load(&mut self, i: &Inst, lane: usize, depth: usize) -> Choices {
        let buffer = i.instr.name().starts_with("s_buffer_load_dword");
        if !buffer
            && !(i.instr.name().starts_with("s_load_dword")
                && (lane == 0 || (lane == 8 && i.dsts.len() == 16)))
        {
            return self.fail(Unknown::Dependency);
        }
        let Some(base) = i.srcs.first().filter(|s| !s.is_empty()) else {
            return self.fail(Unknown::Dependency);
        };
        if !buffer && base.get(1) != Some(&Src::Const(0)) {
            return self.fail(Unknown::Dependency);
        }
        let bases = self.trace(base[0], depth);
        let soff = i
            .srcs
            .get(1)
            .and_then(|s| s.first())
            .copied()
            .unwrap_or(Src::Const(0));
        let offsets = self.trace(soff, depth);
        let imm = i64::from(i.instr.mem.offset) + 4 * lane as i64;
        if bases.len() * offsets.len() > 64 {
            return self.fail(Unknown::Limit);
        }
        let mut out = Vec::new();
        for (kind, delta) in bases {
            for &(k, id) in &offsets {
                if k != Kind::Word {
                    self.fail(Unknown::Dependency);
                    continue;
                }
                let result = match kind {
                    Kind::Address(base) if !buffer => self
                        .offset(Some(delta), id, imm)
                        .map(|off| (Kind::View(base), off)),
                    Kind::View(base) if buffer => self.offset(None, id, imm).map(|offset| {
                        let buffer = Buffer::View(base.at(delta));
                        (Kind::Word, self.out.node(Node::Load { buffer, offset }))
                    }),
                    _ => {
                        self.fail(Unknown::Dependency);
                        None
                    }
                };
                out.extend(result);
            }
        }
        out
    }

    // A masked or scaled index may leave enough room for a second descriptor.
    fn upper(&self, id: NodeId) -> u32 {
        upper_bound(&self.out.nodes, id, 8)
    }

    // SMEM adds the signed immediate and zero-extended operands in 64 bits.
    // Node::Add wraps at 32 bits. Never use it to silently truncate this sum.
    fn offset(&mut self, delta: Option<NodeId>, id: NodeId, mut imm: i64) -> Option<NodeId> {
        let mut variable = None;
        for term in delta.into_iter().chain([id]) {
            if let Node::Const(x) = self.out.nodes[term as usize] {
                imm += i64::from(x);
            } else if let Some(x) = variable {
                // Both terms vary. Prove the whole sum before emitting either Add.
                let max = i64::from(self.upper(x)) + i64::from(self.upper(term)) + imm;
                if imm < 0 || max > i64::from(u32::MAX) {
                    self.fail(Unknown::Overflow);
                    return None;
                }
                // Independent unions would pair offsets from different paths.
                let single = |n| singleton(&self.out.nodes, n, 8);
                if !single(x) || !single(term) {
                    self.fail(Unknown::Limit);
                    return None;
                }
                let sum = self.out.node(Node::Add(x, term));
                if imm == 0 {
                    return Some(sum);
                }
                let k = self.out.node(Node::Const(imm as u32));
                return Some(self.out.node(Node::Add(sum, k)));
            } else {
                variable = Some(term);
            }
        }
        match variable {
            Some(x) if imm == 0 => Some(x),
            Some(x) if imm > 0 && imm <= i64::from(u32::MAX - self.upper(x)) => {
                let k = self.out.node(Node::Const(imm as u32));
                Some(self.out.node(Node::Add(x, k)))
            }
            None if u32::try_from(imm).is_ok() => Some(self.out.node(Node::Const(imm as u32))),
            _ => {
                self.fail(Unknown::Overflow);
                None
            }
        }
    }
}

// At most one value per draw, including the slot of any intermediate view.
fn singleton(nodes: &[Node], id: NodeId, depth: usize) -> bool {
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    let one = |n| singleton(nodes, n, depth);
    match nodes[id as usize] {
        Node::Const(_) | Node::RootConstant { .. } => true,
        Node::Load { buffer, offset } => {
            one(offset)
                && match buffer {
                    Buffer::Root { .. } => true,
                    Buffer::View(
                        Descriptor::Heap { offset } | Descriptor::Table { offset, .. },
                    ) => one(offset),
                }
        }
        Node::Add(x, y)
        | Node::Mul(x, y)
        | Node::Shl(x, y)
        | Node::Shr(x, y)
        | Node::And(x, y)
        | Node::Or(x, y) => one(x) && one(y),
        // one value per value of the count; paired with another set it stays exact when that
        // one has a single value, and a superset otherwise
        Node::Bound { count, .. } => one(count),
        Node::Union(_) | Node::Unknown(_) => false,
    }
}

/// A value no member of the set `id` exceeds (`u32::MAX` when nothing better is proved).
/// A shift or product that would lose bits gives `u32::MAX`: those results are flagged
/// `Overflow` by the evaluator, never relied on here.
fn upper_bound(nodes: &[Node], id: NodeId, depth: usize) -> u32 {
    let Some(depth) = depth.checked_sub(1) else {
        return u32::MAX;
    };
    let up = |n: NodeId| upper_bound(nodes, n, depth);
    let konst = |n: NodeId| match nodes[n as usize] {
        Node::Const(k) => Some(k),
        _ => None,
    };
    match &nodes[id as usize] {
        Node::Const(k) => *k,
        Node::And(x, y) => up(*x).min(up(*y)),
        Node::Or(x, y) => {
            let top = up(*x).max(up(*y));
            u32::MAX.checked_shr(top.leading_zeros()).unwrap_or(0)
        }
        Node::Add(x, y) => up(*x).saturating_add(up(*y)),
        Node::Mul(x, y) => up(*x).saturating_mul(up(*y)),
        Node::Shl(x, n) => match konst(*n) {
            Some(n) if n < 32 => {
                let x = up(*x);
                if x.leading_zeros() >= n {
                    x << n
                } else {
                    u32::MAX
                }
            }
            _ => u32::MAX,
        },
        Node::Shr(x, n) => up(*x) >> konst(*n).map_or(0, |n| n & 31),
        Node::Union(members) => members.iter().map(|m| up(*m)).max().unwrap_or(0),
        Node::Bound { max, .. } => max.saturating_sub(1),
        _ => u32::MAX,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    const FIELDS: [u32; 6] = [0, 4, 16, 20, 24, 32];

    // Small GFX10 programs with the window's layout. s10 holds a byte
    // offset, s6 copies the heap, s[12:15] is the sampler (never an image).
    fn sample(words: Vec<u32>) -> Recipes {
        sample_with_tail(words, &[])
    }

    fn sample_with_tail(mut words: Vec<u32>, tail: &[u32]) -> Recipes {
        words.extend([
            0xbe86030f, 0xbe870380, // s6 = s15, s7 = 0
            0xf40c0003, 0x14000000, // s_load_dwordx8 s[0:7], s[6:7], s10
            0xf0800f08, 0x00600402, // image_sample v[4:7], v[2:3], s[0:7], s[12:15]
        ]);
        words.extend_from_slice(tail);
        words.push(0xbf810000);
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let regs = EntryRegs::new().with_sgprs(8..16).with_vgprs(0..8);
        let f = ir::build(&code, 0, true, &regs).unwrap();
        let row = |root_type, root_slot, first_user_dword, user_sgprs| RootLayout {
            root_type,
            root_slot,
            first_user_dword,
            user_sgprs,
            table_offset: 0,
            base_register: 0,
        };
        let layout = [row(3, 0, 8, 1), row(0, 4, 13, 2), row(5, 0, 15, 1)];
        Trace::new(&f, &layout, 0).images(&[])
    }

    // Only count fields actually reaching a heap image, through the right
    // view and byte address. An unrelated load left in the DAG proves nothing.
    fn fields(r: &Recipes) -> BTreeSet<u32> {
        let node = |i: NodeId| &r.nodes[i as usize];
        let record = Node::RootConstant { param: 4, dword: 1 };
        let mut found = BTreeSet::new();
        for &image in &r.images {
            let Descriptor::Heap { offset } = image else {
                continue;
            };
            let &Node::Shl(index, n) = node(offset) else {
                continue;
            };
            if node(n) != &Node::Const(5) {
                continue;
            }
            let &Node::Load {
                buffer:
                    Buffer::View(Descriptor::Table {
                        param: 0,
                        offset: view,
                    }),
                offset: address,
            } = node(index)
            else {
                continue;
            };
            if node(view) != &Node::Const(0xa80) {
                continue;
            }
            if node(address) == &record {
                found.insert(0);
            } else if let &Node::Add(x, y) = node(address) {
                for (a, b) in [(x, y), (y, x)] {
                    if node(a) == &record {
                        if let &Node::Const(k) = node(b) {
                            found.insert(k);
                        }
                    }
                }
            }
        }
        found
    }

    fn field(k: u32) -> Recipes {
        sample(vec![
            0xbe890380, // s9 = 0
            0xf4080004,
            0xfa000a80,                    // s_load_dwordx4 s[0:3], s[8:9], 0xa80
            0x810a000e | ((128 + k) << 8), // s_add_i32 s10, s14, k
            0xf4200100,
            0x14000000, // s_buffer_load_dword s4, s[0:3], s10
            0x8f0a8504, // s_lshl_b32 s10, s4, 5
        ])
    }

    #[test]
    fn upper_bound_follows_masks_shifts_and_sums() {
        let mut r = Recipes::default();
        let load = r.node(Node::Load {
            buffer: Buffer::Root { param: 0 },
            offset: 0,
        });
        let k = |r: &mut Recipes, v| r.node(Node::Const(v));
        let (c16, c5, c4, cffff) = (k(&mut r, 16), k(&mut r, 5), k(&mut r, 4), k(&mut r, 0xffff));
        let hi = r.node(Node::Shr(load, c16));
        let masked = r.node(Node::And(load, cffff));
        let scaled = r.node(Node::Shl(masked, c5));
        let sum = r.node(Node::Add(hi, c4));
        let wide = r.node(Node::Shl(load, c5));
        let either = r.node(Node::Union(vec![hi, c4]));
        let or = r.node(Node::Or(masked, c4));
        let up = |id| upper_bound(&r.nodes, id, 8);
        assert_eq!(up(load), u32::MAX);
        assert_eq!(up(hi), 0xffff);
        assert_eq!(up(scaled), 0xffff << 5);
        assert_eq!(up(sum), 0xffff + 4);
        assert_eq!(up(wide), u32::MAX, "a shift that loses bits proves nothing");
        assert_eq!(up(either), 0xffff);
        assert_eq!(up(or), 0xffff);
        assert_eq!(upper_bound(&r.nodes, sum, 1), u32::MAX, "depth cap");
    }

    #[test]
    fn smem_proves_both_variable_terms_and_the_immediate() {
        let r = sample(vec![
            0x870bc00d, // s11 = s13 & 64
            0x800f0b0f, // s15 = heap + s11
            0x870aa00e, // s10 = s14 & 32
        ]);
        assert!(r.unknown.is_empty(), "{r:?}");
        let [Descriptor::Heap { offset }] = r.images[..] else {
            panic!("{r:?}")
        };
        assert!(matches!(r.nodes[offset as usize], Node::Add(..)));
        assert_eq!(upper_bound(&r.nodes, offset, 8), 96);

        let code = 0xbf810000u32.to_le_bytes();
        let f = ir::build(&code, 0, true, &EntryRegs::new()).unwrap();
        let mut t = Trace::new(&f, &[], 0);
        let x = t.out.node(Node::RootConstant { param: 0, dword: 0 });
        let mask = t.out.node(Node::Const(31));
        let y = t.out.node(Node::And(x, mask));
        let room = i64::from(u32::MAX) - 62;
        let sum = t.offset(Some(y), y, room).unwrap();
        assert_eq!(t.upper(sum), u32::MAX);
        assert!(t.out.unknown.is_empty());
        assert_eq!(t.offset(Some(y), y, room + 1), None);
        assert_eq!(t.offset(Some(x), y, 0), None);
        assert_eq!(t.offset(Some(y), y, -1), None);
        assert_eq!(t.out.unknown, [Unknown::Overflow]);
        let either = t.out.node(Node::Union(vec![y, mask]));
        assert_eq!(t.offset(Some(y), either, 0), None);
        assert!(t.out.unknown.contains(&Unknown::Limit));
    }

    #[test]
    fn the_worker_publishes_after_the_request_and_not_before() {
        let hash = 0x918_0000_0000_0001;
        assert!(ready(hash).is_none());
        request(hash, "pixel", b"not a program");
        request(hash, "pixel", b"not a program");
        let start = std::time::Instant::now();
        let r = loop {
            if let Some(r) = ready(hash) {
                break r;
            }
            assert!(start.elapsed().as_secs() < 10, "never published");
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(r.unknown, [Unknown::NoRecipe]);
        // a later pipeline with the same blob asks again: the answer stays
        request(hash, "pixel", b"not a program");
        assert!(ready(hash).is_some());
    }

    #[test]
    fn material_index_stays_a_view_load_for_the_draw_write_check() {
        for k in FIELDS {
            let r = field(k);
            assert!(r.unknown.is_empty(), "{r:?}");
            assert_eq!(fields(&r), BTreeSet::from([k]), "{r:?}");
        }
    }

    #[test]
    fn gpu_written_index_makes_the_same_recipe_incomplete() {
        use super::super::{
            residency::Heap,
            rootblock::RootArgs,
            tex_plan::{evaluate, Draw, World, Written},
        };

        const HEAP: u64 = 0x10000;
        const BUFFER: u64 = 0x50000;
        struct Memory;
        impl World for Memory {
            fn buffer(&self, slot: u64) -> Result<(u64, u64), Unknown> {
                assert_eq!(slot, HEAP + 0xa80);
                Ok((BUFFER, 128))
            }
            fn dword(&self, address: u64) -> Option<u32> {
                assert_eq!(address, BUFFER + 64 + 16);
                Some(7)
            }
            fn view(&self, slot: u64) -> Result<u32, Unknown> {
                assert_eq!(slot, HEAP + 32 * 7);
                Ok(99)
            }
        }

        let r = field(16);
        let mut args = RootArgs::default();
        args.tables.insert(0, HEAP);
        args.constants.insert(4, vec![0, 64]);
        let heaps = [Heap::new(HEAP, 256)];
        let draw = Draw {
            args: &args,
            heaps: &heaps,
        };
        let mut writes = Written::default();
        let mut budget = 100;
        let stable = evaluate(&r, &draw, &Memory, &writes, &mut budget);
        assert!(stable.why.is_empty());
        assert_eq!(stable.views, [(HEAP + 32 * 7, 99)]);
        writes.add(BUFFER + 64 + 16, 4);
        let changed = evaluate(&r, &draw, &Memory, &writes, &mut budget);
        assert!(changed.why.has(Unknown::GpuWritten));
    }

    #[test]
    fn both_arms_of_a_phi_and_a_select() {
        for words in [
            vec![
                0xbf06800e, // s_cmp_eq_u32 s14, 0
                0xbf850002, 0xbe8a0380, 0xbf820001, 0xbe8a03a0, // s10 = 0 or 32
            ],
            vec![0xbf06800e, 0x850aa080], // s_cselect_b32 s10, 0, 32
        ] {
            let r = sample(words);
            assert!(r.unknown.is_empty(), "{r:?}");
            let [Descriptor::Heap { offset }] = r.images.as_slice() else {
                panic!("{r:?}")
            };
            let Node::Union(ids) = &r.nodes[*offset as usize] else {
                panic!("{r:?}")
            };
            let values: BTreeSet<_> = ids
                .iter()
                .map(|&id| match r.nodes[id as usize] {
                    Node::Const(x) => x,
                    _ => panic!("{r:?}"),
                })
                .collect();
            assert_eq!(values, BTreeSet::from([0, 32]));
        }
    }

    #[test]
    fn loop_image_keeps_iterations_separate_and_requires_the_exact_guard() {
        let run = |cmp, branch| {
            sample_with_tail(
                vec![
                    0xbe8b0380, // s11 = 0
                    0x800a0b0b, // loop: s10 = s11 + s11
                    0x8f0a840a, // s10 <<= 4
                ],
                &[0x800b810b, cmp, branch], // ++s11; compare; branch to loop
            )
        };
        for (cmp, branch) in [(0xbf0a840b, 0xbf85fff5), (0xbf09840b, 0xbf84fff5)] {
            let r = run(cmp, branch);
            assert!(r.unknown.is_empty(), "{r:?}");
            let offsets: Vec<_> = r
                .images
                .iter()
                .map(|d| {
                    let Descriptor::Heap { offset } = *d else {
                        panic!("{r:?}")
                    };
                    assert!(singleton(&r.nodes, offset, 8));
                    upper_bound(&r.nodes, offset, 8)
                })
                .collect();
            assert_eq!(offsets, [0, 32, 64, 96]);
        }
        assert_eq!(run(0xbf0a880b, 0xbf85fff5).images.len(), 8);
        for cmp in [0xbf0a890b, 0xbf09840b] {
            // 9, inverted
            let r = run(cmp, 0xbf85fff5);
            assert!(r.unknown.contains(&Unknown::Cycle), "{r:?}");
        }
    }

    #[test]
    fn loop_bounded_by_a_value_read_at_run_time_gives_one_bounded_slot() {
        let run = |cmp| {
            sample_with_tail(
                vec![
                    0xbe8b0380, // s11 = 0
                    0x800a0b0b, // loop: s10 = s11 + s11
                    0x8f0a840a, // s10 <<= 4
                ],
                &[0x800b810b, cmp, 0xbf85fff5], // ++s11; compare; branch to loop
            )
        };
        // s11 < s14, the second dword of the root constants at parameter 4
        let r = run(0xbf0a0e0b);
        assert!(r.unknown.is_empty(), "{r:?}");
        let [Descriptor::Heap { offset }] = r.images[..] else {
            panic!("{r:?}")
        };
        assert_eq!(upper_bound(&r.nodes, offset, 8), 7 * 2 * 16);
        let bound = r
            .nodes
            .iter()
            .find_map(|n| match *n {
                Node::Bound { count, max } => Some((r.nodes[count as usize].clone(), max)),
                _ => None,
            })
            .expect("a bound");
        assert_eq!(bound, (Node::RootConstant { param: 4, dword: 1 }, 8));
        // a bound that is not a value of the program (s13 is the first constant, s9 nothing)
        let r = run(0xbf0a090b);
        assert!(r.unknown.contains(&Unknown::Cycle), "{r:?}");
    }

    #[test]
    fn loop_keeps_the_entry_value_and_reports_the_back_edge() {
        // s10 = 0; do { s10 += 1 } while s10 < 4
        let r = sample(vec![0xbe8a0380, 0x800a810a, 0xbf0a840a, 0xbf85fffd]);
        assert!(r.unknown.contains(&Unknown::Cycle), "{r:?}");
        assert_eq!(r.images.len(), 1);
    }

    #[test]
    fn unbound_input_cannot_be_a_known_index() {
        let r = sample(vec![]); // s10 is an argument without a layout entry
        assert!(r.images.is_empty());
        assert_eq!(r.unknown, [Unknown::Dependency]);
    }

    fn corpus() -> impl Iterator<Item = (u64, Vec<u8>)> {
        let dir = std::env::var_os("NATIV64_SHADER_CORPUS").expect("set NATIV64_SHADER_CORPUS");
        let mut seen = BTreeSet::new();
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "dxbc"))
            .filter_map(move |p| {
                let blob = std::fs::read(p).unwrap();
                let hash = shader::fnv1a64(&blob);
                seen.insert(hash).then_some((hash, blob))
            })
    }

    #[test]
    #[ignore = "requires both original pass 6667 blobs in NATIV64_SHADER_CORPUS"]
    fn pass_6667() {
        let mut pair = BTreeSet::new();
        for (hash, blob) in corpus() {
            let stage = match hash {
                0x6494_81af_d347_47db => "mesh",
                0x3847_97cb_3a5c_9472 => "pixel",
                _ => continue,
            };
            let r = recipes(&blob, stage);
            assert!(!r.unknown.contains(&Unknown::NoRecipe), "{stage}");
            if stage == "pixel" {
                assert_eq!(fields(&r), BTreeSet::from(FIELDS), "{r:?}");
            }
            eprintln!(
                "{stage} {hash:016x}: {} images, {:?}",
                r.images.len(),
                r.unknown
            );
            pair.insert(stage);
        }
        assert_eq!(pair, BTreeSet::from(["mesh", "pixel"]));
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    enum Class {
        Full,
        Partial,
        Unknown,
        Empty,
    }

    /// `NATIV64_DRAWN`: files of `<stage> <hash>` lines (the programs a replay really drew),
    /// separated by `:`, to weigh the coverage by what the title draws.
    fn drawn_sets() -> Vec<(String, BTreeSet<u64>)> {
        let Some(paths) = std::env::var_os("NATIV64_DRAWN") else {
            return Vec::new();
        };
        std::env::split_paths(&paths)
            .map(|path| {
                let text = std::fs::read_to_string(&path).unwrap();
                let hashes = text
                    .lines()
                    .filter_map(|l| u64::from_str_radix(l.split_whitespace().nth(1)?, 16).ok())
                    .collect();
                (path.display().to_string(), hashes)
            })
            .collect()
    }

    #[test]
    #[ignore = "requires NATIV64_SHADER_CORPUS"]
    fn corpus_coverage() {
        // Static coverage only. Count each reason once per program. The
        // draw evaluator can still reject a load (e.g. GPU-written memory).
        let mut programs = Vec::new();
        let mut why = BTreeMap::<Unknown, usize>::new();
        // smallest blob per reason that is the program's only reason
        let mut example = BTreeMap::<Unknown, (usize, u64, String)>::new();
        for (hash, blob) in corpus() {
            let stage = shader::parse(&blob)
                .map(|p| p.kind.name())
                .unwrap_or_default();
            let start = std::time::Instant::now();
            let r = recipes(&blob, &stage);
            let took = start.elapsed();
            let class = match (r.images.is_empty(), r.unknown.is_empty()) {
                (false, true) => Class::Full,
                (false, false) => Class::Partial,
                (true, false) => Class::Unknown,
                (true, true) => Class::Empty,
            };
            for reason in &r.unknown {
                *why.entry(*reason).or_default() += 1;
            }
            if let [only] = r.unknown[..] {
                let best = example
                    .entry(only)
                    .or_insert((usize::MAX, 0, String::new()));
                if blob.len() < best.0 {
                    *best = (blob.len(), hash, stage.to_string());
                }
            }
            programs.push((hash, stage.to_string(), class, r.unknown.clone(), took));
        }
        let count = |class: Class| programs.iter().filter(|p| p.2 == class).count();
        let total = programs.len();
        assert!(total > 0, "empty corpus");
        eprintln!(
            "material_reach programs={total} full={} partial={} unknown={} no_recipe_needed={} reasons={why:?}",
            count(Class::Full),
            count(Class::Partial),
            count(Class::Unknown),
            count(Class::Empty),
        );
        let mut times: Vec<_> = programs.iter().map(|p| p.4).collect();
        times.sort();
        let sum: std::time::Duration = times.iter().sum();
        eprintln!(
            "material_reach time total={sum:?} p50={:?} p95={:?} p99={:?} max={:?}",
            times[total / 2],
            times[total * 95 / 100],
            times[total * 99 / 100],
            times[total - 1],
        );
        let mut slow: Vec<_> = programs.iter().collect();
        slow.sort_by_key(|p| std::cmp::Reverse(p.4));
        for p in slow.iter().take(10) {
            eprintln!(
                "material_reach slow {} {:016x} {:?} {:?} {:?}",
                p.1, p.0, p.4, p.2, p.3
            );
        }
        for (reason, (len, hash, stage)) in &example {
            eprintln!(
                "material_reach example {reason:?}: {stage} {hash:016x} ({len} bytes), only reason"
            );
        }
        for (name, drawn) in drawn_sets() {
            let mut by = BTreeMap::<Class, usize>::new();
            let mut reasons = BTreeMap::<Unknown, usize>::new();
            let mut time = std::time::Duration::ZERO;
            let mut seen = 0;
            for p in programs.iter().filter(|p| drawn.contains(&p.0)) {
                seen += 1;
                *by.entry(p.2).or_default() += 1;
                time += p.4;
                for reason in &p.3 {
                    *reasons.entry(*reason).or_default() += 1;
                }
            }
            eprintln!(
                "material_reach drawn {name}: listed={} in_corpus={seen} {by:?} reasons={reasons:?} time={time:?}",
                drawn.len()
            );
        }
    }

    #[test]
    #[ignore = "diagnostic: NATIV64_DUMP_BLOBS=<blob files separated by :>"]
    fn dump_ir() {
        let paths = std::env::var_os("NATIV64_DUMP_BLOBS").expect("set NATIV64_DUMP_BLOBS");
        for path in std::env::split_paths(&paths) {
            let blob = std::fs::read(&path).unwrap();
            let p = shader::parse(&blob).unwrap();
            let rec = p.record().unwrap();
            let code = io::stage_code(&p, rec);
            let f = ir::build(
                &code,
                gfx10::ENTRY,
                rec.wave32(),
                &EntryRegs::from_stage(rec),
            )
            .unwrap();
            eprintln!("=== {}\n{f}", path.display());
            eprintln!("{:#?}", recipes(&blob, &p.kind.name()));
        }
    }
}
