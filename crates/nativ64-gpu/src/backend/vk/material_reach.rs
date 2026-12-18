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

struct Trace<'a> {
    f: &'a Func,
    layout: &'a [RootLayout],
    first: u16,
    // None marks the active DFS path. Only completed results are reusable.
    memo: HashMap<Val, Option<Choices>>,
    out: Recipes,
}

impl<'a> Trace<'a> {
    fn new(f: &'a Func, layout: &'a [RootLayout], first: u16) -> Self {
        Self {
            f,
            layout,
            first,
            memo: HashMap::default(),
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
        for i in self.f.blocks.iter().flat_map(|b| &b.insts) {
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
            for (kind, offset) in self.trace(head, 0) {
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
            ValDef::Phi { block, index } => {
                let args = &self.f.blocks[block].phis[index].args;
                self.union(args.iter().map(|&(_, s)| s), depth + 1)
            }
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
        let c = |n: NodeId| match self.out.nodes[n as usize] {
            Node::Const(k) => Some(k),
            _ => None,
        };
        match self.out.nodes[id as usize] {
            Node::And(x, y) => c(x).or_else(|| c(y)).unwrap_or(u32::MAX),
            Node::Shl(_, n) => u32::MAX << c(n).unwrap_or(0),
            Node::Shr(_, n) => u32::MAX >> c(n).unwrap_or(0),
            _ => u32::MAX,
        }
    }

    // SMEM adds the signed immediate and zero-extended operands in 64 bits.
    // Node::Add wraps at 32 bits. Never use it to silently truncate this sum.
    fn offset(&mut self, delta: Option<NodeId>, id: NodeId, mut imm: i64) -> Option<NodeId> {
        let mut variable = None;
        for term in delta.into_iter().chain([id]) {
            match self.out.nodes[term as usize] {
                Node::Const(x) => imm += i64::from(x),
                _ if variable.is_none() => variable = Some(term),
                _ => {
                    self.fail(Unknown::Overflow);
                    return None;
                }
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
