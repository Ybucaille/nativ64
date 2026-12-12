//! `image_bvh_intersect_ray` / `image_bvh64_intersect_ray` in SPIR-V: the RDNA2 test of one ray
//! against one node of a bounding volume hierarchy that the program built in its own memory. Its
//! node layout is not one a host acceleration structure can be made from, so the node is read
//! and tested here.
//!
//! The operands are the node pointer (two dwords in the 64-bit form), the ray's extent, origin,
//! direction and inverse direction. The descriptor is four dwords: the base address in 256-byte
//! units (40 bits), box sorting in bit 63, box growing in bits 55:62, the triangle return mode in
//! bit 120. A node is at `base + (pointer >> 3) * 64`, its kind in the pointer's low 3 bits:
//!
//! - 0-3: triangle 0-3 of a triangle node (five vertices of 3 floats at dword 0; the dword at
//!   byte 60 holds one byte per triangle naming the vertices barycentrics I and J weigh). The
//!   result is the hit distance numerator, its denominator, and the numerators of I and J; a
//!   miss is `[inf, 1, 0, 0]`. The test is the watertight one (Woop, Benthin, Wald 2013).
//! - 4, 5: a box node: 4 child pointers, then 4 boxes (min xyz, max xyz) of 16-bit or 32-bit
//!   floats. The result is the pointers of the children the ray enters before its extent,
//!   nearest first with box sorting, `0xffff_ffff` for the rest.
//! - 6, 7: not read; all four dwords are `0xffff_ffff`.
//!
//! The arithmetic follows the public software version of the instruction in AMD's open-source
//! ray tracing library; the float operations are not contracted.
//!
//! The title's ray tracing is off unless `NATIV64_TITLE_RT=1` ([`title_rt`]): nothing builds its
//! structures, so no node is read and every ray misses (a box names no child, anything else is
//! the triangle miss). The ray passes then end on their first node and write what they write for
//! a ray that hit nothing: unshadowed, unoccluded.

use spirv::GlslStd450Op as GL;
use spirv::{Decoration, Op, StorageClass};

use super::{Gen, Opd, Tr, R};
use crate::shader::ir::{Src, ValDef};
use crate::shader::spirv::alu::{Backend, Ctx, Unsupported};
use crate::shader::spirv::SpirvError;

/// Dwords of the largest node read (a box node of 32-bit floats).
const NODE_WORDS: u32 = 28;
const NONE: u32 = u32::MAX;

/// The node vertices of triangle 0-3, 4 bits each: first, I's, J's before the id byte.
const VERTEX_MAPS: [u32; 4] = [0x210, 0x231, 0x432, 0x042];

/// `NATIV64_TITLE_RT=1`: the node tests read the title's structures. Part of the translation:
/// the translation cache keys on it.
pub(crate) fn title_rt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_TITLE_RT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATIV64_TITLE_RT").as_deref() == Ok("1"))
}

#[cfg(test)]
thread_local! {
    /// The tests' way to translate with the title's ray tracing on or off.
    pub(crate) static TEST_TITLE_RT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn refuse<T>(what: &str) -> R<T> {
    Err(SpirvError::Unsupported(Unsupported {
        chunk: 9,
        op: format!("image_bvh_intersect_ray {what}"),
    }))
}

impl<'a> Tr<'a> {
    /// The constant an SGPR operand holds, when its definition is a move of one.
    fn scalar_constant(&self, s: &Src) -> Option<u32> {
        match s {
            Src::Const(c) => Some(*c),
            Src::Val(v) => {
                let ValDef::Inst { block, index } = self.f.vals[v.0 as usize].def else {
                    return None;
                };
                let i = &self.f.blocks[block].insts[index];
                let [src] = i.srcs.first()?.as_slice() else {
                    return None;
                };
                let Src::Const(c) = src else {
                    return None;
                };
                match i.instr.name() {
                    "s_mov_b32" => Some(*c),
                    "s_brev_b32" => Some(c.reverse_bits()),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn exact(&mut self, op: Op, a: u32, b: u32) -> u32 {
        let t = self.g.t_f32();
        let r = self.g.op(op, t, &[a, b]);
        self.g.m.decorate(r, Decoration::NoContraction, &[]);
        r
    }

    fn glsl2(&mut self, what: GL, a: u32, b: u32) -> u32 {
        let t = self.g.t_f32();
        self.g.ext(t, what, &[a, b])
    }

    fn cmpf(&mut self, op: Op, a: u32, b: u32) -> u32 {
        let t = self.g.t_bool();
        self.g.op(op, t, &[a, b])
    }

    fn logic(&mut self, op: Op, a: u32, b: u32) -> u32 {
        let t = self.g.t_bool();
        self.g.op(op, t, &[a, b])
    }

    fn pick_f(&mut self, c: u32, a: u32, b: u32) -> u32 {
        let t = self.g.t_f32();
        self.g.op(Op::Select, t, &[c, a, b])
    }

    fn kf(&mut self, v: f32) -> u32 {
        let k = self.g.k(v.to_bits());
        self.g.as_f32(k)
    }

    /// `pointer to node_words[n]`, `n` an id.
    fn node_slot(&mut self, words: u32, n: u32) -> u32 {
        let tu = self.g.t_u32();
        let p = self.g.t_ptr(StorageClass::Function, tu);
        self.g.op(Op::AccessChain, p, &[words, n])
    }

    fn node_word(&mut self, words: u32, n: u32) -> u32 {
        let n = self.g.k(n);
        self.node_word_at(words, n)
    }

    fn node_word_at(&mut self, words: u32, n: u32) -> u32 {
        let at = self.node_slot(words, n);
        let tu = self.g.t_u32();
        self.g.load(tu, at)
    }

    fn read_node_words(&mut self, words: u32, node: u32, from: u32, to: u32) {
        for n in from..to {
            let a = self.add_k64(node, 4 * u64::from(n));
            let v = self.bda_u32(a);
            let k = self.g.k(n);
            let at = self.node_slot(words, k);
            self.g.store(at, v);
        }
    }

    pub(super) fn image_bvh(&mut self, c: &Ctx<Gen>) -> R<Option<Vec<Opd<Gen>>>> {
        let i = &c.inst.instr;
        let wide = i.name() == "image_bvh64_intersect_ray";
        let m = i.img;
        if m.a16 || m.d16 || m.tfe || m.lwe || m.dmask != 0xf || c.inst.dsts.len() != 4 {
            return refuse("with 16-bit operands or a partial result");
        }
        let naddr = if wide { 12 } else { 11 };
        if c.srcs.len() != 2 || c.srcs[0].len() != naddr || c.srcs[1].len() != 4 {
            return refuse("with unexpected operands");
        }
        if !title_rt() {
            return Ok(Some(self.bvh_miss(c)));
        }
        let rsrc = &c.inst.srcs[1];
        let word1 = self.scalar_constant(&rsrc[1]);
        let word3 = self.scalar_constant(&rsrc[3]);
        if !word1.is_some_and(|w| w & 0x7f80_0000 == 0) {
            return refuse("on a descriptor with box growing, or one not built from constants");
        }
        // bit 120: barycentrics rather than a triangle id and a hit status
        if !word3.is_some_and(|w| w & (1 << 24) != 0) {
            return refuse("on a descriptor that returns triangle ids, or one not proved");
        }
        let sort = word1.is_some_and(|w| w & (1 << 31) != 0);

        let ops: Vec<u32> = c.srcs[0].iter().map(|&o| self.bits_of(o)).collect();
        let desc: Vec<u32> = c.srcs[1].iter().map(|&o| self.bits_of(o)).collect();
        let tu = self.g.t_u32();
        let tb = self.g.t_bool();
        let t64 = self.t64();
        let ray: Vec<u32> = ops[naddr - 10..]
            .iter()
            .map(|&v| self.g.as_f32(v))
            .collect();
        let extent = ray[0];
        let origin = [ray[1], ray[2], ray[3]];
        let direction = [ray[4], ray[5], ray[6]];
        let inverse = [ray[7], ray[8], ray[9]];

        let pointer = ops[0];
        let seven = self.g.k(7);
        let kind = self.g.op(Op::BitwiseAnd, tu, &[pointer, seven]);
        let six = self.g.k(6);
        let pair = self.g.op(Op::BitwiseAnd, tu, &[pointer, six]);
        let four = self.g.k(4);
        let five = self.g.k(5);
        let is_box = self.g.op(Op::IEqual, tb, &[pair, four]);
        let is_wide_box = self.g.op(Op::IEqual, tb, &[kind, five]);
        let is_triangle = self.g.op(Op::ULessThan, tb, &[kind, four]);
        let reads = self.logic(Op::LogicalOr, is_box, is_triangle);
        let reads = self.and(reads, c.active);

        // the node's address
        let byte = self.g.k(0xff);
        let base_hi = self.g.op(Op::BitwiseAnd, tu, &[desc[1], byte]);
        let base = self.join64(desc[0], base_hi);
        let eight = self.g.k(8);
        let base = self.g.op(Op::ShiftLeftLogical, t64, &[base, eight]);
        let thirty_two = self.g.k(32);
        let high = self.g.op(Op::ShiftRightLogical, t64, &[base, thirty_two]);
        let high = self.g.op(Op::UConvert, tu, &[high]);
        let high = self.sext48_hi(high);
        let low = self.g.op(Op::UConvert, tu, &[base]);
        let base = self.join64(low, high);
        let ptr_hi = if wide { ops[1] } else { self.g.k(0) };
        let p = self.join64(pointer, ptr_hi);
        let three = self.g.k(3);
        let p = self.g.op(Op::ShiftRightLogical, t64, &[p, three]);
        let p = self.g.op(Op::ShiftLeftLogical, t64, &[p, six]);
        let node = self.add64(base, p);

        let len = self.g.k(NODE_WORDS);
        let array = self.g.m.global(Op::TypeArray, None, &[tu, len]);
        let pa = self.g.t_ptr(StorageClass::Function, array);
        let words = self.g.m.id();
        self.g.local(pa, words, None);
        let zero = self.g.k(0);
        for n in 0..NODE_WORDS {
            let k = self.g.k(n);
            let at = self.node_slot(words, k);
            self.g.store(at, zero);
        }
        self.guarded(Some(reads), |t| {
            t.read_node_words(words, node, 0, 16);
            let wide_read = t.and(is_wide_box, c.active);
            t.guarded(Some(wide_read), |t| {
                t.read_node_words(words, node, 16, NODE_WORDS);
                Ok(())
            })
        })?;

        let boxes = self.bvh_boxes(words, is_wide_box, extent, origin, inverse, sort);
        let triangle = self.bvh_triangle(words, kind, origin, direction, inverse);
        let none = self.g.k(NONE);
        let mut out = Vec::with_capacity(4);
        for k in 0..4 {
            let leaf = self.g.select(is_triangle, triangle[k], none);
            let r = self.g.select(is_box, boxes[k], leaf);
            out.push(self.lane_result(c, k, r));
        }
        Ok(Some(out))
    }

    /// The answer of a ray that hits nothing, from the node's kind alone.
    fn bvh_miss(&mut self, c: &Ctx<Gen>) -> Vec<Opd<Gen>> {
        let tu = self.g.t_u32();
        let tb = self.g.t_bool();
        let (four, six, none) = (self.g.k(4), self.g.k(6), self.g.k(NONE));
        let pointer = self.bits_of(c.srcs[0][0]);
        let pair = self.g.op(Op::BitwiseAnd, tu, &[pointer, six]);
        let is_box = self.g.op(Op::IEqual, tb, &[pair, four]);
        [f32::INFINITY, 1.0, 0.0, 0.0]
            .iter()
            .enumerate()
            .map(|(k, v)| {
                let miss = self.g.k(v.to_bits());
                let r = self.g.select(is_box, none, miss);
                self.lane_result(c, k, r)
            })
            .collect()
    }

    fn join64(&mut self, low: u32, high: u32) -> u32 {
        let t64 = self.t64();
        let (low, high) = (self.zext(low), self.zext(high));
        let thirty_two = self.g.k(32);
        let high = self.g.op(Op::ShiftLeftLogical, t64, &[high, thirty_two]);
        self.g.op(Op::BitwiseOr, t64, &[low, high])
    }

    fn bvh_boxes(
        &mut self,
        words: u32,
        is_wide: u32,
        extent: u32,
        origin: [u32; 3],
        inverse: [u32; 3],
        sort: bool,
    ) -> [u32; 4] {
        // 6 floats per box from dword 4: 32-bit, or 16-bit halves (low half first)
        let mut coords = [0; 24];
        let tu = self.g.t_u32();
        for (n, coord) in coords.iter_mut().enumerate() {
            let n = n as u32;
            let full = self.node_word(words, 4 + n);
            let full = self.g.as_f32(full);
            let dword = self.node_word(words, 4 + n / 2);
            let shift = self.g.k(16 * (n % 2));
            let half = self.g.op(Op::ShiftRightLogical, tu, &[dword, shift]);
            let half = self.g.unpack_half(half);
            let half = self.g.as_f32(half);
            *coord = self.pick_f(is_wide, full, half);
        }
        // the inverse direction held finite, so that an origin on a face makes no NaN
        let (most, least) = (self.kf(f32::MAX), self.kf(-f32::MAX));
        let inverse = inverse.map(|x| {
            let x = self.glsl2(GL::NMax, x, least);
            self.glsl2(GL::NMin, x, most)
        });
        let (none, infinity, fzero) = (self.g.k(NONE), self.kf(f32::INFINITY), self.kf(0.0));
        let tb = self.g.t_bool();
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        for n in 0..4 {
            let b = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let low = self.exact(Op::FSub, b[a], origin[a]);
                let low = self.exact(Op::FMul, low, inverse[a]);
                let high = self.exact(Op::FSub, b[3 + a], origin[a]);
                let high = self.exact(Op::FMul, high, inverse[a]);
                near[a] = self.glsl2(GL::NMin, low, high);
                far[a] = self.glsl2(GL::NMax, low, high);
            }
            let enter = self.glsl2(GL::NMax, near[0], near[1]);
            let enter = self.glsl2(GL::NMax, enter, near[2]);
            let leave = self.glsl2(GL::NMin, far[0], far[1]);
            let leave = self.glsl2(GL::NMin, leave, far[2]);
            let from = self.glsl2(GL::NMax, enter, fzero);
            let through = self.cmpf(Op::FOrdGreaterThanEqual, leave, from);
            let before = self.cmpf(Op::FOrdLessThan, enter, extent);
            // a box whose minimum x is NaN is switched off
            let off = self.g.op(Op::IsNan, tb, &[b[0]]);
            let on = self.g.op(Op::LogicalNot, tb, &[off]);
            let child = self.node_word(words, n as u32);
            let there = self.g.op(Op::INotEqual, tb, &[child, none]);
            let hit = self.logic(Op::LogicalAnd, through, before);
            let hit = self.logic(Op::LogicalAnd, hit, on);
            let hit = self.logic(Op::LogicalAnd, hit, there);
            ids[n] = self.g.select(hit, child, none);
            distances[n] = self.pick_f(hit, enter, infinity);
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.cmpf(Op::FOrdLessThan, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.pick_f(swap, db, da);
                distances[b] = self.pick_f(swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.g.select(swap, ib, ia);
                ids[b] = self.g.select(swap, ia, ib);
            }
        }
        ids
    }

    fn bvh_triangle(
        &mut self,
        words: u32,
        kind: u32,
        origin: [u32; 3],
        direction: [u32; 3],
        inverse: [u32; 3],
    ) -> [u32; 4] {
        let tu = self.g.t_u32();
        let tb = self.g.t_bool();
        let (one, two, three, fifteen) = (self.g.k(1), self.g.k(2), self.g.k(3), self.g.k(15));
        // the triangle's byte of the id dword
        let id = self.node_word(words, 15);
        let shift = self.g.op(Op::ShiftLeftLogical, tu, &[kind, three]);
        let id = self.g.op(Op::ShiftRightLogical, tu, &[id, shift]);
        let vi = self.g.op(Op::BitwiseAnd, tu, &[id, three]);
        let vj = self.g.op(Op::ShiftRightLogical, tu, &[id, two]);
        let vj = self.g.op(Op::BitwiseAnd, tu, &[vj, three]);
        let first = self.g.op(Op::ISub, tu, &[three, vi]);
        let first = self.g.op(Op::ISub, tu, &[first, vj]);
        let first = self.g.op(Op::BitwiseAnd, tu, &[first, three]);
        let zero = self.g.k(0);
        let maps = VERTEX_MAPS.map(|v| self.g.k(v));
        let is0 = self.g.op(Op::IEqual, tb, &[kind, zero]);
        let is1 = self.g.op(Op::IEqual, tb, &[kind, one]);
        let is2 = self.g.op(Op::IEqual, tb, &[kind, two]);
        let map = self.g.select(is2, maps[2], maps[3]);
        let map = self.g.select(is1, maps[1], map);
        let map = self.g.select(is0, maps[0], map);
        // the three vertices relative to the ray's origin
        let p = [first, vi, vj].map(|n| {
            let nibble = self.g.op(Op::ShiftLeftLogical, tu, &[n, two]);
            let vertex = self.g.op(Op::ShiftRightLogical, tu, &[map, nibble]);
            let vertex = self.g.op(Op::BitwiseAnd, tu, &[vertex, fifteen]);
            let at = self.g.op(Op::IMul, tu, &[vertex, three]);
            [0, 1, 2].map(|a| {
                let k = self.g.k(a as u32);
                let at = self.g.op(Op::IAdd, tu, &[at, k]);
                let w = self.node_word_at(words, at);
                let w = self.g.as_f32(w);
                self.exact(Op::FSub, w, origin[a])
            })
        });
        // z is the ray's largest axis, x and y follow in the order that keeps the winding
        let fzero = self.kf(0.0);
        let t = self.g.t_f32();
        let size = direction.map(|d| self.g.ext(t, GL::FAbs, &[d]));
        let xy = self.cmpf(Op::FOrdGreaterThanEqual, size[0], size[1]);
        let xz = self.cmpf(Op::FOrdGreaterThanEqual, size[0], size[2]);
        let yz = self.cmpf(Op::FOrdGreaterThanEqual, size[1], size[2]);
        let z0 = self.logic(Op::LogicalAnd, xy, xz);
        let not_xy = self.g.op(Op::LogicalNot, tb, &[xy]);
        let z1 = self.logic(Op::LogicalAnd, not_xy, yz);
        // component (kz + n) % 3 of q
        let pick = |s: &mut Self, q: [u32; 3], n: usize| {
            let rest = s.pick_f(z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            s.pick_f(z0, q[n % 3], rest)
        };
        let dz = pick(self, direction, 0);
        let backwards = self.cmpf(Op::FOrdLessThan, dz, fzero);
        let axes = |s: &mut Self, q: [u32; 3]| {
            let (x, y) = (pick(s, q, 1), pick(s, q, 2));
            [
                s.pick_f(backwards, y, x),
                s.pick_f(backwards, x, y),
                pick(s, q, 0),
            ]
        };
        let d = axes(self, direction);
        let sz = pick(self, inverse, 0);
        let sx = self.exact(Op::FMul, d[0], sz);
        let sy = self.exact(Op::FMul, d[1], sz);
        let sheared = p.map(|r| {
            let r = axes(self, r);
            let x = self.exact(Op::FMul, sx, r[2]);
            let x = self.exact(Op::FSub, r[0], x);
            let y = self.exact(Op::FMul, sy, r[2]);
            let y = self.exact(Op::FSub, r[1], y);
            let z = self.exact(Op::FMul, sz, r[2]);
            [x, y, z]
        });
        let [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = sheared;
        // p * q - r * s
        let cross = |s: &mut Self, p: u32, q: u32, r: u32, t: u32| {
            let a = s.exact(Op::FMul, p, q);
            let b = s.exact(Op::FMul, r, t);
            s.exact(Op::FSub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |s: &mut Self, op: Op| {
            let a = s.cmpf(op, u, fzero);
            let b = s.cmpf(op, v, fzero);
            let c = s.cmpf(op, w, fzero);
            let a = s.logic(Op::LogicalOr, a, b);
            s.logic(Op::LogicalOr, a, c)
        };
        let behind = any(self, Op::FOrdLessThan);
        let before = any(self, Op::FOrdGreaterThan);
        let outside = self.logic(Op::LogicalAnd, behind, before);
        let inside = self.g.op(Op::LogicalNot, tb, &[outside]);
        let det = self.exact(Op::FAdd, v, w);
        let det = self.exact(Op::FAdd, u, det);
        let t0 = self.exact(Op::FMul, u, az);
        let t1 = self.exact(Op::FMul, v, bz);
        let t0 = self.exact(Op::FAdd, t0, t1);
        let t1 = self.exact(Op::FMul, w, cz);
        let dist = self.exact(Op::FAdd, t0, t1);
        // the distance is not negative: its numerator has the denominator's sign, or is 0
        let front = self.cmpf(Op::FOrdGreaterThan, det, fzero);
        let front_ahead = self.cmpf(Op::FOrdGreaterThanEqual, dist, fzero);
        let front = self.logic(Op::LogicalAnd, front, front_ahead);
        let back = self.cmpf(Op::FOrdLessThan, det, fzero);
        let back_ahead = self.cmpf(Op::FOrdLessThanEqual, dist, fzero);
        let back = self.logic(Op::LogicalAnd, back, back_ahead);
        let ahead = self.logic(Op::LogicalOr, front, back);
        let hit = self.logic(Op::LogicalAnd, inside, ahead);
        let miss = [f32::INFINITY, 1.0, 0.0, 0.0].map(|f| self.g.k(f.to_bits()));
        let out = [dist, det, v, w];
        std::array::from_fn(|n| {
            let bits = self.g.as_bits(out[n]);
            self.g.select(hit, bits, miss[n])
        })
    }
}
