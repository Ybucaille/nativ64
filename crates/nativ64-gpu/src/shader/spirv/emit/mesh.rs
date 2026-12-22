//! The mesh stage (chunk 9b, `docs/shaders.md`): the console runs a mesh program as an NGG
//! group in which thread `i` exports vertex `i` and primitive `i`, after thread 0 has asked for
//! the output space (`s_sendmsg MSG_GS_ALLOC_REQ`, vertex and primitive counts in `m0`).
//! Vulkan wants the counts set once, in uniform control flow, before any output is written, so
//! the program runs as a function that exports into `Private` variables (`m0` into a `Workgroup`
//! one); the entry point then meets the group at a barrier, calls `OpSetMeshOutputsEXT` with
//! the declared maxima (or `m0`'s counts, `Host::mesh_alloc_counts`) and writes the thread's
//! vertex and primitive, primitives that are null or name an unwritten vertex culled.

use std::collections::{BTreeMap, BTreeSet};

use spirv::{BuiltIn, Capability, Decoration, ExecutionMode, Op, StorageClass};

use super::{bad, Gen, SpirvError, Tr, R};
use crate::shader::io::{Class, HalfInput, MeshIo, StageIo};
use crate::shader::ir::{Reg, Src, ValDef};
use crate::shader::spirv::alu::{Backend, Ctx, Unsupported};
use crate::shader::spirv::builder::Module;

/// The message that allocates the group's outputs.
const MSG_GS_ALLOC_REQ: i64 = 9;
/// `exp` targets: the position, the two clip distance vectors, the primitive.
const EXP_POS0: u8 = 12;
const EXP_PRIM: u8 = 20;
const EXP_PARAM0: u8 = 32;
/// A primitive export whose bit 31 is set draws nothing.
const NULL_PRIM: u32 = 0x8000_0000;
/// The one use of the merged wave info (s3) a program is known to make: bits 24 to 27, the
/// wave's index in the group (`s_bfe_u32` offset 24, width 4).
const WAVE_ID_BFE: u32 = 0x4_0018;
const WAVE_ID_SHIFT: u32 = 24;
/// Most vertices and primitives a mesh pipeline may declare here.
const MAX_OUTPUTS: u32 = 256;
const CLIP_SLOTS: u32 = 8;

/// The variables the exports and the allocation go through.
#[derive(Default)]
pub(super) struct MeshState {
    alloc: Option<u32>,
    position: Option<u32>,
    prim: Option<u32>,
    clip: Option<u32>,
    /// Clip distances exported (highest index + 1).
    clips: u32,
    /// Location → `Private` vec4.
    params: BTreeMap<u32, u32>,
}

fn unsupported<T>(op: &str) -> R<T> {
    Err(SpirvError::Unsupported(Unsupported {
        chunk: 9,
        op: op.to_string(),
    }))
}

pub(super) fn exec_modes(m: &MeshIo, module: &mut Module, main: u32) {
    module.exec_mode(main, ExecutionMode::LocalSize, &[m.group_lanes, 1, 1]);
    module.exec_mode(main, ExecutionMode::OutputVertices, &[m.max_vertices]);
    module.exec_mode(
        main,
        ExecutionMode::OutputPrimitivesEXT,
        &[m.max_primitives],
    );
    module.exec_mode(main, ExecutionMode::OutputTrianglesEXT, &[]);
}

impl<'a> Tr<'a> {
    /// The shapes of mesh program the translation does not take, and reads of the merged wave
    /// info it does not provide.
    pub(super) fn check_mesh(&mut self, m: &MeshIo) -> R<()> {
        if m.topology != 2 {
            return unsupported(&format!("a mesh output topology of {}", m.topology));
        }
        if m.per_primitive {
            return unsupported("a per-primitive mesh output");
        }
        let most = m.group_lanes.min(MAX_OUTPUTS);
        if m.max_vertices == 0
            || m.max_primitives == 0
            || m.max_vertices > most
            || m.max_primitives > most
        {
            return unsupported(&format!(
                "a mesh group of {} lanes with {} vertices and {} primitives",
                m.group_lanes, m.max_vertices, m.max_primitives
            ));
        }
        let info = |s: &Src| match s {
            Src::Val(v) => {
                let val = &self.f.vals[v.0 as usize];
                val.reg == Reg::S(3) && matches!(val.def, ValDef::Arg)
            }
            _ => false,
        };
        for i in self.f.blocks.iter().flat_map(|b| &b.insts) {
            if !i.srcs.iter().flatten().any(info) {
                continue;
            }
            let wave_id = i.instr.name() == "s_bfe_u32"
                && i.srcs.get(1).and_then(|s| s.first()) == Some(&Src::Const(WAVE_ID_BFE));
            if !wave_id {
                return unsupported("a merged wave info field other than the wave index");
            }
        }
        Ok(())
    }

    /// s3 at entry: the wave's index in the group, bits 24 to 27 (the rest is not provided,
    /// `check_mesh`).
    pub(super) fn mesh_wave_info(&mut self) -> u32 {
        let tu = self.g.t_u32();
        let i = self.load_builtin(BuiltIn::LocalInvocationIndex, tu);
        let wave = if self.f.wave32 { 5 } else { 6 };
        let (down, up) = (self.g.k(wave), self.g.k(WAVE_ID_SHIFT));
        let w = if self.s.cooperative {
            self.g.load(tu, self.cooperative_wave.unwrap())
        } else {
            self.g.op(Op::ShiftRightLogical, tu, &[i, down])
        };
        self.g.op(Op::ShiftLeftLogical, tu, &[w, up])
    }

    /// v5 at entry: the group's flat index (x fastest **[unverified]**) times its size.
    pub(super) fn mesh_first_vertex(&mut self, m: &MeshIo) -> u32 {
        let tu = self.g.t_u32();
        let v3 = self.g.m.global(Op::TypeVector, None, &[tu, 3]);
        let id = self.load_builtin(BuiltIn::WorkgroupId, v3);
        let num = self.load_builtin(BuiltIn::NumWorkgroups, v3);
        let [x, y, z] = [0, 1, 2].map(|k| self.g.op(Op::CompositeExtract, tu, &[id, k]));
        let [nx, ny] = [0, 1].map(|k| self.g.op(Op::CompositeExtract, tu, &[num, k]));
        let a = self.g.op(Op::IMul, tu, &[ny, z]);
        let b = self.g.op(Op::IAdd, tu, &[y, a]);
        let c = self.g.op(Op::IMul, tu, &[nx, b]);
        let flat = self.g.op(Op::IAdd, tu, &[x, c]);
        let lanes = self.g.k(m.group_lanes);
        self.g.op(Op::IMul, tu, &[flat, lanes])
    }

    /// The `Workgroup` dword that carries `m0` of the allocation request.
    fn mesh_alloc(&mut self) -> u32 {
        if let Some(v) = self.st().mesh.alloc {
            return v;
        }
        let tu = self.g.t_u32();
        let v = self.global(StorageClass::Workgroup, tu);
        self.g.m.name(v, "mesh_alloc");
        self.st().mesh.alloc = Some(v);
        v
    }

    /// `s_sendmsg MSG_GS_ALLOC_REQ`: `m0` is the vertex count and, from bit 12, the primitive
    /// count of the group.
    pub(super) fn mesh_message(&mut self, c: &Ctx<Gen>) -> R<()> {
        let msg = match c.inst.instr.operands.first() {
            Some(&crate::shader::gfx10::Operand::Imm(v)) => i64::from(v),
            _ => return bad("a message without its number"),
        };
        if msg != MSG_GS_ALLOC_REQ {
            return unsupported(&format!("s_sendmsg {msg}"));
        }
        let Some(&(_, m0)) = c.imps.iter().find(|(r, _)| *r == Reg::M0) else {
            return bad("a message without m0");
        };
        let m0 = self.bits_of(m0);
        let var = self.mesh_alloc();
        if self.s.cooperative {
            let index = self.console_index();
            let base = self.selected_base();
            let leader = self.g.icmp(super::ICmp::Eq, index, base);
            self.guarded(Some(leader), |t| {
                t.g.store(var, m0);
                Ok(())
            })?;
        } else {
            self.g.store(var, m0);
        }
        Ok(())
    }

    fn private(&mut self, ty: u32, init: u32, name: &str) -> u32 {
        let p = self.g.t_ptr(StorageClass::Private, ty);
        let v = self.g.m.global_var(p, StorageClass::Private, Some(init));
        self.g.m.name(v, name);
        self.st().vars.push(v);
        v
    }

    fn zeroed(&mut self, ty: u32) -> u32 {
        self.g.m.global(Op::ConstantNull, Some(ty), &[])
    }

    fn mesh_position(&mut self) -> u32 {
        if let Some(v) = self.st().mesh.position {
            return v;
        }
        let v4 = self.vec4(Class::Float);
        let zero = self.zeroed(v4);
        let v = self.private(v4, zero, "mesh_position");
        self.st().mesh.position = Some(v);
        v
    }

    fn mesh_prim(&mut self) -> u32 {
        if let Some(v) = self.st().mesh.prim {
            return v;
        }
        let tu = self.g.t_u32();
        let null = self.g.k(NULL_PRIM);
        let v = self.private(tu, null, "mesh_prim");
        self.st().mesh.prim = Some(v);
        v
    }

    fn float_array(&mut self, n: u32) -> u32 {
        let tf = self.g.t_f32();
        let n = self.g.k(n);
        self.g.m.global(Op::TypeArray, None, &[tf, n])
    }

    fn mesh_clip(&mut self) -> u32 {
        if let Some(v) = self.st().mesh.clip {
            return v;
        }
        let arr = self.float_array(CLIP_SLOTS);
        let zero = self.zeroed(arr);
        let v = self.private(arr, zero, "mesh_clip");
        self.st().mesh.clip = Some(v);
        v
    }

    fn mesh_param(&mut self, location: u32, class: Class) -> u32 {
        if let Some(&v) = self.st().mesh.params.get(&location) {
            return v;
        }
        let v4 = self.vec4(class);
        let zero = self.zeroed(v4);
        let v = self.private(v4, zero, &format!("mesh_param_{location}"));
        self.st().mesh.params.insert(location, v);
        v
    }

    /// Stores the enabled channels into the `Private` vector or array `var`, from `base`.
    fn mesh_store(
        &mut self,
        c: &Ctx<Gen>,
        var: u32,
        base: u32,
        class: Class,
        chans: &[(u32, u32)],
    ) -> R<()> {
        self.guarded(c.active, |t| {
            let ty = if class == Class::Uint {
                t.g.t_u32()
            } else {
                t.g.t_f32()
            };
            let p = t.g.t_ptr(StorageClass::Private, ty);
            for &(ch, bits) in chans {
                let k = t.g.k(base + ch);
                let a = t.g.op(Op::AccessChain, p, &[var, k]);
                let x = if class == Class::Uint {
                    bits
                } else {
                    t.g.as_f32(bits)
                };
                t.g.store(a, x);
            }
            Ok(())
        })
    }

    pub(super) fn mesh_export(
        &mut self,
        c: &Ctx<Gen>,
        m: &MeshIo,
        target: u8,
        chans: &[(u32, u32)],
    ) -> R<()> {
        match target {
            EXP_POS0 => {
                let var = self.mesh_position();
                self.mesh_store(c, var, 0, Class::Float, chans)
            }
            13 | 14 if m.clip => {
                let base = 4 * u32::from(target - 13);
                let var = self.mesh_clip();
                if let Some(&(ch, _)) = chans.last() {
                    let used = &mut self.st().mesh.clips;
                    *used = (*used).max(base + ch + 1);
                }
                self.mesh_store(c, var, base, Class::Float, chans)
            }
            13..=15 => unsupported("exp pos1..3 other than clip distances"),
            EXP_PRIM => {
                let Some(&(_, bits)) = chans.first() else {
                    return bad("a primitive export without its dword");
                };
                let var = self.mesh_prim();
                self.guarded(c.active, |t| {
                    t.g.store(var, bits);
                    Ok(())
                })
            }
            EXP_PARAM0..=63 => {
                let Some(&loc) = m.params.get(&(target - EXP_PARAM0)) else {
                    return Ok(()); // nothing reads this parameter
                };
                for (loc, class, chans) in
                    self.half_exports(loc, m.halves.get(&loc).copied(), chans)
                {
                    let var = self.mesh_param(loc, class);
                    self.mesh_store(c, var, 0, class, &chans)?;
                }
                Ok(())
            }
            _ => unsupported(&format!("exp target {target} in a mesh program")),
        }
    }

    /// An `Output` array of `n` elements of `ty`.
    fn mesh_output(&mut self, ty: u32, n: u32) -> u32 {
        let n = self.g.k(n);
        let arr = self.g.m.global(Op::TypeArray, None, &[ty, n]);
        self.global(StorageClass::Output, arr)
    }

    /// `output[i] = private`.
    fn mesh_copy(&mut self, output: u32, i: u32, ty: u32, private: u32, chan: Option<u32>) {
        let p = self.g.t_ptr(StorageClass::Output, ty);
        let a = self.g.op(Op::AccessChain, p, &[output, i]);
        let x = match chan {
            // one channel of the private vec4
            Some(c) => {
                let from = self.g.t_ptr(StorageClass::Private, ty);
                let c = self.g.k(c);
                let q = self.g.op(Op::AccessChain, from, &[private, c]);
                self.g.load(ty, q)
            }
            None => self.g.load(ty, private),
        };
        self.g.store(a, x);
    }

    /// After the program: the group's counts, then this thread's vertex and primitive.
    pub(super) fn mesh_epilogue(&mut self) -> R<()> {
        let StageIo::Mesh(m) = self.io() else {
            return bad("a mesh epilogue outside a mesh program");
        };
        if self.st().mesh.alloc.is_none() {
            return unsupported("a mesh program that allocates no output");
        }
        self.g.m.capability(Capability::MeshShadingEXT);
        self.g.m.extension("SPV_EXT_mesh_shader");
        let tu = self.g.t_u32();
        let tb = self.g.t_bool();
        let v3 = self.g.m.global(Op::TypeVector, None, &[tu, 3]);
        let v4 = self.vec4(Class::Float);

        // Execution Workgroup, Memory Workgroup, AcquireRelease | WorkgroupMemory
        let (wg, sem) = (self.g.k(2), self.g.k(0x108));
        self.g.op0(Op::ControlBarrier, &[wg, wg, sem]);
        // The counts are the declared maxima: every primitive no lane exports stays null
        // (`mesh_prim`), so the group draws what the console draws without trusting the
        // `Workgroup` copy of `m0` (not zero-initialised, stored by one lane only in cooperative
        // mode). `Host::mesh_alloc_counts` keeps the counts of the request, for A/B runs.
        let (vertices, primitives) = if self.host.mesh_alloc_counts {
            let alloc = self.mesh_alloc();
            let m0 = self.g.load(tu, alloc);
            let (twelve, field) = (self.g.k(12), self.g.k(0xfff));
            let high = self.g.op(Op::ShiftRightLogical, tu, &[m0, twelve]);
            let count = |t: &mut Self, x: u32, max: u32| {
                let x = t.g.op(Op::BitwiseAnd, tu, &[x, field]);
                let max = t.g.k(max);
                let less = t.g.op(Op::ULessThan, tb, &[x, max]);
                t.g.select(less, x, max)
            };
            (
                count(self, m0, m.max_vertices),
                count(self, high, m.max_primitives),
            )
        } else {
            (self.g.k(m.max_vertices), self.g.k(m.max_primitives))
        };
        self.g.op0(Op::SetMeshOutputsEXT, &[vertices, primitives]);

        let i = self.load_builtin(BuiltIn::LocalInvocationIndex, tu);
        let private = self.mesh_position();
        let position = self.mesh_output(v4, m.max_vertices);
        self.g
            .m
            .decorate(position, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
        if self.g.positions {
            self.g.m.decorate(position, Decoration::Invariant, &[]);
        }
        let mut copies = vec![(position, v4, private, None)];
        let locations: BTreeSet<u32> = m
            .params
            .values()
            .copied()
            .chain(m.halves.values().filter_map(|h| match h {
                HalfInput::Interpolated { high } => *high,
                _ => None,
            }))
            .collect();
        for loc in locations {
            let flat = m.halves.get(&loc) == Some(&HalfInput::Flat);
            let class = if flat { Class::Uint } else { Class::Float };
            let private = self.mesh_param(loc, class);
            if let Some(packed) = m.packs.get(&loc) {
                // each channel the pixel stage reads is a scalar at its packed component
                let ty = self.scalar(class);
                for (chan, slot) in packed.iter().enumerate() {
                    let Some((at, comp)) = *slot else { continue };
                    let out = self.mesh_output(ty, m.max_vertices);
                    self.g.m.decorate(out, Decoration::Location, &[at]);
                    self.g
                        .m
                        .decorate(out, Decoration::Component, &[u32::from(comp)]);
                    copies.push((out, ty, private, Some(chan as u32)));
                }
                continue;
            }
            let ty = self.vec4(class);
            let out = self.mesh_output(ty, m.max_vertices);
            self.g.m.decorate(out, Decoration::Location, &[loc]);
            if flat {
                self.g.m.decorate(out, Decoration::Flat, &[]);
            }
            copies.push((out, ty, private, None));
        }
        let clips = self.st().mesh.clips;
        let clip = (clips > 0).then(|| {
            self.g.m.capability(Capability::ClipDistance);
            let ty = self.float_array(clips);
            let out = self.mesh_output(ty, m.max_vertices);
            self.g
                .m
                .decorate(out, Decoration::BuiltIn, &[BuiltIn::ClipDistance as u32]);
            (out, self.mesh_clip())
        });
        let has_vertex = self.g.op(Op::ULessThan, tb, &[i, vertices]);
        self.guarded(Some(has_vertex), |t| {
            for &(out, ty, private, chan) in &copies {
                t.mesh_copy(out, i, ty, private, chan);
            }
            if let Some((out, private)) = clip {
                let tf = t.g.t_f32();
                let from = t.g.t_ptr(StorageClass::Private, tf);
                let to = t.g.t_ptr(StorageClass::Output, tf);
                for k in 0..clips {
                    let k = t.g.k(k);
                    let a = t.g.op(Op::AccessChain, from, &[private, k]);
                    let x = t.g.load(tf, a);
                    let b = t.g.op(Op::AccessChain, to, &[out, i, k]);
                    t.g.store(b, x);
                }
            }
            Ok(())
        })?;

        let indices = self.mesh_output(v3, m.max_primitives);
        self.g.m.decorate(
            indices,
            Decoration::BuiltIn,
            &[BuiltIn::PrimitiveTriangleIndicesEXT as u32],
        );
        let prim = self.mesh_prim();
        let has_primitive = self.g.op(Op::ULessThan, tb, &[i, primitives]);
        self.guarded(Some(has_primitive), |t| {
            let p = t.g.load(tu, prim);
            // three 9-bit indices from bits 0, 10 and 20 (bits 9, 19, 29 are edge flags); a
            // null primitive, or one naming a vertex no lane writes (an index at or past the
            // vertex count, itself at most the group's lanes: `check_mesh`), becomes a
            // degenerate triangle
            let null = t.g.k(NULL_PRIM);
            let bit = t.g.op(Op::BitwiseAnd, tu, &[p, null]);
            let zero = t.g.k(0);
            let mut is_null = t.g.op(Op::INotEqual, tb, &[bit, zero]);
            let mask = t.g.k(0x1ff);
            let corners = [0, 10, 20].map(|at| {
                let at = t.g.k(at);
                let x = t.g.op(Op::ShiftRightLogical, tu, &[p, at]);
                t.g.op(Op::BitwiseAnd, tu, &[x, mask])
            });
            for &c in &corners {
                let past = t.g.op(Op::UGreaterThanEqual, tb, &[c, vertices]);
                is_null = t.g.op(Op::LogicalOr, tb, &[is_null, past]);
            }
            let corners = corners.map(|c| t.g.select(is_null, zero, c));
            let tri = t.g.op(Op::CompositeConstruct, v3, &corners);
            let ptr = t.g.t_ptr(StorageClass::Output, v3);
            let a = t.g.op(Op::AccessChain, ptr, &[indices, i]);
            t.g.store(a, tri);
            Ok(())
        })
    }
}
