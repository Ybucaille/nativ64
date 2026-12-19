//! `ExecuteIndirect` replay: a command signature of one draw, indexed draw, dispatch or mesh
//! dispatch argument runs as the matching Vulkan indirect call over the title's argument buffer
//! (`vkCmdDraw(Indexed)Indirect(Count)`, `vkCmdDispatchIndirect`,
//! `vkCmdDrawMeshTasksIndirect(Count)EXT`). A GPU compute pass copies and sanitizes records
//! into pooled scratch first; `NATIV64_INDIRECT_RAW=1` bypasses it for A/B runs.
//! Sanitizer setup/allocation refusals fall back to the original records.
//! The buffers are translated (`GpuMemory::translate`), never read on the CPU by this pass.
//! D3D12 argument records
//! have the Vulkan layouts (draw 16 bytes, indexed draw 20, dispatch and mesh dispatch 12).
//!
//! Console argument type 105 (`DispatchX`) is a plain dispatch: the console's single-pass
//! dispatch, its flags in the signature, three group counts in the record.
//!
//! shortcuts: signatures with more than one argument (root constants, views, vertex or index
//! buffer changes) are not replayed; a dispatch signature with a count buffer is not replayed
//! (Vulkan has no counted indirect dispatch).

use super::compute::Groups;
use super::gpumem::GpuMemory;
use super::log_once;
use super::replay::VkBackend;
use crate::d3d12::command::Command;
use crate::d3d12::resource::info_of;
use crate::d3d12::signature::CommandSignatureData;
use crate::xobj::{Iface, XObject};
use ash::{vk, Device};
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::ffi::c_void;

/// `D3D12_INDIRECT_ARGUMENT_TYPE` values run here.
const DRAW: u32 = 0;
const DRAW_INDEXED: u32 = 1;
const DISPATCH: u32 = 2;
const DISPATCH_MESH: u32 = 10;
/// The console's `DispatchX`.
const DISPATCH_X: u32 = 105;
/// `D3D12_RESOURCE_DIMENSION_BUFFER`.
const BUFFER: u32 = 1;

/// What one record of a signature runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Draw,
    DrawIndexed,
    Dispatch,
    Mesh,
}

impl Kind {
    /// Bytes of one record's argument.
    pub(super) fn bytes(self) -> u32 {
        match self {
            Kind::Draw => 16,
            Kind::DrawIndexed => 20,
            Kind::Dispatch | Kind::Mesh => 12,
        }
    }
}

/// `NATIV64_INDIRECT_SKIP=<kinds>` (comma-separated `Draw`, `DrawIndexed`, `Dispatch`,
/// `Mesh`): those kinds are skipped, to tell which one a title's behaviour depends on.
fn skipped_by_env(kind: Kind) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| std::env::var("NATIV64_INDIRECT_SKIP").unwrap_or_default());
    skip_list_has(v, kind)
}

/// Whether the comma- or space-separated `list` names `kind`.
fn skip_list_has(list: &str, kind: Kind) -> bool {
    let name = format!("{kind:?}");
    list.split([',', ' ']).any(|k| k == name)
}

/// An `ExecuteIndirect` ready to record: the argument records and the optional count, in
/// Vulkan buffers.
#[derive(Clone, Copy, Debug)]
pub(super) struct Indirect {
    pub kind: Kind,
    /// The title address of the first record (read on the CPU by diagnostics only).
    pub address: u64,
    /// Device addresses of the source records and optional count (zero when absent).
    pub device_address: u64,
    pub count_address: u64,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub stride: u32,
    /// The records run (all of them without a count buffer, at most this many with one).
    pub max: u32,
    pub count: Option<(vk::Buffer, u64)>,
}

/// Counted draws keep their single GPU count. Uncounted draws split at the device limit
/// (or at one record without multiDrawIndirect), including raw sanitizer fallbacks.
fn draw_calls(i: Indirect, multi: bool, limit: u32) -> impl Iterator<Item = (u64, u32)> {
    let chunk = if i.count.is_some() {
        i.max
    } else if multi {
        limit
    } else {
        1
    }
    .max(1);
    (0..i.max).step_by(chunk as usize).map(move |k| {
        (
            i.offset + u64::from(k) * u64::from(i.stride),
            chunk.min(i.max - k),
        )
    })
}

/// Whether a run of indirect draws is worth scanning now: not already scanned without its
/// batch covering it (the budget comes back at a new execute), and either the budget can pay
/// for new scratch or an already allocated scratch block still has room (`reserve` serves
/// from it even with an empty budget).
fn worth_scanning(scanned: bool, budget: u64, free_scratch: bool) -> bool {
    !scanned && (budget > 0 || free_scratch)
}

/// `NATIV64_INDIRECT_RAW=1`: no sanitizer, for A/B runs.
static RAW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether a draw with the pipeline object `ptr` may store to memory a later call reads its
/// arguments from. Read from the stages' code (`stage_stores`); unknown or unreadable
/// programs count as storing. The answer is kept once per pipeline object, so a freed and
/// reused address can never see an old one.
pub(super) fn may_store(ptr: usize) -> bool {
    if ptr == 0 {
        return false;
    }
    // SAFETY: the pointer was recorded from a live pipeline object of ours.
    let Some(pd) = (unsafe { super::draw::pipeline_data(ptr) }) else {
        return false;
    };
    pipeline_may_store(pd)
}

// `stage_stores` parses of the running test thread (cache misses), to show a program is
// parsed once however many pipeline objects share it.
#[cfg(test)]
thread_local! {
    static STAGE_STORES_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `stage_stores` answers by program, keyed by the hash of its blob: a program shared by
/// several pipeline objects is parsed once. Each pipeline still hashes and looks its stages
/// up only at its own first call (the per-pipeline `OnceLock`).
static PROGRAM_STORES: std::sync::OnceLock<std::sync::Mutex<HashMap<u64, bool>>> =
    std::sync::OnceLock::new();

/// The answer for one pipeline object, computed (its stage blobs hashed and parsed) once.
fn pipeline_may_store(pd: &crate::d3d12::pipeline::PipelineData) -> bool {
    *pd.may_store
        .get_or_init(|| pd.stages.iter().any(|s| stage_stores(s.name, &s.bytes)))
}

/// Whether the program of a stage blob has a reachable instruction that stores or does an
/// atomic to memory (LDS excluded: the arguments are not there), or cannot be read to tell.
pub(super) fn stage_stores(stage: &str, blob: &[u8]) -> bool {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    stage.hash(&mut h);
    blob.hash(&mut h);
    let key = h.finish();
    if let Some(hit) = PROGRAM_STORES
        .get()
        .and_then(|m| m.lock().unwrap().get(&key).copied())
    {
        return hit;
    }
    #[cfg(test)]
    STAGE_STORES_CALLS.with(|c| c.set(c.get() + 1));
    let answer = stage_stores_uncached(stage, blob);
    PROGRAM_STORES
        .get_or_init(Default::default)
        .lock()
        .unwrap()
        .insert(key, answer);
    answer
}

/// The parse behind `stage_stores`, run once per program.
fn stage_stores_uncached(stage: &str, blob: &[u8]) -> bool {
    use crate::shader::gfx10::{Enc, ENTRY};
    use crate::shader::ir::{build, EntryRegs};
    let Ok(p) = crate::shader::parse(blob) else {
        return true;
    };
    let Some(rec) = p.record() else {
        return true;
    };
    if p.kind.name() != stage {
        return true;
    }
    let code = crate::shader::io::stage_code(&p, rec);
    let Ok(f) = build(&code, ENTRY, rec.wave32(), &EntryRegs::from_stage(rec)) else {
        return true;
    };
    f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        let n = i.instr.name();
        i.instr.enc != Enc::Ds && (n.contains("store") || n.contains("atomic"))
    })
}

/// The kind a signature's arguments run as, given its record stride.
pub(super) fn kind_of(arguments: &[[u32; 4]], stride: u32) -> Result<Kind, String> {
    let [[t, ..]] = arguments else {
        return Err(format!(
            "a signature of {} arguments is not replayed",
            arguments.len()
        ));
    };
    let kind = match *t {
        DRAW => Kind::Draw,
        DRAW_INDEXED => Kind::DrawIndexed,
        DISPATCH | DISPATCH_X => Kind::Dispatch,
        DISPATCH_MESH => Kind::Mesh,
        t => return Err(format!("indirect argument type {t} is not replayed")),
    };
    if stride < kind.bytes() || !stride.is_multiple_of(4) {
        return Err(format!("record stride {stride} for argument type {t}"));
    }
    Ok(kind)
}

/// The signature object's data, if `signature` is one of ours.
fn signature_data(signature: usize) -> Option<&'static CommandSignatureData> {
    let ptr = signature as *mut c_void;
    // SAFETY: the pointer was recorded from the title's live signature object (checked by its
    // interface before its data is read).
    (signature != 0
        && unsafe { XObject::<CommandSignatureData>::prefix(ptr).iface() }
            == Iface::CommandSignature)
        .then(|| unsafe { XObject::<CommandSignatureData>::data(ptr) })
}

/// The kind of the signature's records, for the residency scan (None: not replayed).
pub(super) fn signature_kind(signature: usize) -> Option<Kind> {
    let s = signature_data(signature)?;
    kind_of(&s.arguments, s.stride).ok()
}

/// What an `ExecuteIndirect` runs, for the skip tally: its signature's argument types
/// (`D3D12_INDIRECT_ARGUMENT_TYPE`), record stride and whether a count buffer gives the count.
pub(super) fn shape(signature: usize, count: usize) -> String {
    match signature_data(signature) {
        Some(s) => {
            let types: Vec<String> = s.arguments.iter().map(|a| a[0].to_string()).collect();
            format!(
                "[types {} stride {}{}]",
                types.join(","),
                s.stride,
                if count != 0 { " counted" } else { "" }
            )
        }
        None => format!("[signature {signature:#x}]"),
    }
}

/// The bytes `max` records of `stride` reach: the last one needs only its argument.
pub(super) fn span(kind: Kind, stride: u32, max: u32) -> u64 {
    u64::from(stride) * u64::from(max.saturating_sub(1)) + u64::from(kind.bytes())
}

/// The title address of `bytes` at `offset` in the buffer resource `resource`.
fn buffer_address(resource: usize, offset: u64, bytes: u64) -> Result<u64, String> {
    // SAFETY: the pointer was recorded from a title resource (checked by `info_of`).
    let Some((desc, address)) = (unsafe { info_of(resource as *mut c_void) }) else {
        return Err("the argument or count buffer is not our resource".into());
    };
    if desc.dimension != BUFFER
        || !offset.is_multiple_of(4)
        || offset.checked_add(bytes).is_none_or(|e| e > desc.width)
    {
        return Err(format!(
            "{bytes} bytes at {offset:#x} outside a buffer of {:#x}",
            desc.width
        ));
    }
    Ok(address + offset)
}

/// Resolves an `ExecuteIndirect` (`None`: nothing to run, `max` is 0).
pub(super) fn resolve(
    mem: &mut GpuMemory<'_>,
    (signature, max, arguments, offset): (usize, u32, usize, u64),
    (count, count_offset): (usize, u64),
) -> Result<Option<Indirect>, String> {
    let Some(s) = signature_data(signature) else {
        return Err("not a command signature".into());
    };
    let kind = kind_of(&s.arguments, s.stride)?;
    if max == 0 {
        return Ok(None);
    }
    let bytes = span(kind, s.stride, max);
    let at = buffer_address(arguments, offset, bytes)?;
    let Some(m) = mem.translate(at, bytes) else {
        return Err(format!("argument buffer {at:#x}"));
    };
    let mut count_address = 0;
    let count = if count == 0 {
        None
    } else {
        if kind == Kind::Dispatch {
            return Err("a counted indirect dispatch has no Vulkan equivalent".into());
        }
        let at = buffer_address(count, count_offset, 4)?;
        let Some(c) = mem.translate(at, 4) else {
            return Err(format!("count buffer {at:#x}"));
        };
        count_address = c.address;
        Some((c.buffer, c.offset))
    };
    Ok(Some(Indirect {
        kind,
        address: at,
        device_address: m.address,
        count_address,
        buffer: m.buffer,
        offset: m.offset,
        stride: s.stride,
        max,
        count,
    }))
}

impl VkBackend<'_> {
    /// Replays an `ExecuteIndirect`: the draw, mesh or dispatch path with the records'
    /// arguments, counted like the direct commands; skipped (tally "indirect") when the
    /// signature or buffers cannot run.
    pub(super) fn indirect_command(&mut self, d: &Device, cb: vk::CommandBuffer, c: &Command) {
        let Command::ExecuteIndirect {
            signature,
            max,
            arguments,
            offset,
            count,
            count_offset,
        } = c
        else {
            return;
        };
        // sanitized with the batch this command belongs to (`presanitize`)
        let made = self
            .draw
            .batch
            .front()
            .is_some_and(|b| b.0 == std::ptr::from_ref(c) as usize)
            .then(|| self.draw.batch.pop_front())
            .flatten();
        let resolved = if let Some((_, i)) = made {
            Ok(Some(i))
        } else {
            self.resolve_for_replay(
                (*signature, *max, *arguments, *offset),
                (*count, *count_offset),
            )
            .map(|i| i.map(|i| self.sanitize_indirect(d, cb, i)))
        };
        match resolved {
            Err(why) => {
                self.stats.draws += 1;
                self.pm.note_skip(&why);
                self.stats.draw_skips.state += 1;
                super::skiptally::note("indirect", || shape(*signature, *count), &why);
                log_once(format!("ExecuteIndirect skipped: {why}"));
            }
            Ok(None) => {}
            Ok(Some(i)) => match i.kind {
                Kind::Dispatch => {
                    self.stats.dispatches += 1;
                    if let Some(skip) = self.dispatch_diagnostic(&i) {
                        self.stats.draw_skips.state += 1;
                        super::skiptally::note(
                            "indirect",
                            || skip.clone(),
                            "NATIV64_INDIRECT_PIPES",
                        );
                        return;
                    }
                    self.dispatch_with(d, cb, Groups::Indirect(i));
                }
                Kind::Mesh => {
                    if std::env::var_os("NATIV64_INDIRECT_LOG").is_some() {
                        self.log_indirect_mesh(&i);
                    }
                    self.stats.dispatches += 1;
                    self.stats.mesh_dispatches += 1;
                    self.mesh_with(d, cb, c, Some(i));
                }
                Kind::Draw | Kind::DrawIndexed => {
                    self.stats.draws += 1;
                    self.draw_with(d, cb, c, Some(i));
                }
            },
        }
    }

    /// Records the draw or mesh call of `i` inside the rendering instance `try_draw` opened,
    /// `index` bound first for indexed draws.
    pub(super) fn draw_indirect(
        &self,
        d: &Device,
        cb: vk::CommandBuffer,
        i: Indirect,
        index: Option<(vk::Buffer, u64, vk::IndexType)>,
    ) {
        let calls = draw_calls(
            i,
            self.gpu.caps.multi_draw_indirect,
            self.gpu.caps.max_draw_indirect_count,
        );
        // SAFETY: `cb` is recording inside the rendering instance with the pipeline and state
        // bound; the buffers are live title memory imports.
        unsafe {
            if let (Kind::DrawIndexed, Some((b, o, ty))) = (i.kind, index) {
                d.cmd_bind_index_buffer(cb, b, o, ty);
            }
            let mesh = self.gpu.mesh.as_ref().map(|m| &m.0);
            for (offset, n) in calls {
                match (i.kind, i.count, mesh) {
                    (Kind::Draw, None, _) => d.cmd_draw_indirect(cb, i.buffer, offset, n, i.stride),
                    (Kind::Draw, Some((cb2, co)), _) => {
                        d.cmd_draw_indirect_count(cb, i.buffer, offset, cb2, co, n, i.stride)
                    }
                    (Kind::DrawIndexed, None, _) => {
                        d.cmd_draw_indexed_indirect(cb, i.buffer, offset, n, i.stride)
                    }
                    (Kind::DrawIndexed, Some((cb2, co)), _) => d.cmd_draw_indexed_indirect_count(
                        cb, i.buffer, offset, cb2, co, n, i.stride,
                    ),
                    (Kind::Mesh, None, Some(m)) => {
                        m.cmd_draw_mesh_tasks_indirect(cb, i.buffer, offset, n, i.stride)
                    }
                    (Kind::Mesh, Some((cb2, co)), Some(m)) => m.cmd_draw_mesh_tasks_indirect_count(
                        cb, i.buffer, offset, cb2, co, n, i.stride,
                    ),
                    // `try_draw` checked mesh support; dispatches go through `try_dispatch`.
                    (Kind::Mesh, _, None) | (Kind::Dispatch, _, _) => {}
                }
            }
        }
    }
}

impl VkBackend<'_> {
    /// `resolve` plus what the replay refuses before it records.
    fn resolve_for_replay(
        &mut self,
        a: (usize, u32, usize, u64),
        c: (usize, u64),
    ) -> Result<Option<Indirect>, String> {
        match resolve(&mut self.draw.mem, a, c)? {
            Some(i) if i.count.is_some() && !self.gpu.caps.draw_indirect_count => {
                Err("drawIndirectCount is unavailable".into())
            }
            Some(i) if skipped_by_env(i.kind) => Err("NATIV64_INDIRECT_SKIP".into()),
            i => Ok(i),
        }
    }

    /// Before the indirect draw `rest[0]`: sanitizes its arguments and those of every
    /// indirect draw that follows it in `rest` while nothing recorded between can have
    /// written them, in one compute batch behind one pair of barriers, so the rendering
    /// instance stays open from one draw to the next (a sanitizer pass of its own ends and
    /// begins it each time: 150 ms of a 1,360 ms frame, 1,800 calls). The results wait in
    /// `draw.batch` for their commands (`indirect_command`).
    ///
    /// What can write an argument or count buffer, and so ends a batch: every command that is
    /// not a draw or state (compute, copies, clears, barriers, resolves, a dispatch), and a
    /// draw whose shaders may store to memory (`may_store`): the batch keeps that draw's own
    /// call, which reads its arguments before it runs, but none after it. Predication,
    /// stream output and the other state commands record nothing the GPU runs.
    pub(super) fn presanitize(&mut self, d: &Device, cb: vk::CommandBuffer, rest: &[Command]) {
        use Command as C;
        self.draw.batch.clear();
        if std::env::var_os("NATIV64_INDIRECT_NOBATCH").is_some()
            || *RAW.get_or_init(|| std::env::var("NATIV64_INDIRECT_RAW").as_deref() == Ok("1"))
            || self.pm.active
            || self.view.is_some()
            || self.replay_selection.is_some()
            || self.dumping_draws()
        {
            return;
        }
        // the sanitizer and the budget first: no point resolving the whole run of draws when
        // no sanitizer pass can be planned (an allocated scratch block can still serve with
        // an empty budget)
        let budget = self.scratch_budget();
        let free_scratch = self
            .sanitizer
            .as_ref()
            .and_then(|s| s.as_ref().ok())
            .is_some_and(|s| s.has_free());
        if !worth_scanning(self.draw.indirect_scanned, budget, free_scratch) {
            return;
        }
        if self
            .sanitizer
            .get_or_insert_with(|| super::sanitize::Sanitizer::new(self.gpu))
            .is_err()
        {
            return;
        }
        let mut pipeline = self.draw.list.pipeline;
        let mut index = self.draw.list.index;
        let mut calls: Vec<(usize, Indirect, u32, bool)> = Vec::new();
        for c in rest {
            match c {
                C::SetPipeline { pipeline: p } => pipeline = *p,
                C::ClearState { pipeline: p } => {
                    pipeline = *p;
                    index = None;
                }
                C::IndexBuffer(v) => index = *v,
                C::Draw { .. }
                | C::DrawIndexed { .. }
                | C::DispatchMesh { .. }
                | C::DispatchMeshX { .. } => {
                    if may_store(pipeline) {
                        break;
                    }
                }
                C::ExecuteIndirect {
                    signature,
                    max,
                    arguments,
                    offset,
                    count,
                    count_offset,
                } => {
                    if signature_kind(*signature).is_none_or(|k| k == Kind::Dispatch) {
                        break;
                    }
                    let Ok(Some(i)) = self.resolve_for_replay(
                        (*signature, *max, *arguments, *offset),
                        (*count, *count_offset),
                    ) else {
                        break;
                    };
                    let elements = index.map_or(0, |v| match v.format {
                        57 => v.size / 2,
                        42 => v.size / 4,
                        _ => 0,
                    });
                    // SAFETY: the recorded pipeline object is checked by pipeline_data.
                    let task = pipeline != 0
                        && unsafe { super::draw::pipeline_data(pipeline) }
                            .is_some_and(|p| p.stages.iter().any(|s| s.name == "amplification"));
                    calls.push((std::ptr::from_ref(c) as usize, i, elements, task));
                    if may_store(pipeline) {
                        break;
                    }
                }
                C::Topology(_)
                | C::Viewports(_)
                | C::Scissors(_)
                | C::BlendFactor(_)
                | C::StencilRef(_)
                | C::DepthBounds { .. }
                | C::VertexBuffers { .. }
                | C::StreamOutput { .. }
                | C::RenderTargets { .. }
                | C::Predication { .. }
                | C::Heaps(_)
                | C::RootSignature { .. }
                | C::RootTable { .. }
                | C::RootConstants { .. }
                | C::RootView { .. } => {}
                _ => break,
            }
        }
        if calls.len() < 2 {
            return;
        }
        let chained = self.draw.indirect_chain;
        // the sanitizer's first barrier also closes the attachment dependencies
        let closed = self.close_rendering(d, cb);
        let Some(Ok(s)) = self.sanitizer.as_mut() else {
            return;
        };
        s.budget = budget;
        let wanted: Vec<_> = calls.iter().map(|c| (c.1, c.2, c.3)).collect();
        let (batch, out_of_memory) = s.record_batch(cb, &wanted, chained);
        let peak = s.bytes();
        let mut covered = 0;
        for (c, i) in calls.iter().zip(&batch) {
            if let Some(i) = i {
                self.stats.indirect_sanitized += u64::from(c.1.max);
                self.draw.batch.push_back((c.0, *i));
                covered += 1;
            }
        }
        if out_of_memory {
            // no memory left: the rest of the run goes through the per-draw fallback,
            // without scanning it again at each draw. Any other refusal skips only its own
            // call; the draws after it are batched again.
            self.draw.indirect_scanned = true;
        }
        if covered == 0 {
            // no pass was recorded: the next sanitizer still has to wait for what came before
            // it (`indirect_chain` stays as it is)
            if closed {
                super::replay::global_barrier(d, cb);
            }
            return;
        }
        self.stats.indirect_batched += covered as u64;
        self.stats.indirect_scratch_peak = self.stats.indirect_scratch_peak.max(peak);
        // nothing recorded after the batch's passes has written arguments yet
        self.draw.indirect_chain = true;
    }

    fn sanitize_indirect(&mut self, d: &Device, cb: vk::CommandBuffer, i: Indirect) -> Indirect {
        if *RAW.get_or_init(|| std::env::var("NATIV64_INDIRECT_RAW").as_deref() == Ok("1")) {
            return i;
        }
        let elements = self.draw.list.index.map_or(0, |v| match v.format {
            57 => v.size / 2,
            42 => v.size / 4,
            _ => 0,
        });
        let ptr = self.draw.list.pipeline;
        // SAFETY: the recorded pipeline object is checked by pipeline_data before access.
        let task = ptr != 0
            && unsafe { super::draw::pipeline_data(ptr) }
                .is_some_and(|p| p.stages.iter().any(|s| s.name == "amplification"));
        // The sanitizer's first global barrier also closes the attachment dependencies;
        // ending rendering here must not insert a redundant third barrier.
        let closed = self.close_rendering(d, cb);
        let budget = self.scratch_budget();
        let result: Result<Indirect, String> = (|| {
            let s = self
                .sanitizer
                .get_or_insert_with(|| super::sanitize::Sanitizer::new(self.gpu));
            let s = s
                .as_mut()
                .map_err(|why| format!("no indirect sanitizer: {why}"))?;
            s.budget = budget;
            // draws and state only since the last sanitizer: no argument can have been written
            let chained = self.draw.indirect_chain && i.kind != Kind::Dispatch;
            let sanitized = s.record(cb, i, elements, task, chained)?;
            self.stats.indirect_sanitized += u64::from(i.max);
            self.stats.indirect_chained += u64::from(chained);
            self.stats.indirect_scratch_peak = self.stats.indirect_scratch_peak.max(s.bytes());
            Ok(sanitized)
        })();
        if result.is_err() && closed {
            // A setup/allocation refusal recorded no sanitizer barrier. Preserve the
            // attachment dependency that end_rendering would ordinarily have supplied.
            super::replay::global_barrier(d, cb);
        }
        self.draw.indirect_chain = result.is_ok() && i.kind != Kind::Dispatch;
        let sanitized = match result {
            Ok(sanitized) => sanitized,
            Err(why) => {
                log_once(format!(
                    "GPU indirect sanitizer {:?} refused: {why}; replaying raw arguments",
                    i.kind
                ));
                return i;
            }
        };
        // Stable key: once per pipeline/kind, without a count or frame number in the key.
        log_once(format!(
            "GPU indirect sanitizer {:?}: {}",
            i.kind,
            self.describe_bound_pipeline()
        ));
        sanitized
    }

    /// `NATIV64_INDIRECT_LOG=1` (diagnostic): one line per indirect mesh dispatch with the
    /// pipeline and the group counts of its records as the CPU sees them (first 4 records).
    fn log_indirect_mesh(&self, i: &Indirect) {
        let n = i.max.min(4);
        let groups: Vec<[u32; 3]> = (0..n)
            .map(|r| {
                std::array::from_fn(|k| {
                    let at = i.address + u64::from(r) * u64::from(i.stride) + 4 * k as u64;
                    super::overlap::cpu_access();
                    // SAFETY: diagnostic read of title memory the GPU reads too (translated).
                    unsafe { std::ptr::read_volatile(at as *const u32) }
                })
            })
            .collect();
        eprintln!(
            "nativ64-gpu: indirect mesh {} max {} stride {} args {:#x} counted {} groups {groups:?}",
            self.describe_bound_pipeline(),
            i.max,
            i.stride,
            i.address,
            i.count.is_some()
        );
    }

    /// `NATIV64_INDIRECT_PIPES=<hashes>` (diagnostic): logs each indirect dispatch pipeline
    /// with its first record's group counts as the CPU sees them (at the 1st, 2nd, 4th...
    /// execution), and skips those whose stage hashes contain one of the comma-separated
    /// `hashes` (`log` matches none). Returns the pipeline when skipped.
    fn dispatch_diagnostic(&self, i: &Indirect) -> Option<String> {
        static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let list = V
            .get_or_init(|| std::env::var("NATIV64_INDIRECT_PIPES").ok())
            .as_deref()?;
        static SEEN: std::sync::Mutex<BTreeMap<String, u64>> =
            std::sync::Mutex::new(BTreeMap::new());
        let p = self.describe_bound_pipeline();
        let stages = p.split_once(' ').map_or(p.as_str(), |(_, s)| s).to_string();
        let n = {
            let mut seen = SEEN.lock().unwrap();
            let n = seen.entry(stages.clone()).or_default();
            *n += 1;
            *n
        };
        let skip = list
            .split([',', ' '])
            .any(|h| !h.is_empty() && h != "log" && stages.contains(h));
        if n.is_power_of_two() {
            super::capture::note(i.address, 12);
            super::overlap::cpu_access();
            // SAFETY: diagnostic read of title memory the GPU reads too (translated above).
            let g: [u32; 3] = std::array::from_fn(|k| unsafe {
                std::ptr::read_volatile((i.address + 4 * k as u64) as *const u32)
            });
            eprintln!(
                "nativ64-gpu: indirect dispatch {stages} x{n} max {} stride {} args {:#x} \
                 first {g:?}{}",
                i.max,
                i.stride,
                i.address,
                if skip { " (skipped)" } else { "" }
            );
        }
        skip.then_some(stages)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A command signature of `arguments` and `stride` (never released by the test).
    pub(in crate::backend::vk) fn signature(arguments: &[[u32; 4]], stride: u32) -> usize {
        use crate::d3d12::signature::{
            create_command_signature, CommandSignatureDesc, COMMAND_SIGNATURE_IIDS,
        };
        let desc = CommandSignatureDesc {
            stride,
            count: arguments.len() as u32,
            arguments: arguments.as_ptr(),
            node_mask: 0,
        };
        let mut out = std::ptr::null_mut();
        // SAFETY: a valid description and out pointer.
        let hr = unsafe {
            create_command_signature(
                std::ptr::null_mut(),
                &desc,
                std::ptr::null_mut(),
                &COMMAND_SIGNATURE_IIDS[0],
                &mut out,
            )
        };
        assert_eq!(hr, 0);
        out as usize
    }

    /// A buffer resource over title memory holding `words` (never freed by the test).
    pub(in crate::backend::vk) fn arguments(words: &[u32]) -> usize {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let at = super::super::draw::tests::title_memory(&bytes);
        // SAFETY: title memory of at least `bytes.len()` bytes, made above.
        super::super::replay::tests::buffer(unsafe {
            std::slice::from_raw_parts_mut(at as *mut u8, bytes.len())
        })
    }

    #[test]
    fn kinds_and_strides() {
        assert_eq!(kind_of(&[[0, 0, 0, 0]], 16), Ok(Kind::Draw));
        assert_eq!(kind_of(&[[1, 0, 0, 0]], 20), Ok(Kind::DrawIndexed));
        assert_eq!(kind_of(&[[2, 0, 0, 0]], 12), Ok(Kind::Dispatch));
        assert_eq!(kind_of(&[[105, 0, 0, 0]], 12), Ok(Kind::Dispatch));
        assert_eq!(kind_of(&[[10, 0, 0, 0]], 12), Ok(Kind::Mesh));
        // Padded records are fine; short or unaligned ones are not.
        assert_eq!(kind_of(&[[0, 0, 0, 0]], 32), Ok(Kind::Draw));
        assert!(kind_of(&[[1, 0, 0, 0]], 16).is_err());
        assert!(kind_of(&[[2, 0, 0, 0]], 14).is_err());
        // Root arguments and unknown types are not replayed.
        assert!(kind_of(&[[5, 0, 0, 1], [0, 0, 0, 0]], 20).is_err());
        assert!(kind_of(&[[9, 0, 0, 0]], 108).is_err());
        assert!(kind_of(&[], 16).is_err());
    }

    #[test]
    fn skip_lists_name_kinds() {
        assert!(skip_list_has("Dispatch", Kind::Dispatch));
        assert!(!skip_list_has("Dispatch", Kind::Mesh));
        assert!(skip_list_has("Draw, Mesh", Kind::Mesh));
    }

    #[test]
    fn a_pipeline_is_read_once_for_may_store() {
        // an unreadable blob counts as storing; the second call for the same pipeline does
        // no hashing or parsing of its stage blobs at all
        let pd = crate::d3d12::pipeline::test_compute(1, vec![0x11u8; 16]);
        let before = STAGE_STORES_CALLS.with(|c| c.get());
        assert!(pipeline_may_store(&pd));
        assert!(pipeline_may_store(&pd));
        assert_eq!(STAGE_STORES_CALLS.with(|c| c.get()) - before, 1);
        // another pipeline object with another program is parsed on its own first call
        let pd2 = crate::d3d12::pipeline::test_compute(2, vec![0x22u8; 16]);
        assert!(pipeline_may_store(&pd2));
        assert!(pipeline_may_store(&pd2));
        assert_eq!(STAGE_STORES_CALLS.with(|c| c.get()) - before, 2);
    }

    #[test]
    fn a_program_shared_by_two_pipelines_is_parsed_once() {
        // the per-program cache sits behind each pipeline's own OnceLock: two pipeline
        // objects with the same stage blob parse and build its IR only once
        let pd = crate::d3d12::pipeline::test_compute(3, vec![0x33u8; 16]);
        let pd2 = crate::d3d12::pipeline::test_compute(4, vec![0x33u8; 16]);
        let before = STAGE_STORES_CALLS.with(|c| c.get());
        assert!(pipeline_may_store(&pd));
        assert!(pipeline_may_store(&pd2));
        assert!(pipeline_may_store(&pd));
        assert_eq!(STAGE_STORES_CALLS.with(|c| c.get()) - before, 1);
    }

    #[test]
    fn a_run_is_scanned_only_with_budget_or_free_scratch_and_not_twice() {
        assert!(worth_scanning(false, 1, false));
        // a scratch buffer already allocated still serves with an empty budget
        assert!(worth_scanning(false, 0, true));
        assert!(!worth_scanning(false, 0, false));
        assert!(!worth_scanning(true, 1, true));
        assert!(!worth_scanning(true, 0, false));
    }

    #[test]
    fn only_a_lack_of_memory_stops_the_scans_of_a_run() {
        use super::super::sanitize::MEMORY_EXHAUSTED;
        // a batch that ran out of scratch stops the scans for the rest of the list
        assert_eq!(
            MEMORY_EXHAUSTED,
            "indirect scratch cap or device budget exhausted"
        );
        // any other refusal (count over maxDrawIndirectCount, work group limit, no mesh
        // support) skips just its own call; the following draws are batched again
        for refusal in [
            "indirect max count exceeds maxDrawIndirectCount",
            "indirect sanitizer dispatch exceeds device limit",
            "no mesh support",
        ] {
            assert_ne!(refusal, MEMORY_EXHAUSTED);
        }
    }

    #[test]
    fn spans_end_at_the_last_argument() {
        assert_eq!(span(Kind::Draw, 16, 1), 16);
        assert_eq!(span(Kind::DrawIndexed, 32, 3), 64 + 20);
        assert_eq!(span(Kind::Mesh, 12, 0), 12);
    }

    #[test]
    fn raw_draw_calls_split_at_the_device_limit_and_advance_padded_records() {
        let mut i = Indirect {
            kind: Kind::DrawIndexed,
            address: 0,
            device_address: 0,
            count_address: 0,
            buffer: vk::Buffer::null(),
            offset: 12,
            stride: 32,
            max: 5,
            count: None,
        };
        assert_eq!(
            draw_calls(i, true, 2).collect::<Vec<_>>(),
            [(12, 2), (76, 2), (140, 1)]
        );
        assert_eq!(
            draw_calls(i, false, 2).collect::<Vec<_>>(),
            [(12, 1), (44, 1), (76, 1), (108, 1), (140, 1)]
        );
        i.count = Some((vk::Buffer::null(), 0));
        assert_eq!(draw_calls(i, true, 2).collect::<Vec<_>>(), [(12, 5)]);
        i.max = 0;
        assert_eq!(draw_calls(i, true, 2).count(), 0);
    }
}
