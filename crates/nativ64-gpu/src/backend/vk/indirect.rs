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
        let resolved = resolve(
            &mut self.draw.mem,
            (*signature, *max, *arguments, *offset),
            (*count, *count_offset),
        )
        .and_then(|i| match i {
            Some(i) if i.count.is_some() && !self.gpu.caps.draw_indirect_count => {
                Err("drawIndirectCount is unavailable".into())
            }
            Some(i) if skipped_by_env(i.kind) => Err("NATIV64_INDIRECT_SKIP".into()),
            i => Ok(i),
        })
        .map(|i| i.map(|i| self.sanitize_indirect(d, cb, i)));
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
    fn sanitize_indirect(&mut self, d: &Device, cb: vk::CommandBuffer, i: Indirect) -> Indirect {
        static RAW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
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
