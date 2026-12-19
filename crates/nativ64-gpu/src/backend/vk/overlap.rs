//! `NATIV64_OVERLAP`: the GPU runs the first part of an execute's draw command buffer while the
//! CPU records the rest. Unset or `0`: off, the buffer is recorded whole and submitted once, as
//! always. `1`: on, a chunk every 2 ms of recording; a value of 100 or more: a chunk every that
//! many microseconds.
//!
//! A chunk is the command buffer recorded so far, submitted without a fence (`Chunks::flush` in
//! `device.rs`); recording goes on in a new one. The execute still waits for the fence of its last
//! chunk before it returns, so nothing between executes changes: reaping, residency, texture
//! passes, staging, tables, readbacks, collection, the title's signals. The rules of a cut:
//!
//! - R1 the CPU sees title memory as it does today: some commands read or write it while they are
//!   recorded (CPU copies and fills, the indices of quads, texture footprints), out of GPU order.
//!   No chunk is submitted before the last of them is recorded ([`floor`]); an access made with
//!   chunks in flight anyway is counted by [`cpu_access`] and must stay 0.
//! - R2 every chunk after the first opens with a full memory barrier.
//! - R3 a cut is made outside a dynamic rendering instance and with no indirect batch pending;
//!   every draw and dispatch binds its pipeline, sets, constants and dynamic state again.
//! - R4 the execute returns after the fence of the last chunk (it covers the chunks before); if a
//!   chunk fails to submit, the chunks already submitted are still waited for.
//! - R5 off when a capture, an inspection, a replay selection, a pass map, a debug view, the
//!   draw dumps or the overlay panel is on: they read the buffer as one. The timestamps stay
//!   at its first and last buffers and around each timed command (the `gpu` span of a chunked
//!   execute then includes the waits for the recording).

use super::replay::VkBackend;
use crate::d3d12::command::Command;
use std::cell::Cell;
use std::time::Duration;

/// The period of a chunk for `NATIV64_OVERLAP=1`.
const DEFAULT_PERIOD: Duration = Duration::from_millis(2);

thread_local! {
    static OVERRIDE: Cell<Option<Option<Duration>>> = const { Cell::new(None) };
    /// Chunks of the running execute are on the GPU.
    static IN_FLIGHT: Cell<bool> = const { Cell::new(false) };
    static CHUNKS: Cell<u64> = const { Cell::new(0) };
    static BARRIERS: Cell<u64> = const { Cell::new(0) };
    static REC_NS: Cell<u64> = const { Cell::new(0) };
    static LATE: Cell<u64> = const { Cell::new(0) };
    static WAITS: Cell<u64> = const { Cell::new(0) };
}

fn parse(v: Option<&str>) -> Option<Duration> {
    match v?.trim().parse::<u64>().ok()? {
        1 => Some(DEFAULT_PERIOD),
        n if n >= 100 => Some(Duration::from_micros(n)),
        _ => None,
    }
}

/// The period between two chunks, None when the variable is off.
pub(super) fn period() -> Option<Duration> {
    if let Some(p) = OVERRIDE.with(Cell::get) {
        return p;
    }
    static P: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *P.get_or_init(|| parse(std::env::var("NATIV64_OVERLAP").ok().as_deref()))
}

/// Tests: the period of this thread, whatever the variable says; undone on drop.
#[cfg(test)]
pub(super) struct Forced;

#[cfg(test)]
impl Drop for Forced {
    fn drop(&mut self) {
        OVERRIDE.with(|o| o.set(None));
    }
}

#[cfg(test)]
pub(super) fn force(p: Option<Duration>) -> Forced {
    OVERRIDE.with(|o| o.set(Some(p)));
    Forced
}

/// The running counters of this thread (a caller takes differences): chunks submitted, the
/// nanoseconds recorded after the first chunk of an execute went out, CPU accesses to title
/// memory made while chunks were in flight, and the continuation barriers recorded.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Totals {
    pub chunks: u64,
    pub rec_ns: u64,
    pub late: u64,
    pub barriers: u64,
    pub waits: u64,
}

pub(super) fn totals() -> Totals {
    Totals {
        chunks: CHUNKS.with(Cell::get),
        rec_ns: REC_NS.with(Cell::get),
        late: LATE.with(Cell::get),
        barriers: BARRIERS.with(Cell::get),
        waits: WAITS.with(Cell::get),
    }
}

impl Totals {
    pub(super) fn since(self, before: Totals) -> Totals {
        Totals {
            chunks: self.chunks - before.chunks,
            rec_ns: self.rec_ns - before.rec_ns,
            late: self.late - before.late,
            barriers: self.barriers - before.barriers,
            waits: self.waits - before.waits,
        }
    }
}

pub(super) fn flushed() {
    CHUNKS.with(|c| c.set(c.get() + 1));
    IN_FLIGHT.with(|f| f.set(true));
}

/// R2: the full memory barrier that opens a chunk after the first.
pub(super) fn continuation_barrier(d: &ash::Device, cb: ash::vk::CommandBuffer) {
    super::replay::global_barrier(d, cb);
    BARRIERS.with(|c| c.set(c.get() + 1));
}

// Tests: the n-th flush (counting from 1) of this thread fails to submit.
#[cfg(test)]
thread_local! {
    static FAIL_FLUSH: Cell<Option<u64>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(super) fn fail_flush(n: u64) {
    FAIL_FLUSH.with(|f| f.set(Some(n)));
}

#[cfg(test)]
pub(super) fn fail_this_flush() -> bool {
    FAIL_FLUSH.with(|f| match f.get() {
        Some(1) => {
            f.set(None);
            true
        }
        Some(n) => {
            f.set(Some(n - 1));
            false
        }
        None => false,
    })
}

#[cfg(not(test))]
pub(super) fn fail_this_flush() -> bool {
    false
}

pub(super) fn recorded_in_flight(ns: u64) {
    REC_NS.with(|c| c.set(c.get() + ns));
}

/// The call that chunked its submission is over (its last fence was waited for).
pub(super) fn chunks_done() {
    IN_FLIGHT.with(|f| f.set(false));
}

/// Whether chunks of the running execute may be on the GPU.
pub(super) fn in_flight() -> bool {
    IN_FLIGHT.with(Cell::get)
}

/// Called where recording reads or writes title memory on the CPU: counts the access when
/// chunks are in flight (the GPU may have written that memory, or still read it).
pub(super) fn cpu_access() {
    if in_flight() {
        LATE.with(|c| c.set(c.get() + 1));
        super::log_once("a CPU access to title memory while chunks were on the GPU".into());
    }
}

/// Waits for the GPU to finish the chunks in flight (destroying something they use); counted.
pub(super) fn quiesce(gpu: &super::Gpu) {
    if in_flight() {
        gpu.wait_queue_idle();
        IN_FLIGHT.with(|f| f.set(false));
        WAITS.with(|c| c.set(c.get() + 1));
    }
}

impl VkBackend<'_> {
    /// What keeps this execute from being chunked (R5), if anything: the paths that read,
    /// describe or time the recording as one command buffer.
    pub(super) fn overlap_blocker(&self) -> Option<&'static str> {
        if super::capture::active() {
            Some("capture")
        } else if self.inspecting() || self.dumping_draws() {
            Some("inspect")
        } else if self.replay_selection.is_some() {
            Some("replay selection")
        } else if self.pm.active {
            Some("pass map")
        } else if self.view.is_some() {
            Some("debug view")
        } else if self.overlay.is_some() {
            Some("overlay")
        } else {
            None
        }
    }

    /// The period of the chunks of this execute, None when it is not chunked.
    pub(super) fn overlap_period(&self) -> Option<Duration> {
        let p = period()?;
        match self.overlap_blocker() {
            None => Some(p),
            Some(why) => {
                super::log_once(format!("NATIV64_OVERLAP is on but not used while: {why}"));
                None
            }
        }
    }
}

/// Whether recording `c` may read or write title memory on the CPU. Pure kinds are those whose
/// record path (`replay.rs` `record`, `draw.rs`, `compute.rs`, `indirect.rs`) only records
/// commands and writes buffers of its own: state, barriers, draws (except the quad index read),
/// dispatches, clears (the CPU never touches the texels), `ExecuteIndirect` (the arguments are
/// read by the GPU; the CPU reads in `indirect.rs` are diagnostics that call [`cpu_access`]),
/// `ClearUav` (a GPU fill), `WaitValue` (the worker held the list; a trace reads when asked) and
/// `Sync`. Everything else, and every kind not listed, counts as touching.
fn touches_memory(c: &Command, topology: u32) -> bool {
    use Command as C;
    match c {
        C::SetPipeline { .. }
        | C::ClearState { .. }
        | C::Topology(_)
        | C::Viewports(_)
        | C::Scissors(_)
        | C::BlendFactor(_)
        | C::StencilRef(_)
        | C::DepthBounds { .. }
        | C::IndexBuffer(_)
        | C::VertexBuffers { .. }
        | C::RenderTargets { .. }
        | C::Heaps(_)
        | C::RootSignature { .. }
        | C::RootTable { .. }
        | C::RootConstants { .. }
        | C::RootView { .. }
        | C::Barriers(_)
        | C::BarrierGroups(_)
        | C::Sync { .. }
        | C::Draw { .. }
        | C::Dispatch { .. }
        | C::DispatchMesh { .. }
        | C::DispatchMeshX { .. }
        | C::ClearRenderTarget { .. }
        | C::ClearDepthStencil { .. }
        | C::ClearUav { .. }
        | C::Discard { .. }
        | C::ExecuteIndirect { .. }
        | C::WaitValue { .. } => false,
        // quads are drawn as triangles through indices the CPU reads (`draw.rs`, `quads`)
        C::DrawIndexed { .. } => topology == super::draw::QUADS,
        _ => true,
    }
}

/// How many commands, counted over all the lists in order, must be recorded before the first
/// chunk may be submitted: one past the last command that may touch title memory on the CPU
/// (0: none does). The topology is followed per list as `ListState` does (`ClearState` resets it).
pub(super) fn floor(lists: &[Vec<Command>]) -> usize {
    let mut at = 0;
    let mut last = 0;
    for list in lists {
        let mut topology = 0;
        for c in list {
            at += 1;
            match c {
                Command::Topology(t) => topology = *t,
                Command::ClearState { .. } => topology = 0,
                _ => {}
            }
            if touches_memory(c, topology) {
                last = at;
            }
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw() -> Command {
        Command::Draw {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        }
    }

    fn indexed() -> Command {
        Command::DrawIndexed {
            indices: 6,
            instances: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        }
    }

    fn dispatch() -> Command {
        Command::Dispatch {
            x: 1,
            y: 1,
            z: 1,
            flags: 0,
        }
    }

    fn copy_memory() -> Command {
        Command::CopyMemory {
            dst: 0x1000,
            src: 0x2000,
            len: 16,
            flags: 0,
        }
    }

    #[test]
    fn the_variable_is_a_period() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("1")), Some(DEFAULT_PERIOD));
        assert_eq!(parse(Some("99")), None);
        assert_eq!(parse(Some("100")), Some(Duration::from_micros(100)));
        assert_eq!(parse(Some("x")), None);
    }

    #[test]
    fn pure_lists_have_no_floor() {
        let list = vec![
            Command::Topology(4),
            draw(),
            indexed(),
            dispatch(),
            Command::Barriers(vec![]),
            Command::WaitValue {
                address: 0,
                comparison: 0,
                reference: 0,
                mask: 0,
                wide: false,
            },
        ];
        assert_eq!(floor(&[list.clone(), list]), 0);
        assert_eq!(floor(&[]), 0);
    }

    #[test]
    fn the_floor_is_after_the_last_copy_over_all_the_lists() {
        let a = vec![dispatch(), dispatch(), copy_memory(), dispatch()];
        let b = vec![dispatch(), dispatch()];
        assert_eq!(floor(&[a.clone(), b.clone()]), 3);
        let c = vec![dispatch(), copy_memory()];
        // the copy of the second list is the sixth command
        assert_eq!(floor(&[a, b, c]), 8);
    }

    #[test]
    fn every_copy_and_unknown_kind_counts() {
        let kinds = [
            copy_memory(),
            Command::FillMemory {
                address: 0,
                size: 0,
                pattern: [0; 16],
                width: 4,
            },
            Command::CopyBufferRegion {
                dst: 0,
                dst_offset: 0,
                src: 0,
                src_offset: 0,
                len: 0,
            },
            Command::CopyResource {
                dst: 0,
                src: 0,
                flags: 0,
            },
            Command::WriteBottom {
                address: 0,
                value: 0,
                wide: false,
                flush: 0,
                flags: 0,
            },
            Command::StreamOutput {
                start: 0,
                count: 0,
                views: vec![],
            },
            Command::Predication {
                buffer: 0,
                offset: 0,
                op: 0,
            },
            Command::BeginQuery {
                heap: 0,
                kind: 0,
                index: 0,
            },
            Command::ResolveSubresource {
                dst: 0,
                dst_sub: 0,
                src: 0,
                src_sub: 0,
                format: 0,
            },
        ];
        for k in kinds {
            assert_eq!(floor(&[vec![dispatch(), k.clone(), dispatch()]]), 2, "{k:?}");
        }
    }

    #[test]
    fn an_indexed_draw_of_quads_counts_until_the_topology_changes() {
        let quads = super::super::draw::QUADS;
        let list = vec![Command::Topology(quads), indexed(), dispatch()];
        assert_eq!(floor(&[list]), 2);
        // another topology: triangles are drawn from the indices on the GPU
        let list = vec![Command::Topology(quads), Command::Topology(4), indexed()];
        assert_eq!(floor(&[list]), 0);
        // the state is lost with the list and by ClearState
        let list = vec![Command::Topology(quads)];
        assert_eq!(floor(&[list, vec![indexed()]]), 0);
        let list = vec![
            Command::Topology(quads),
            Command::ClearState { pipeline: 0 },
            indexed(),
        ];
        assert_eq!(floor(&[list]), 0);
        // a non-indexed quad draw reads nothing
        assert_eq!(floor(&[vec![Command::Topology(quads), draw()]]), 0);
    }

    #[test]
    fn an_access_is_late_only_while_chunks_are_in_flight() {
        let before = totals();
        cpu_access();
        assert_eq!(totals().since(before).late, 0);
        flushed();
        cpu_access();
        assert_eq!(totals().since(before).late, 1);
        chunks_done();
        cpu_access();
        assert_eq!(totals().since(before).late, 1);
    }

    #[test]
    fn what_reads_the_buffer_as_one_keeps_the_execute_unchunked() {
        use super::super::replay_select::{ReplayPasses, ReplaySelection};
        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let _on = force(Some(Duration::from_millis(2)));
        let mut b = VkBackend::new(&g);
        assert_eq!(b.overlap_period(), Some(Duration::from_millis(2)));
        b.pm.active = true;
        assert_eq!((b.overlap_blocker(), b.overlap_period()), (Some("pass map"), None));
        b.pm.active = false;
        b.view = Some(Box::new(super::super::debugview::DebugView::new("depth".into())));
        assert_eq!(b.overlap_blocker(), Some("debug view"));
        b.view = None;
        b.replay_selection = Some(ReplaySelection::new(ReplayPasses::parse("1").unwrap()));
        assert_eq!(b.overlap_blocker(), Some("replay selection"));
        b.replay_selection = None;
        b.overlay = Some(super::super::overlay::Overlay::new());
        assert_eq!((b.overlap_blocker(), b.overlap_period()), (Some("overlay"), None));
        b.overlay = None;
        assert_eq!(b.overlap_blocker(), None);
        drop(_on);
        let _off = force(None);
        assert_eq!(b.overlap_period(), None, "the variable is off");
    }
}
