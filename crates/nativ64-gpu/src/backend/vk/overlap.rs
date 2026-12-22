//! `NATIV64_OVERLAP`: the GPU runs the first part of an execute's draw command buffer while the
//! CPU records the rest. Unset: on with a 5 ms period when the driver is the NVIDIA proprietary
//! one (`VkPhysicalDeviceDriverProperties.driverID`), off on any other, where a queue submission
//! costs 22-27 ms and chunking loses. `0`: off, the buffer is recorded whole and submitted once,
//! as always. `1`: on, a chunk every 2 ms of recording; a value of 100 or more: a chunk every that
//! many microseconds, on any driver. `NATIV64_OVERLAP_ALT=<from>:<n>` alternates it inside one run, for an A/B
//! under the same load: frames `from..from+n` off, the next `n` on, then `n` off, `n` on; outside
//! those 4n frames `NATIV64_OVERLAP` decides ([`window_on`]).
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
//!
//! Guard for the future: chunks in flight are unsafe if the range table of the checked memory
//! path is ever rewritten while recording: a chunk on the GPU would read a table the CPU is
//! rewriting.

use super::replay::VkBackend;
use crate::d3d12::command::Command;
use std::cell::Cell;
use std::time::Duration;

/// The period of a chunk for `NATIV64_OVERLAP=1`.
const DEFAULT_PERIOD: Duration = Duration::from_millis(2);

/// The period of a chunk when `NATIV64_OVERLAP` is unset and the driver is the NVIDIA
/// proprietary one (measured faster there; 5 ms as on the title).
const NVIDIA_PERIOD: Duration = Duration::from_millis(5);

thread_local! {
    static OVERRIDE: Cell<Option<Option<Duration>>> = const { Cell::new(None) };
    /// Chunks of the running execute are on the GPU.
    static IN_FLIGHT: Cell<bool> = const { Cell::new(false) };
    static CHUNKS: Cell<u64> = const { Cell::new(0) };
    static BARRIERS: Cell<u64> = const { Cell::new(0) };
    static REC_NS: Cell<u64> = const { Cell::new(0) };
    static LATE: Cell<u64> = const { Cell::new(0) };
    static WAITS: Cell<u64> = const { Cell::new(0) };
    static LOST: Cell<[u64; 5]> = const { Cell::new([0; 5]) };
}

/// The variable as set: None when unset (the driver decides), Some(None) when off (`0` or a
/// value below 100), Some(Some(period)) when on.
fn parse(v: Option<&str>) -> Option<Option<Duration>> {
    let n = v?.trim().parse::<u64>().ok();
    Some(match n {
        Some(1) => Some(DEFAULT_PERIOD),
        Some(n) if n >= 100 => Some(Duration::from_micros(n)),
        _ => None,
    })
}

/// The period when the variable is unset: on with the NVIDIA proprietary driver, off on any
/// other one.
fn default_period(gpu: &super::Gpu) -> Option<Duration> {
    static NVIDIA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let nvidia = *NVIDIA.get_or_init(|| {
        let mut driver = ash::vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: a query on the physical device of this instance.
        unsafe {
            gpu.instance
                .get_physical_device_properties2(gpu.phys, &mut p2)
        };
        driver.driver_id == ash::vk::DriverId::NVIDIA_PROPRIETARY
    });
    nvidia.then_some(NVIDIA_PERIOD)
}

/// The frame the title is presenting, for `NATIV64_OVERLAP_ALT`.
static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Called at each present with its frame number.
pub(super) fn set_frame(f: u64) {
    FRAME.store(f, std::sync::atomic::Ordering::Relaxed);
}

/// `<from>:<n>` of `NATIV64_OVERLAP_ALT`.
fn parse_alt(v: Option<&str>) -> Option<(u64, u64)> {
    let (a, b) = v?.trim().split_once(':')?;
    let (from, n) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    (n > 0).then_some((from, n))
}

/// Whether the chunks are on at `frame` under the alternation `alt`; `base` outside it.
fn window_on(alt: Option<(u64, u64)>, frame: u64, base: bool) -> bool {
    match alt {
        Some((from, n)) if frame >= from && frame - from < 4 * n => (frame - from) / n % 2 == 1,
        _ => base,
    }
}

/// The period between two chunks, None when the variable is off, the driver is not the NVIDIA
/// proprietary one and the variable is unset, or in an off window of `NATIV64_OVERLAP_ALT`.
pub(super) fn period(gpu: &super::Gpu) -> Option<Duration> {
    if let Some(p) = OVERRIDE.with(Cell::get) {
        return p;
    }
    type Env = (Option<Option<Duration>>, Option<(u64, u64)>);
    static P: std::sync::OnceLock<Env> = std::sync::OnceLock::new();
    let (set, alt) = P.get_or_init(|| {
        (
            parse(std::env::var("NATIV64_OVERLAP").ok().as_deref()),
            parse_alt(std::env::var("NATIV64_OVERLAP_ALT").ok().as_deref()),
        )
    });
    let base = match set {
        Some(p) => *p,
        None => default_period(gpu),
    }?;
    let frame = FRAME.load(std::sync::atomic::Ordering::Relaxed);
    window_on(*alt, frame, true).then_some(base)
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
    /// Nanoseconds recorded before the first chunk, by the reason that kept it from going
    /// (`Reason` order: floor, period, open, batch, end).
    pub lost: [u64; 5],
}

pub(super) fn totals() -> Totals {
    Totals {
        chunks: CHUNKS.with(Cell::get),
        rec_ns: REC_NS.with(Cell::get),
        late: LATE.with(Cell::get),
        barriers: BARRIERS.with(Cell::get),
        waits: WAITS.with(Cell::get),
        lost: LOST.with(Cell::get),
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
            lost: std::array::from_fn(|i| self.lost[i] - before.lost[i]),
        }
    }
}

/// Why the recording of a command step was not cut after it (the first rule that held).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reason {
    Floor,
    Period,
    Open,
    Batch,
    End,
}

/// R3 and the empty batch: whether the recording may be cut after the command just recorded,
/// `done` of `total` commands, past the `floor`, with the period `due`, no rendering `open`
/// and no indirect `batch` pending.
pub(super) fn cut(
    done: usize,
    total: usize,
    floor: usize,
    due: bool,
    open: bool,
    batch: bool,
) -> bool {
    done < total && done >= floor && due && !open && !batch
}

/// The pre-scan of an execute: the floor, and the same floor were the memory copies and fills
/// pure too (`f2`: they run on the GPU unless they fall back to the CPU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Scan {
    pub floor: usize,
    pub f2: usize,
}

/// Diagnostics of the chunking rules for one execute (only while chunking is on).
#[derive(Default)]
pub(super) struct Why {
    lost_floor: u64,
    before_f2: u64,
}

impl Why {
    /// One recorded command step of `ns`, `done` commands recorded after it.
    pub(super) fn step(&mut self, ns: u64, done: usize, scan: &Scan, flushed: bool, r: Reason) {
        if done <= scan.f2 {
            self.before_f2 += ns;
        }
        if !flushed {
            if r == Reason::Floor {
                self.lost_floor += ns;
            }
            LOST.with(|l| {
                let mut a = l.get();
                a[r as usize] += ns;
                l.set(a);
            });
        }
    }

    /// The execute is recorded: adds its tallies to the run's.
    pub(super) fn done(self, scan: &Scan, lists: &[Vec<Command>]) {
        let total: usize = lists.iter().map(Vec::len).sum();
        let mut w = WHY.lock().unwrap_or_else(|e| e.into_inner());
        w.execs += 1;
        w.before_f2 += self.before_f2;
        w.before_floor += self.lost_floor;
        if scan.floor > 0 {
            w.floor_pos += 1;
            if scan.floor >= total {
                w.floor_end += 1;
            }
            if let Some(c) = lists.iter().flatten().nth(scan.floor - 1) {
                let name = format!("{c:?}");
                let name = name
                    .split([' ', '{', '('])
                    .next()
                    .unwrap_or_default()
                    .to_string();
                *w.kinds.entry(name).or_default() += self.lost_floor;
            }
        }
    }
}

#[derive(Default)]
struct WhyTotals {
    execs: u64,
    floor_pos: u64,
    floor_end: u64,
    before_f2: u64,
    before_floor: u64,
    kinds: std::collections::BTreeMap<String, u64>,
}

static WHY: std::sync::Mutex<WhyTotals> = std::sync::Mutex::new(WhyTotals {
    execs: 0,
    floor_pos: 0,
    floor_end: 0,
    before_f2: 0,
    before_floor: 0,
    kinds: std::collections::BTreeMap::new(),
});

/// At the end of the run: the totals of the diagnostics above, when any execute was chunked.
pub(super) fn print_why() {
    let w = WHY.lock().unwrap_or_else(|e| e.into_inner());
    if w.execs == 0 {
        return;
    }
    let mut kinds: Vec<_> = w.kinds.iter().collect();
    kinds.sort_by_key(|k| std::cmp::Reverse(*k.1));
    let kinds: Vec<String> = kinds
        .iter()
        .map(|(k, v)| format!("{k} {:.1} ms", **v as f64 / 1e6))
        .collect();
    let ms = |n: u64| n as f64 / 1e6;
    eprintln!(
        "nativ64-overlap-why: execs {}, floor>0 in {}, floor_at_end {} (floor == total cmds), lost by floor kind: {}; before F2 {:.1} ms, before floor {:.1} ms",
        w.execs,
        w.floor_pos,
        w.floor_end,
        kinds.join(", "),
        ms(w.before_f2),
        ms(w.before_floor),
    );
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
        let p = period(self.gpu)?;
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
/// `WriteBottom` records a GPU write (`cmd_update_buffer` into the import) or is skipped;
/// `StreamOutput` and `Predication` are state that records nothing; `ResolveSubresource` and
/// the queries are skipped. With `level` 1 the memory copies and fills count as pure too (a
/// counterfactual for the diagnostics: they touch the CPU only in their fallbacks, which call
/// [`cpu_access`]).
fn touches_at(c: &Command, topology: u32, level: u8) -> bool {
    use Command as C;
    if level >= 1
        && matches!(
            c,
            C::CopyMemory { .. } | C::FillMemory { .. } | C::CopyBufferRegion { .. }
        )
    {
        return false;
    }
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
        | C::WaitValue { .. }
        | C::WriteBottom { .. }
        | C::StreamOutput { .. }
        | C::Predication { .. }
        | C::ResolveSubresource { .. }
        | C::BeginQuery { .. }
        | C::EndQuery { .. }
        | C::ResolveQueries { .. } => false,
        // quads are drawn as triangles through indices the CPU reads (`draw.rs`, `quads`)
        C::DrawIndexed { .. } => topology == super::draw::QUADS,
        _ => true,
    }
}

/// How many commands, counted over all the lists in order, must be recorded before the first
/// chunk may be submitted: one past the last command that may touch title memory on the CPU
/// (0: none does). The topology is followed per list as `ListState` does (`ClearState` resets it).
#[cfg(test)]
pub(super) fn floor(lists: &[Vec<Command>]) -> usize {
    scan(lists).floor
}

/// The floor, and the floors of the two counterfactuals (see [`Scan`]).
pub(super) fn scan(lists: &[Vec<Command>]) -> Scan {
    let mut at = 0;
    let mut last = [0usize; 2];
    for list in lists {
        let mut topology = 0;
        for c in list {
            at += 1;
            match c {
                Command::Topology(t) => topology = *t,
                Command::ClearState { .. } => topology = 0,
                _ => {}
            }
            for (level, l) in last.iter_mut().enumerate() {
                if touches_at(c, topology, level as u8) {
                    *l = at;
                }
            }
        }
    }
    Scan {
        floor: last[0],
        f2: last[1],
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn alternation_windows_switch_the_chunks() {
        let alt = Some((1900, 60));
        let on = |f| super::window_on(alt, f, true);
        assert!(on(1899) && !on(1900) && !on(1959) && on(1960) && on(2019));
        assert!(!on(2020) && !on(2079) && on(2080) && on(2139) && on(2140));
        assert!(!super::window_on(alt, 1900, false) && super::window_on(alt, 1960, false));
        assert!(super::window_on(None, 1900, true) && !super::window_on(None, 1900, false));
        assert_eq!(super::parse_alt(Some("1900:60")), Some((1900, 60)));
        assert_eq!(super::parse_alt(Some("1900:0")), None);
        assert_eq!(super::parse_alt(Some("x")), None);
    }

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
        assert_eq!(parse(None), None, "unset: the driver decides");
        assert_eq!(parse(Some("")), Some(None));
        assert_eq!(parse(Some("0")), Some(None));
        assert_eq!(parse(Some("1")), Some(Some(DEFAULT_PERIOD)));
        assert_eq!(parse(Some("99")), Some(None));
        assert_eq!(parse(Some("100")), Some(Some(Duration::from_micros(100))));
        assert_eq!(parse(Some("x")), Some(None));
    }

    #[test]
    fn a_cut_refuses_an_open_render_a_pending_batch_and_the_ends() {
        use super::cut;
        assert!(cut(10, 20, 5, true, false, false));
        // the empty batch rule: an indirect batch pending refuses the cut
        assert!(!cut(10, 20, 5, true, false, true));
        // no dynamic rendering open
        assert!(!cut(10, 20, 5, true, true, false));
        // the period has not passed
        assert!(!cut(10, 20, 5, false, false, false));
        // the floor is not passed yet
        assert!(!cut(4, 20, 5, true, false, false));
        assert!(cut(5, 20, 5, true, false, false));
        // no cut at the end of the recording
        assert!(!cut(20, 20, 5, true, false, false));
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
            Command::CopyTextureRegion {
                dst: crate::d3d12::command::CopyLocation::Subresource {
                    resource: 0,
                    index: 0,
                },
                x: 0,
                y: 0,
                z: 0,
                src: crate::d3d12::command::CopyLocation::Subresource {
                    resource: 0,
                    index: 0,
                },
                source_box: None,
                flags: 0,
            },
        ];
        for k in kinds {
            assert_eq!(
                floor(&[vec![dispatch(), k.clone(), dispatch()]]),
                2,
                "{k:?}"
            );
        }
    }

    /// The kinds whose record path never reads or writes title memory on the CPU set no floor,
    /// even last in the list (where the title puts its bottom-of-pipe writes).
    #[test]
    fn gpu_writes_state_and_skipped_kinds_set_no_floor() {
        let kinds = [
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
            Command::EndQuery {
                heap: 0,
                kind: 0,
                index: 0,
            },
            Command::ResolveQueries {
                heap: 0,
                kind: 0,
                first: 0,
                count: 0,
                buffer: 0,
                offset: 0,
            },
        ];
        for k in kinds {
            assert_eq!(
                floor(&[vec![dispatch(), dispatch(), k.clone()]]),
                0,
                "{k:?}"
            );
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
    fn the_counterfactual_floors_ignore_what_may_be_proved_harmless() {
        let query = Command::BeginQuery {
            heap: 0,
            kind: 0,
            index: 0,
        };
        let list = vec![
            dispatch(),
            copy_memory(),
            dispatch(),
            query,
            dispatch(),
            dispatch(),
        ];
        let s = scan(&[list]);
        assert_eq!((s.floor, s.f2), (2, 0));
        assert_eq!(scan(&[vec![dispatch()]]), Scan::default());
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
        assert_eq!(
            (b.overlap_blocker(), b.overlap_period()),
            (Some("pass map"), None)
        );
        b.pm.active = false;
        b.view = Some(Box::new(super::super::debugview::DebugView::new(
            "depth".into(),
        )));
        assert_eq!(b.overlap_blocker(), Some("debug view"));
        b.view = None;
        b.replay_selection = Some(ReplaySelection::new(ReplayPasses::parse("1").unwrap()));
        assert_eq!(b.overlap_blocker(), Some("replay selection"));
        b.replay_selection = None;
        b.overlay = Some(super::super::overlay::Overlay::new());
        assert_eq!(
            (b.overlap_blocker(), b.overlap_period()),
            (Some("overlay"), None)
        );
        b.overlay = None;
        assert_eq!(b.overlap_blocker(), None);
        drop(_on);
        let _off = force(None);
        assert_eq!(b.overlap_period(), None, "the variable is off");
    }
}
