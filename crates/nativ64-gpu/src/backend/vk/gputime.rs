//! Optional GPU timing of the replayed commands (`NATIV64_GPU_TIMES=<n>`): a timestamp before
//! and after each compute dispatch, indirect execution, draw and mesh dispatch of a replayed
//! submission, and one at each end of the command buffer. Every 60 presented frames, and when
//! the backend ends (a replayed capture presents only a few), the `n` programs with the most
//! GPU time are printed to stderr (per frame: milliseconds, commands, groups), by pipeline and
//! kind of command, with the total of the timed commands and of the submissions, then reset. A submission times at most `MAX_TIMED` commands; the rest are
//! counted as untimed. Draws of one rendering instance overlap on the GPU: their times are the
//! span between two bottom-of-pipe stamps, so they share the overlap rather than add up.
//!
//! A mostly idle replay is timed with the card in a low power state: see `warmup.rs`. Before
//! each timed submission the card is loaded (when idle) and its clocks and bus generation are
//! read; a submission timed out of the title's state is marked invalid and left out of the
//! report (`NATIV64_GPU_WARMUP=0` turns this off).

use super::warmup::{Gate, State, Verdict};
use super::Gpu;
use crate::fx::HashMap;
use ash::{vk, Device};
use std::sync::OnceLock;

/// The commands timed in one submission.
const MAX_TIMED: u32 = 16384;
/// Two per command, and the two of the command buffer.
const QUERIES: u32 = 2 * MAX_TIMED + 2;

/// `NATIV64_GPU_TIMES_ISOLATE=1`: a full barrier before each timed compute command, so that
/// its span is the command alone (its execution), not the wait for what came before. Run the
/// same replay with and without it: the difference is the synchronization bubble.
fn isolate() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("NATIV64_GPU_TIMES_ISOLATE").as_deref() == Ok("1"))
}

/// `NATIV64_GPU_TIMES_CALLS=<text>`: every timed command whose program name contains `text`
/// (a blob hash) is also printed on its own: groups and milliseconds, in submission order.
fn calls_of() -> Option<&'static str> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    V.get_or_init(|| std::env::var("NATIV64_GPU_TIMES_CALLS").ok())
        .as_deref()
        .filter(|v| !v.is_empty())
}

/// How many programs a report lists: None when timing is off.
fn listed() -> Option<usize> {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| {
        // the window of `NATIV64_SPLIT` lists twenty programs, unless asked otherwise
        let v = std::env::var("NATIV64_GPU_TIMES")
            .ok()
            .or_else(|| super::split::enabled().then(|| "20".to_string()))?;
        match v.parse() {
            Ok(0) => None,
            Ok(n) => Some(n),
            Err(_) => (!v.is_empty()).then_some(20),
        }
    })
}

#[derive(Default)]
struct Program {
    ticks: u64,
    dispatches: u64,
    /// The group counts of the longest dispatch, and its ticks.
    longest: ([u32; 3], u64),
}

/// The sums since the last report.
#[derive(Default)]
struct Totals {
    /// By pipeline serial and kind of command (`cs`, `cs-indirect`, `draw`, `mesh`, ...).
    programs: HashMap<(u64, &'static str), Program>,
    submissions: u64,
    submission_ticks: u64,
    untimed: u64,
}

impl Totals {
    fn add(&mut self, key: (u64, &'static str), groups: [u32; 3], ticks: u64) {
        let p = self.programs.entry(key).or_default();
        p.ticks += ticks;
        p.dispatches += 1;
        if ticks >= p.longest.1 {
            p.longest = (groups, ticks);
        }
    }

    /// The report of `frames` frames, `period` nanoseconds per tick.
    fn lines(
        &self,
        frames: u64,
        period: f64,
        n: usize,
        names: &HashMap<u64, String>,
    ) -> Vec<String> {
        let ms = |ticks: u64| ticks as f64 * period / 1e6 / frames.max(1) as f64;
        let mut all: Vec<_> = self.programs.iter().collect();
        all.sort_by(|a, b| b.1.ticks.cmp(&a.1.ticks).then(a.0.cmp(b.0)));
        let dispatch: u64 = all.iter().map(|p| p.1.ticks).sum();
        let count: u64 = all.iter().map(|p| p.1.dispatches).sum();
        let mut out = vec![format!(
            "nativ64-gputime: per frame over {frames}: submissions {:.2} ms ({:.1}), \
             commands {:.2} ms ({:.1}), programs {}, untimed {}",
            ms(self.submission_ticks),
            self.submissions as f64 / frames.max(1) as f64,
            ms(dispatch),
            count as f64 / frames.max(1) as f64,
            all.len(),
            self.untimed,
        )];
        for ((serial, kind), p) in all.into_iter().take(n) {
            out.push(format!(
                "nativ64-gputime:   {:9.3} ms {:7.2}x longest {:?} {:.3} ms pipeline {serial} {kind} {}",
                ms(p.ticks),
                p.dispatches as f64 / frames.max(1) as f64,
                p.longest.0,
                p.longest.1 as f64 * period / 1e6,
                names.get(serial).map_or("", String::as_str),
            ));
        }
        out
    }
}

pub(super) struct GpuTimes {
    pool: vk::QueryPool,
    /// Nanoseconds per tick, and the valid bits of a timestamp.
    period: f64,
    mask: u64,
    listed: usize,
    /// The commands of the submission being recorded: pipeline serial, kind and groups (zero
    /// when unknown on the CPU).
    pending: Vec<((u64, &'static str), [u32; 3])>,
    /// What each pipeline serial timed so far is.
    names: HashMap<u64, String>,
    totals: Totals,
    /// Frames presented since the last report.
    frames: u64,
    /// The submission ticks and frames already read by `take_frame_ms`.
    taken_ticks: u64,
    taken_frames: u64,
    /// The submission ticks of all submissions, valid or not (the overlay's frame time).
    all_ticks: u64,
    /// Frames presented in all, and whether the frame being built is timed (always, but in the
    /// window of `NATIV64_SPLIT`: the commands of the other frames carry no timestamps).
    presented_total: u64,
    active: bool,
    gate: Gate,
    /// Since the last report: submissions timed in state, out of state, and the card's lowest
    /// and highest core clock and lowest bus generation read for them.
    valid: u64,
    invalid: u64,
    seen: Option<(State, State)>,
}

impl GpuTimes {
    /// None when timing is off, or the queue has no timestamps.
    pub(super) fn from_env(gpu: &Gpu) -> Option<Self> {
        Self::new(gpu, listed()?)
    }

    fn new(gpu: &Gpu, listed: usize) -> Option<Self> {
        let (period, bits) = gpu.timestamps();
        if bits == 0 {
            eprintln!("nativ64-gputime: the queue has no timestamps");
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(QUERIES);
        // SAFETY: a valid description; the pool is destroyed by `destroy`.
        let pool = unsafe { gpu.device.create_query_pool(&info, None) }.ok()?;
        Some(GpuTimes {
            pool,
            period,
            mask: u64::MAX >> (64 - bits.min(64)),
            listed,
            pending: Vec::new(),
            names: HashMap::default(),
            totals: Totals::default(),
            frames: 0,
            taken_ticks: 0,
            taken_frames: 0,
            all_ticks: 0,
            presented_total: 0,
            active: super::split::in_window(1),
            gate: Gate::new(),
            valid: 0,
            invalid: 0,
            seen: None,
        })
    }

    fn stamp(&self, d: &Device, cb: vk::CommandBuffer, query: u32) {
        // SAFETY: `cb` is recording, the query was reset at the start of the submission and
        // is written once in it.
        unsafe {
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, query)
        }
    }

    /// Before the recording of a timed submission: loads the card if it is idle, and reads
    /// its state (the load is waited for, so it never overlaps the timed commands).
    pub(super) fn prepare(&mut self, gpu: &Gpu) {
        if self.active {
            self.gate.before(gpu);
        }
    }

    /// At the start of a submission's command buffer.
    pub(super) fn begin(&mut self, d: &Device, cb: vk::CommandBuffer) {
        self.pending.clear();
        if !self.active {
            return;
        }
        // SAFETY: `cb` is recording outside a rendering instance; the last submission that
        // used the pool was waited for.
        unsafe { d.cmd_reset_query_pool(cb, self.pool, 0, QUERIES) };
        // the load (if the card is idle), behind a full barrier, before the first timestamp
        self.gate.record(d, cb);
        self.stamp(d, cb, 0);
    }

    /// At the end of it.
    pub(super) fn end(&mut self, d: &Device, cb: vk::CommandBuffer) {
        if !self.active {
            return;
        }
        self.stamp(d, cb, 1);
        self.gate.recorded();
    }

    /// Before a command of the pipeline `serial` (`kind`: `cs`, `draw`, `mesh`, ...); true when
    /// `after` must follow it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn before(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        serial: u64,
        kind: &'static str,
        groups: [u32; 3],
        name: impl FnOnce() -> String,
    ) -> bool {
        if !self.active {
            return false;
        }
        let i = self.pending.len() as u32;
        if i >= MAX_TIMED {
            self.totals.untimed += 1;
            return false;
        }
        self.names.entry(serial).or_insert_with(name);
        self.pending.push(((serial, kind), groups));
        if isolate() && kind.starts_with("cs") {
            let all = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            // SAFETY: `cb` is recording outside a rendering instance (compute commands end it).
            unsafe {
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &all,
                    &[],
                    &[],
                )
            };
        }
        self.stamp(d, cb, 2 + 2 * i);
        true
    }

    pub(super) fn after(&self, d: &Device, cb: vk::CommandBuffer) {
        let i = self.pending.len() as u32 - 1;
        self.stamp(d, cb, 3 + 2 * i);
    }

    /// Adds the times of the submission that was waited for.
    pub(super) fn collect(&mut self, d: &Device) {
        if !self.active {
            return;
        }
        let mut times = vec![0u64; 2 + 2 * self.pending.len()];
        // SAFETY: the first `times.len()` queries were all written by the finished submission.
        let read = unsafe {
            d.get_query_pool_results(
                self.pool,
                0,
                &mut times,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        if read.is_err() {
            return;
        }
        let span = |a: usize| times[a + 1].wrapping_sub(times[a]) & self.mask;
        self.all_ticks += span(0);
        let verdict = self.gate.after();
        let valid = verdict.is_none_or(|v| v.valid);
        let state = verdict.and_then(|v: Verdict| v.state);
        if let Some(s) = state {
            self.seen = Some(match self.seen {
                None => (s, s),
                Some((lo, hi)) => (
                    State {
                        gr: lo.gr.min(s.gr),
                        mem: lo.mem.min(s.mem),
                        gen: lo.gen.min(s.gen),
                        ..lo
                    },
                    State {
                        gr: hi.gr.max(s.gr),
                        mem: hi.mem.max(s.mem),
                        gen: hi.gen.max(s.gen),
                        ..hi
                    },
                ),
            });
        }
        if valid {
            self.valid += 1;
        } else {
            self.invalid += 1;
        }
        let tag = match (verdict, state) {
            (Some(_), Some(s)) if !valid => format!(" INVALID ({})", s.text()),
            (Some(_), Some(s)) => format!(" ({})", s.text()),
            (Some(_), None) if !valid => " INVALID (state not read)".into(),
            (Some(_), None) => " (state unknown)".into(),
            (None, _) => String::new(),
        };
        if valid {
            self.totals.submissions += 1;
            self.totals.submission_ticks += span(0);
            let cmds: u64 = (0..self.pending.len()).map(|i| span(2 + 2 * i)).sum();
            super::split::gpu(
                (span(0) as f64 * self.period) as u64,
                (cmds as f64 * self.period) as u64,
            );
        }
        for (i, (key, groups)) in self.pending.drain(..).enumerate() {
            if let Some(want) = calls_of() {
                if let Some(n) = self.names.get(&key.0).filter(|n| n.contains(want)) {
                    eprintln!(
                        "nativ64-gputime: call {} {:?} {:.3} ms {n}{tag}",
                        key.1,
                        groups,
                        span(2 + 2 * i) as f64 * self.period / 1e6
                    );
                }
            }
            if valid {
                self.totals.add(key, groups, span(2 + 2 * i));
            }
        }
    }

    /// At each present.
    pub(super) fn presented(&mut self) {
        self.presented_total += 1;
        // the frames of the window only, when there is one
        if self.active {
            self.frames += 1;
        }
        self.active = super::split::in_window(self.presented_total + 1);
        // the window just ended: its one report
        if let Some((from, count)) = super::split::window() {
            if self.presented_total + 1 == from + count {
                self.report();
            }
        }
    }

    /// A replay starts at the captured frame's number: the window is read in those.
    pub(super) fn set_frames(&mut self, frames: u64) {
        self.presented_total = frames;
        self.active = super::split::in_window(frames + 1);
    }

    /// The report every 60 frames: none with a window, which reports once at its end.
    pub(super) fn report_periodic(&mut self) {
        if !super::split::enabled() {
            self.report();
        }
    }

    /// The mean GPU milliseconds of the submissions per presented frame since the last call,
    /// from the counters `report` also uses: None when nothing was timed.
    pub(super) fn take_frame_ms(&mut self) -> Option<f64> {
        let ticks = self.all_ticks;
        let frames = self.frames;
        let dt = ticks.saturating_sub(self.taken_ticks);
        let df = frames.saturating_sub(self.taken_frames);
        self.taken_ticks = ticks;
        self.taken_frames = frames;
        (df > 0).then(|| dt as f64 * self.period / 1e6 / df as f64)
    }

    /// Prints the times of the frames presented since the last report, if any was timed.
    pub(super) fn report(&mut self) {
        let totals = std::mem::take(&mut self.totals);
        let frames = std::mem::take(&mut self.frames);
        let (valid, invalid) = (
            std::mem::take(&mut self.valid),
            std::mem::take(&mut self.invalid),
        );
        let seen = self.seen.take();
        if valid + invalid > 0 && super::warmup::enabled() {
            let range = seen.map_or("state unknown".to_string(), |(lo, hi)| {
                format!(
                    "core {}-{} of {} MHz, memory {}-{} of {} MHz, PCIe gen {}-{} of {}",
                    lo.gr, hi.gr, hi.gr_max, lo.mem, hi.mem, hi.mem_max, lo.gen, hi.gen, hi.gen_max
                )
            });
            eprintln!(
                "nativ64-gputime: state: {valid} submissions timed in state, {invalid} out of state \
                 (left out); {range}; warm-up: {} loads, {} dispatches",
                self.gate.loads, self.gate.dispatches
            );
        }
        if totals.submissions == 0 {
            return;
        }
        for l in totals.lines(frames, self.period, self.listed, &self.names) {
            eprintln!("{l}");
        }
    }

    pub(super) fn destroy(&self, d: &Device) {
        // SAFETY: the device is idle.
        unsafe { d.destroy_query_pool(self.pool, None) };
        self.gate.destroy(d);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;

    #[test]
    fn the_report_ranks_the_programs_by_their_time_per_frame() {
        let mut t = Totals::default();
        t.add((1, "cs"), [1, 1, 1], 1_000_000);
        t.add((2, "draw"), [8, 8, 1], 4_000_000);
        t.add((2, "draw"), [16, 8, 1], 6_000_000);
        t.submissions = 4;
        t.submission_ticks = 20_000_000;
        let names = [(2, "cs b".to_string())].into_iter().collect();
        let l = t.lines(2, 1.0, 1, &names);
        assert_eq!(l.len(), 2, "{l:?}");
        assert!(
            l[0].contains("submissions 10.00 ms (2.0), commands 5.50 ms (1.5)"),
            "{}",
            l[0]
        );
        assert!(
            l[1].contains("5.000 ms    1.00x longest [16, 8, 1] 6.000 ms pipeline 2 draw cs b"),
            "{}",
            l[1]
        );
    }

    #[test]
    fn the_timestamps_of_a_submission_are_collected() {
        let Some(g) = gpu_or_skip() else { return };
        let Some(mut t) = GpuTimes::new(&g, 4) else {
            return;
        };
        for _ in 0..2 {
            g.submit_once(|d, cb| {
                t.begin(d, cb);
                assert!(t.before(d, cb, 7, "cs", [1, 2, 3], || "cs".into()));
                t.after(d, cb);
                t.end(d, cb);
            })
            .unwrap();
            t.collect(&g.device);
        }
        let p = &t.totals.programs[&(7, "cs")];
        assert_eq!((t.totals.submissions, p.dispatches), (2, 2));
        assert_eq!(t.names[&7], "cs");
        t.presented();
        t.report();
        assert!(t.totals.programs.is_empty());
        t.destroy(&g.device);
    }
}
