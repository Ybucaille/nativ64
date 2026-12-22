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
//!
//! `NATIV64_SLOW_GPU=1` (off otherwise) arms a second, independent instrument the first time a
//! submission's fence wait reaches a second, without the warm-up of `warmup.rs`: from then on, every command of every submission
//! is timed on its own pool, and each slow execute prints its five longest commands (with the
//! sanitized arguments of an indirect one, read back after the submission) and the pipelines
//! skipped while compiling in that execute. The two instruments never share a query pool; with
//! both off no query is ever written.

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

/// `NATIV64_SLOW_GPU=1` turns on the timing armed by the first slow submission: a run never
/// changes by itself without it.
fn slow_gpu_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| slow_gpu_asked(std::env::var("NATIV64_SLOW_GPU").ok().as_deref()))
}

fn slow_gpu_asked(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Whether an execute whose fence waits took `wait_ns` starts timing every submission.
fn arm_on_slow(wait_ns: u64, already_timed: bool, switch_on: bool) -> bool {
    switch_on && !already_timed && wait_ns >= super::profile::SLOW_EXECUTE.as_nanos() as u64
}

/// Whether the arguments of a command of this kind are copied back to the host buffer. A copy
/// is a transfer command: it cannot be recorded inside the rendering instance of a draw, so
/// only dispatches (`cs`, `cs-indirect`) have theirs read back.
fn reads_back(kind: &str) -> bool {
    kind.starts_with("cs")
}

/// The sanitized arguments of an indirect command, noted before and read back after the
/// submission (a copy of the first record lands in this instrument's host buffer).
#[derive(Clone, Copy)]
pub(super) struct Note {
    /// The record buffer and byte offset the GPU ran (the sanitized copy, not the title's
    /// memory), and the count word (a null buffer when uncounted).
    pub buffer: vk::Buffer,
    pub at: u64,
    pub count_buffer: vk::Buffer,
    pub count_at: u64,
    pub max: u32,
    pub counted: bool,
    /// Read back once the submission is done: the first record's three words, the count word.
    pub first: [u32; 3],
    pub ran: u32,
}

impl Note {
    /// From a call ready to record: its sanitized arguments.
    pub fn of(i: &super::indirect::Indirect) -> Self {
        Note {
            buffer: i.buffer,
            at: i.offset,
            count_buffer: i.count.map_or(vk::Buffer::null(), |c| c.0),
            count_at: i.count.map_or(0, |c| c.1),
            max: i.max,
            counted: i.count.is_some(),
            first: [0; 3],
            ran: 0,
        }
    }
}

/// One timed command of the last collected submission.
struct Cmd {
    key: (u64, &'static str),
    groups: [u32; 3],
    ticks: u64,
    note: Option<Note>,
}

/// The line of a slow submission: its `ticks`, and its 5 longest commands.
fn slow_submission_line(
    ticks: u64,
    cmds: &[Cmd],
    period: f64,
    names: &HashMap<u64, String>,
) -> String {
    let ms = |t: u64| t as f64 * period / 1e6;
    let mut top: Vec<&Cmd> = cmds.iter().collect();
    top.sort_by_key(|c| std::cmp::Reverse(c.ticks));
    let list: Vec<String> = top
        .into_iter()
        .take(5)
        .map(|c| {
            let mut s = format!(
                "{} #{} {} {:.2} ms groups {:?}",
                c.key.1,
                c.key.0,
                names.get(&c.key.0).map_or("", String::as_str),
                ms(c.ticks),
                c.groups
            );
            if let Some(n) = c.note {
                s += &format!(
                    " args first {:?} max {} {}{}",
                    n.first,
                    n.max,
                    if n.counted { "counted" } else { "uncounted" },
                    if n.counted {
                        format!(" ran {}", n.ran)
                    } else {
                        String::new()
                    },
                );
            }
            s
        })
        .collect();
    format!(
        "nativ64-gputime: slow submission {:.1} ms, {} commands; top: {}",
        ms(ticks),
        cmds.len(),
        list.join("; ")
    )
}

/// The pipelines whose draws and dispatches were skipped while compiling in one execute:
/// serial, skips, name (at most `Self::CAP`).
#[derive(Default)]
pub(super) struct CompilingSkips(Vec<(u64, u32, String)>);

impl CompilingSkips {
    const CAP: usize = 16;

    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    pub(super) fn note(&mut self, serial: u64, name: impl FnOnce() -> String) {
        if let Some(e) = self.0.iter_mut().find(|e| e.0 == serial) {
            e.1 += 1;
        } else if self.0.len() < Self::CAP {
            self.0.push((serial, 1, name()));
        }
    }

    pub(super) fn line(&self) -> Option<String> {
        if self.0.is_empty() {
            return None;
        }
        let l: Vec<String> = self
            .0
            .iter()
            .map(|(s, n, name)| format!("#{s} x{n} {name}"))
            .collect();
        Some(format!(
            "nativ64-gputime: skipped while compiling in this execute: {}",
            l.join(", ")
        ))
    }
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

/// The host buffer an armed instrument copies the sanitized indirect records to: 16 bytes
/// per timed command, persistently mapped.
fn args_buffer(gpu: &Gpu) -> Option<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
    let d = &gpu.device;
    let len = u64::from(MAX_TIMED) * 16;
    // SAFETY: a valid description; the buffer and memory are released by `destroy`.
    unsafe {
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(len)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
            .ok()?;
        let req = d.get_buffer_memory_requirements(buffer);
        let ty = gpu.memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let memory = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )
            .ok()?;
        if d.bind_buffer_memory(buffer, memory, 0).is_err() {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            return None;
        }
        let ptr = d
            .map_memory(memory, 0, len, vk::MemoryMapFlags::empty())
            .ok()?;
        Some((buffer, memory, ptr as *mut u8))
    }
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
    /// The commands of the submission being recorded: pipeline serial, kind, groups (zero
    /// when unknown on the CPU) and indirect arguments.
    pending: Vec<Cmd>,
    /// Timing started by the first slow submission (`NATIV64_SLOW_GPU`): no periodic report,
    /// and the indirect arguments are copied back to `args`.
    armed: bool,
    /// The longest submission collected since `new_execute`: its ticks and commands.
    last_ticks: u64,
    last: Vec<Cmd>,
    /// Host buffer the sanitized indirect records of the armed instrument are copied to
    /// (16 bytes per timed command: the first record's three words, the count word).
    args: Option<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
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
    /// The warm-up of a mostly idle replay: none in the armed instrument, which only writes
    /// timestamps.
    gate: Option<Gate>,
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

    /// Timing started by a slow submission (no periodic report, its own pool), when the
    /// switch allows it and it is not armed already.
    pub(super) fn arm_on_slow(gpu: &Gpu, wait_ns: u64, already_armed: bool) -> Option<Self> {
        if !arm_on_slow(wait_ns, already_armed, slow_gpu_on()) {
            return None;
        }
        let mut t = Self::new_armed(gpu)?;
        t.args = args_buffer(gpu);
        eprintln!(
            "nativ64-gputime: timing every submission from now on (a submission waited {} ms)",
            wait_ns / 1_000_000
        );
        Some(t)
    }

    /// The instrument a slow submission arms: timestamps only.
    fn new_armed(gpu: &Gpu) -> Option<Self> {
        let mut t = Self::new(gpu, 5)?;
        t.armed = true;
        t.active = true;
        t.gate = None;
        Some(t)
    }

    /// At the start of an execute.
    pub(super) fn new_execute(&mut self) {
        self.last_ticks = 0;
        self.last.clear();
    }

    /// The line of the longest submission of this execute, if one was timed.
    pub(super) fn slow_line(&self) -> Option<String> {
        (!self.last.is_empty())
            .then(|| slow_submission_line(self.last_ticks, &self.last, self.period, &self.names))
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
            armed: false,
            last_ticks: 0,
            last: Vec::new(),
            args: None,
            names: HashMap::default(),
            totals: Totals::default(),
            frames: 0,
            taken_ticks: 0,
            taken_frames: 0,
            all_ticks: 0,
            presented_total: 0,
            active: super::split::in_window(1),
            gate: Some(Gate::new()),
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
        if let Some(g) = self.gate.as_mut().filter(|_| self.active) {
            g.before(gpu);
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
        if let Some(g) = self.gate.as_mut() {
            g.record(d, cb);
        }
        self.stamp(d, cb, 0);
    }

    /// At the end of it.
    pub(super) fn end(&mut self, d: &Device, cb: vk::CommandBuffer) {
        if !self.active {
            return;
        }
        self.stamp(d, cb, 1);
        if self.armed {
            // the records copied back are read by the host after the fence
            let copied = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            // SAFETY: `cb` is recording outside a rendering instance.
            unsafe {
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &copied,
                    &[],
                    &[],
                )
            };
        }
        if let Some(g) = self.gate.as_mut() {
            g.recorded();
        }
    }

    /// Before a command of the pipeline `serial` (`kind`: `cs`, `draw`, `mesh`, ...), with
    /// its indirect arguments when it has some; true when `after` must follow it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn before(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        serial: u64,
        kind: &'static str,
        groups: [u32; 3],
        indirect: Option<Note>,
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
        if self.armed && reads_back(kind) {
            if let (Some(n), Some((args, _, _))) = (indirect, self.args) {
                // the sanitized first record (and the count word) copied back for `collect`
                let slot = u64::from(i) * 16;
                // the barrier after the sanitizer covers the indirect read only: this one makes
                // what it wrote (or the title's own writes of the records) visible to the copy
                let written = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                // SAFETY: `cb` is recording outside a rendering instance (`reads_back`); the
                // source buffers have `TRANSFER_SRC` and, like `args`, live until the
                // submission is waited for; `args` stays mapped until `destroy`.
                unsafe {
                    d.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &written,
                        &[],
                        &[],
                    );
                    d.cmd_copy_buffer(
                        cb,
                        n.buffer,
                        args,
                        &[vk::BufferCopy::default()
                            .src_offset(n.at)
                            .dst_offset(slot)
                            .size(12)],
                    );
                    if n.counted {
                        d.cmd_copy_buffer(
                            cb,
                            n.count_buffer,
                            args,
                            &[vk::BufferCopy::default()
                                .src_offset(n.count_at)
                                .dst_offset(slot + 12)
                                .size(4)],
                        );
                    }
                }
            }
        }
        self.pending.push(Cmd {
            key: (serial, kind),
            groups,
            ticks: 0,
            note: indirect,
        });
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
        let verdict = self.gate.as_mut().and_then(Gate::after);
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
        }
        // the `gpu` columns of `NATIV64_SPLIT` come from one instrument: the armed one times
        // the same submissions again, and in the margin frames too
        if valid && !self.armed {
            let cmds: u64 = (0..self.pending.len()).map(|i| span(2 + 2 * i)).sum();
            super::split::gpu(
                (span(0) as f64 * self.period) as u64,
                (cmds as f64 * self.period) as u64,
            );
        }
        let longest = self.armed && span(0) >= self.last_ticks;
        if longest {
            self.last_ticks = span(0);
            self.last.clear();
        }
        for (i, mut c) in self.pending.drain(..).enumerate() {
            c.ticks = span(2 + 2 * i);
            if let Some(want) = calls_of() {
                if let Some(n) = self.names.get(&c.key.0).filter(|n| n.contains(want)) {
                    eprintln!(
                        "nativ64-gputime: call {} {:?} {:.3} ms {n}{tag}",
                        c.key.1,
                        c.groups,
                        c.ticks as f64 * self.period / 1e6
                    );
                }
            }
            if valid {
                self.totals.add(c.key, c.groups, c.ticks);
            }
            if longest {
                if let (Some(n), Some((_, _, ptr))) = (c.note.as_mut(), self.args) {
                    // SAFETY: the submission is waited for: the copies of this instrument
                    // landed in its host buffer (coherent, mapped).
                    let slot = u64::from(i as u32) * 16;
                    let base = unsafe { (ptr.add(slot as usize)) as *const u32 };
                    n.first = std::array::from_fn(|k| unsafe { base.add(k).read_volatile() });
                    if n.counted {
                        n.ran = unsafe { base.add(3).read_volatile() };
                    }
                }
                self.last.push(c);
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
        let gate = self.gate.as_ref().filter(|_| super::warmup::enabled());
        if let Some(gate) = gate.filter(|_| valid + invalid > 0) {
            let range = seen.map_or("state unknown".to_string(), |(lo, hi)| {
                format!(
                    "core {}-{} of {} MHz, memory {}-{} of {} MHz, PCIe gen {}-{} of {}",
                    lo.gr, hi.gr, hi.gr_max, lo.mem, hi.mem, hi.mem_max, lo.gen, hi.gen, hi.gen_max
                )
            });
            eprintln!(
                "nativ64-gputime: state: {valid} submissions timed in state, {invalid} out of state \
                 (left out); {range}; warm-up: {} loads, {} dispatches",
                gate.loads, gate.dispatches
            );
        }
        if totals.submissions == 0 || self.armed {
            return;
        }
        for l in totals.lines(frames, self.period, self.listed, &self.names) {
            eprintln!("{l}");
        }
    }

    pub(super) fn destroy(&self, d: &Device) {
        // SAFETY: the device is idle.
        unsafe { d.destroy_query_pool(self.pool, None) };
        if let Some((buffer, memory, ptr)) = self.args {
            // SAFETY: the device is idle; the mapping is ours.
            unsafe {
                d.unmap_memory(memory);
                let _ = ptr;
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
        }
        if let Some(g) = &self.gate {
            g.destroy(d);
        }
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

    fn cmd(serial: u64, ticks: u64, note: Option<Note>) -> Cmd {
        Cmd {
            key: (serial, "cs-indirect"),
            groups: [0; 3],
            ticks,
            note,
        }
    }

    #[test]
    fn only_dispatches_have_their_arguments_copied_back() {
        assert!(reads_back("cs") && reads_back("cs-indirect"));
        // a draw is recorded inside a rendering instance, where a copy is invalid
        for k in ["draw", "mesh", "draw-indirect", "mesh-indirect"] {
            assert!(!reads_back(k), "{k}");
        }
    }

    #[test]
    fn a_slow_wait_arms_the_timing_once_unless_switched_off() {
        let s = 1_000_000_000;
        assert!(arm_on_slow(s, false, true));
        assert!(!arm_on_slow(s - 1, false, true));
        assert!(!arm_on_slow(s, true, true));
        assert!(!arm_on_slow(s, false, false));
    }

    #[test]
    fn the_slow_timing_is_off_unless_asked_for() {
        assert!(slow_gpu_asked(Some("1")));
        for v in [None, Some("0"), Some(""), Some("yes")] {
            assert!(!slow_gpu_asked(v), "{v:?}");
        }
    }

    /// The warm-up gate loads the card and waits for `nvidia-smi`: never in a run being played.
    #[test]
    fn the_armed_timing_has_no_warm_up_gate() {
        let Some(g) = gpu_or_skip() else { return };
        let Some(t) = GpuTimes::new_armed(&g) else {
            return;
        };
        assert!(t.armed && t.active && t.gate.is_none());
        t.destroy(&g.device);
    }

    #[test]
    fn the_slow_line_keeps_the_five_longest_and_shows_the_records() {
        let names: HashMap<u64, String> = [(3, "compute=ab".to_string())].into_iter().collect();
        let note = Note {
            buffer: vk::Buffer::null(),
            at: 0,
            count_buffer: vk::Buffer::null(),
            count_at: 0,
            max: 64,
            counted: true,
            first: [7, 1, 1],
            ran: 5,
        };
        let mut v: Vec<Cmd> = (1..=7).map(|i| cmd(i + 10, i * 1_000_000, None)).collect();
        v.push(cmd(3, 9_000_000, Some(note)));
        let l = slow_submission_line(30_000_000, &v, 1.0, &names);
        assert!(
            l.starts_with("nativ64-gputime: slow submission 30.0 ms, 8 commands; top: "),
            "{l}"
        );
        let top = l.split("top: ").nth(1).unwrap();
        assert_eq!(top.split("; ").count(), 5, "{l}");
        assert!(
            top.starts_with(
                "cs-indirect #3 compute=ab 9.00 ms groups [0, 0, 0] args first [7, 1, 1] max 64 counted ran 5"
            ),
            "{l}"
        );
        assert!(top.contains("#17  7.00 ms") && !top.contains("#11 "), "{l}");
    }

    #[test]
    fn skips_while_compiling_count_repeats_and_stop_at_sixteen() {
        let mut c = CompilingSkips::default();
        assert!(c.line().is_none());
        for _ in 0..3 {
            c.note(5, || "five".into());
        }
        for s in 100..130 {
            c.note(s, || format!("p{s}"));
        }
        c.note(5, || unreachable!());
        assert_eq!(c.0.len(), 16);
        let l = c.line().unwrap();
        assert!(
            l.contains(": #5 x4 five, #100 x1 p100, #101 x1 p101"),
            "{l}"
        );
        assert!(l.ends_with("#114 x1 p114"), "{l}");
        c.clear();
        assert!(c.line().is_none());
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
                assert!(t.before(d, cb, 7, "cs", [1, 2, 3], None, || "cs".into()));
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

    #[test]
    fn both_instruments_time_one_submission_on_their_own_pools() {
        let Some(g) = gpu_or_skip() else { return };
        let (Some(mut a), Some(mut b)) = (GpuTimes::new(&g, 4), GpuTimes::new(&g, 5)) else {
            return;
        };
        assert_ne!(a.pool, b.pool, "the two instruments never share a pool");
        g.submit_once(|d, cb| {
            a.begin(d, cb);
            b.begin(d, cb);
            assert!(a.before(d, cb, 7, "cs", [1, 1, 1], None, || "cs".into()));
            assert!(b.before(d, cb, 7, "cs", [1, 1, 1], None, || "cs".into()));
            a.after(d, cb);
            b.after(d, cb);
            a.end(d, cb);
            b.end(d, cb);
        })
        .unwrap();
        a.collect(&g.device);
        b.collect(&g.device);
        assert_eq!(a.totals.submissions, 1);
        assert_eq!(b.totals.submissions, 1);
        a.destroy(&g.device);
        b.destroy(&g.device);
    }

    #[test]
    fn a_slow_submission_in_chunks_is_timed_per_chunk_and_read_once() {
        let Some(g) = gpu_or_skip() else { return };
        let Some(mut t) = GpuTimes::new(&g, 5) else {
            return;
        };
        t.armed = true;
        t.active = true;
        g.submit_chunked(|d, chunks| {
            let cb = chunks.cb();
            t.begin(d, cb);
            assert!(t.before(d, cb, 7, "cs", [1, 1, 1], None, || "cs".into()));
            t.after(d, cb);
            chunks.flush(d);
            let cb = chunks.cb();
            assert!(t.before(d, cb, 8, "cs", [2, 1, 1], None, || "cs2".into()));
            t.after(d, cb);
            t.end(d, cb);
        })
        .unwrap();
        t.collect(&g.device);
        assert_eq!(t.totals.submissions, 1);
        assert_eq!(
            t.totals.programs.len(),
            2,
            "one command timed in each chunk"
        );
        assert!(
            t.slow_line().is_some(),
            "the whole submission read after the last chunk"
        );
        t.new_execute();
        assert!(t.slow_line().is_none());
        t.destroy(&g.device);
    }
}
