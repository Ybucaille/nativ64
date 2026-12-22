//! The order in which the deferred pipelines are compiled: lanes with threads of their own,
//! and the budgets a job holds while it compiles. Nothing here touches the device, so that the
//! scheduling is tested without one.
//!
//! A job is translated first when it is still console code (`Lane::Translate`, no budget),
//! then charged by its translated size: the in-process lanes take the in-process budget, the
//! helper lane the helper one. A job only ever holds one of the two: to change sides it is
//! handed back (`Step::Again`) after its permit is dropped, so no in-process permit is held
//! while a child is waited for, and no thread of an in-process lane waits for a child.

use crate::fx::HashSet;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Where a job waits and which budget it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    /// Console code: translation only, no budget.
    Translate,
    /// Compiled in this process.
    Ordinary,
    /// Compiled in this process, on a thread of its own: it may take many minutes.
    Giant,
    /// A long graphics compile: its lane's single thread is its only bound.
    Long,
    /// Compiled by a helper child, which pays the driver's memory.
    Helper,
}

pub(super) const LANES: usize = 5;

impl Lane {
    fn name(self) -> &'static str {
        match self {
            Lane::Translate => "translate",
            Lane::Ordinary => "ordinary",
            Lane::Giant => "giant",
            Lane::Long => "long",
            Lane::Helper => "helper",
        }
    }
}

/// What a job becomes after a lane's work on it.
pub(super) enum Step<J, D> {
    /// To be queued again, in the lane the job now names.
    Again(J),
    Done(D),
}

/// A compile job as the scheduler sees it.
pub(super) trait Job: Send + Sized + 'static {
    type Done: Send + 'static;
    /// The pipeline's serial: what `Scheduler::urge` names.
    fn serial(&self) -> u64;
    fn urgent(&self) -> bool;
    fn set_urgent(&mut self);
    /// The order in the queue: the expected cost.
    fn cost(&self) -> usize;
    /// The size the budgets charge (console words while untranslated).
    fn words(&self) -> usize;
    /// The kind of module, for the job log.
    fn kind(&self) -> &'static str;
    fn lane(&self) -> Lane;
    /// Called when queued: may write the words out of memory.
    fn spool(&mut self) {}
    /// This lane's work, under the lane's permit.
    fn run(self, lane: Lane) -> Step<Self, Self::Done>;
    /// The answer for a job that no thread can take.
    fn fail(self, why: String) -> Self::Done;
    /// The owner left: what `run` made is nobody's.
    fn discard(step: Step<Self, Self::Done>);
}

/// Jobs and words waiting in every queue (not yet taken by a thread), for the memory line.
static QUEUED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// `(jobs, words)` waiting for a compile thread.
pub(super) fn queued() -> (usize, usize) {
    (
        QUEUED[0].load(Ordering::Relaxed),
        QUEUED[1].load(Ordering::Relaxed),
    )
}

fn count_queued(words: usize) {
    QUEUED[0].fetch_add(1, Ordering::Relaxed);
    QUEUED[1].fetch_add(words, Ordering::Relaxed);
}

fn count_taken(words: usize) {
    QUEUED[0].fetch_sub(1, Ordering::Relaxed);
    QUEUED[1].fetch_sub(words, Ordering::Relaxed);
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The queued job a compile thread takes next, from each one's `(urgent, cost)`: an urgent one
/// first (a dispatch waits for it), the cheapest module among equals.
pub(super) fn next_job(jobs: &[(bool, usize)]) -> Option<usize> {
    (0..jobs.len()).min_by_key(|&i| (!jobs[i].0, jobs[i].1))
}

/// What the job log says of one job.
struct Entry {
    serial: u64,
    kind: &'static str,
    words: usize,
    lane: Lane,
}

impl Entry {
    fn of<J: Job>(job: &J) -> Entry {
        Entry {
            serial: job.serial(),
            kind: job.kind(),
            words: job.words(),
            lane: job.lane(),
        }
    }

    /// One line of the job log: `t` is in milliseconds since its first line.
    fn line(&self, event: &str, t: u128, child_wait: Option<Duration>) -> String {
        let mut line = format!(
            "nativ64-gpu: compile job {event} serial={} kind={} words={} lane={} t={t}",
            self.serial,
            self.kind,
            self.words,
            self.lane.name()
        );
        if let Some(wait) = child_wait {
            line += &format!(" child_wait={}", wait.as_millis());
        }
        line
    }

    /// Prints the line with `NATIV64_COMPILE_LOG` set.
    fn log(&self, event: &str, child_wait: Option<Duration>) {
        static ON: std::sync::OnceLock<Option<Instant>> = std::sync::OnceLock::new();
        let start = ON.get_or_init(|| {
            std::env::var_os("NATIV64_COMPILE_LOG")
                .is_some_and(|v| v != "0")
                .then(Instant::now)
        });
        if let Some(start) = start {
            eprintln!(
                "{}",
                self.line(event, start.elapsed().as_millis(), child_wait)
            );
        }
    }
}

/// How often a thread waiting for a budget looks again: the halt is not signalled to it.
const BUDGET_PERIOD: Duration = Duration::from_millis(100);

/// What the driver's compiler holds in host memory while it compiles a module, per word of
/// SPIR-V, and whatever its size. Measured on title runs with empty caches: the process grew
/// by 150 to 200 MiB for the median graphics pipeline of 465k words and by 700 to 1260 MiB
/// for the worst tenth (up to 2700 bytes a word); helper children peaked at 1400 to 1700
/// bytes a word on modules above 300k words.
const BYTES_PER_WORD: u64 = 2048;
const BYTES_PER_JOB: u64 = 64 << 20;

/// The most the compiles may hold together, however much memory is free: the players' goal is
/// a title that stays under 10 GB, of which this is the compiler's share.
const COMPILE_CEILING: u64 = 4 << 30;

/// What stays free of the machine's available memory, and of the title's own cgroup limit
/// (above the margin under which a helper child is killed, see `compile_helper`).
const HOST_MARGIN: u64 = 2 << 30;
const CGROUP_MARGIN: u64 = 1 << 30;

/// The expected host memory of a compile of `words`.
fn compile_bytes(words: usize) -> u64 {
    (words as u64)
        .saturating_mul(BYTES_PER_WORD)
        .saturating_add(BYTES_PER_JOB)
}

/// What the compiles may still take: the lesser of the machine's `available` memory and the
/// `room` under the title's cgroup limit, each less its margin, then less `reserve`.
fn headroom(available: u64, room: Option<u64>, reserve: u64) -> u64 {
    let machine = available.saturating_sub(HOST_MARGIN);
    let group = room.map_or(u64::MAX, |r| r.saturating_sub(CGROUP_MARGIN));
    machine.min(group).saturating_sub(reserve)
}

/// `MemAvailable` in bytes (0 when unreadable: one compile at a time).
fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            let l = s.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
            l.split_whitespace().next()?.parse::<u64>().ok()
        })
        .map_or(0, |kib| kib << 10)
}

/// The memory the in-process compiles may take now, `reserve` being left for other takers.
pub(super) fn available_to_compiles(reserve: u64) -> u64 {
    headroom(
        mem_available(),
        crate::compile_helper::cgroup_room(),
        reserve,
    )
}

/// How a budget decides that one more compile may start beside those in flight.
pub(super) enum Rule {
    /// Up to this many words of modules in flight.
    Words(usize),
    /// Up to the memory there is: what the probe answers, and at most `COMPILE_CEILING`.
    Memory(Box<dyn Fn() -> u64 + Send + Sync>),
}

/// What may be compiled at the same time. A job always starts when nothing else is in flight,
/// so one that fits no budget runs alone. Permits are granted in arrival order, so a big
/// module waiting for the others to end is not overtaken by a stream of small ones.
pub(super) struct Budget {
    state: Mutex<BudgetState>,
    wake: Condvar,
    rule: Rule,
    /// The most compiles at once, the long ones included: CPU threads are left to the title.
    slots: usize,
}

#[derive(Default)]
struct BudgetState {
    /// Permits, their words and expected bytes in flight.
    jobs: usize,
    words: usize,
    bytes: u64,
    /// Long compiles in flight: they take a thread, and nobody waits for their end.
    long: usize,
    /// Those waiting, in arrival order.
    next: u64,
    waiting: VecDeque<u64>,
}

/// A share of a budget, given back when dropped. `words` is `None` for a long compile.
pub(super) struct Permit {
    budget: Arc<Budget>,
    words: Option<usize>,
}

impl Budget {
    pub(super) fn new(rule: Rule, slots: usize) -> Arc<Budget> {
        Arc::new(Budget {
            state: Mutex::new(BudgetState::default()),
            wake: Condvar::new(),
            rule,
            slots,
        })
    }

    /// Whether `words` more may start now (always when nothing is in flight).
    fn fits(&self, s: &BudgetState, words: usize) -> bool {
        if s.jobs == 0 {
            return true;
        }
        s.jobs + s.long < self.slots
            && match &self.rule {
                Rule::Words(limit) => s.words.saturating_add(words) <= *limit,
                Rule::Memory(available) => {
                    let bytes = s.bytes.saturating_add(compile_bytes(words));
                    bytes <= COMPILE_CEILING && bytes <= available()
                }
            }
    }

    /// Waits for a permit of `words`; `None` once `halt` is set.
    pub(super) fn acquire(self: &Arc<Self>, words: usize, halt: &AtomicBool) -> Option<Permit> {
        let mut g = lock(&self.state);
        let ticket = g.next;
        g.next += 1;
        g.waiting.push_back(ticket);
        loop {
            if halt.load(Ordering::Acquire) {
                g.waiting.retain(|&t| t != ticket);
                self.wake.notify_all();
                return None;
            }
            if g.waiting.front() == Some(&ticket) && self.fits(&g, words) {
                break;
            }
            g = self
                .wake
                .wait_timeout(g, BUDGET_PERIOD)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        g.waiting.pop_front();
        g.jobs += 1;
        g.words = g.words.saturating_add(words);
        g.bytes = g.bytes.saturating_add(compile_bytes(words));
        // the next one may fit too
        self.wake.notify_all();
        Some(Permit {
            budget: self.clone(),
            words: Some(words),
        })
    }

    /// The permit of a long compile, never waited for.
    pub(super) fn long(self: &Arc<Self>) -> Permit {
        lock(&self.state).long += 1;
        Permit {
            budget: self.clone(),
            words: None,
        }
    }

    /// `(permits, words)` in flight.
    #[cfg(test)]
    pub(super) fn inflight(&self) -> (usize, usize) {
        let g = lock(&self.state);
        (g.jobs + g.long, g.words)
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut g = lock(&self.budget.state);
        match self.words {
            Some(words) => {
                g.jobs -= 1;
                // saturated sums of exclusive permits come back to zero when alone
                g.words = if g.jobs == 0 {
                    0
                } else {
                    g.words.saturating_sub(words)
                };
                g.bytes = if g.jobs == 0 {
                    0
                } else {
                    g.bytes.saturating_sub(compile_bytes(words))
                };
            }
            None => g.long -= 1,
        }
        drop(g);
        self.budget.wake.notify_all();
    }
}

struct LaneQueue<J> {
    jobs: Mutex<Vec<J>>,
    wake: Condvar,
    /// One thread of the lane at a time takes a job and waits for its permit: the others hold
    /// no job, so that a job urged meanwhile is still found in the queue.
    turn: Mutex<()>,
}

/// A test-only gate that holds a taken job's compile at its start until released.
#[cfg(test)]
pub(super) type CompileGate = Arc<(Mutex<bool>, Condvar)>;

struct Shared<J: Job> {
    lanes: [LaneQueue<J>; LANES],
    /// The threads and which lanes have theirs.
    threads: Mutex<(Vec<JoinHandle<()>>, [bool; LANES])>,
    counts: [usize; LANES],
    /// The in-process and helper budgets.
    budget: Arc<Budget>,
    helper: Arc<Budget>,
    halt: AtomicBool,
    /// Serials a dispatch waits for: a job handed back to a queue keeps its urgency.
    urged: Mutex<HashSet<u64>>,
    #[cfg(test)]
    gate: Mutex<Option<CompileGate>>,
}

/// The threads that make the pipelines, the cheapest module first in every lane.
pub(super) struct Scheduler<J: Job> {
    shared: Arc<Shared<J>>,
    /// Behind a lock only so that the owner stays shareable.
    done: Mutex<Receiver<J::Done>>,
    sent: Mutex<Sender<J::Done>>,
}

/// The stack of a compile thread: a shader translation recurses over the program.
const STACK: usize = 16 << 20;

impl<J: Job> Scheduler<J> {
    /// `counts` is the threads of each lane (in `Lane` order), started with its first job.
    pub(super) fn new(counts: [usize; LANES], budget: Arc<Budget>, helper: Arc<Budget>) -> Self {
        let (sent, done) = channel();
        let shared = Arc::new(Shared {
            lanes: std::array::from_fn(|_| LaneQueue {
                jobs: Mutex::new(Vec::new()),
                wake: Condvar::new(),
                turn: Mutex::new(()),
            }),
            threads: Mutex::new((Vec::new(), [false; LANES])),
            counts,
            budget,
            helper,
            halt: AtomicBool::new(false),
            urged: Mutex::new(HashSet::default()),
            #[cfg(test)]
            gate: Mutex::new(None),
        });
        Scheduler {
            shared,
            done: Mutex::new(done),
            sent: Mutex::new(sent),
        }
    }

    /// Queues a job; false when no thread is left to take it. Never blocks: a giant module
    /// compiling for ten minutes must not stall the replay thread (the stuck detector would
    /// kill the run); the budgets bound the driver's memory instead.
    pub(super) fn send(&self, job: J) -> bool {
        let sent = lock(&self.sent).clone();
        push(&self.shared, job, &sent).is_ok()
    }

    /// The next finished job, if any.
    pub(super) fn try_done(&self) -> Option<J::Done> {
        lock(&self.done).try_recv().ok()
    }

    /// Marks the queued jobs of `serial` urgent, and those of it queued later; whether one was
    /// found now.
    pub(super) fn urge(&self, serial: u64) -> bool {
        lock(&self.shared.urged).insert(serial);
        let mut found = false;
        for lane in &self.shared.lanes {
            for j in lock(&lane.jobs).iter_mut().filter(|j| j.serial() == serial) {
                j.set_urgent();
                found = true;
            }
        }
        found
    }

    /// Stops the threads: queued jobs are dropped, only those in flight end.
    pub(super) fn halt(&self) {
        self.shared.halt.store(true, Ordering::Release);
        for lane in &self.shared.lanes {
            // under the queue's lock, so that a thread about to wait does not miss it
            let mut jobs = lock(&lane.jobs);
            for job in jobs.drain(..) {
                count_taken(job.words());
            }
            lane.wake.notify_all();
        }
    }

    /// Joins the threads that end within `limit` (after `halt`); false when some still run.
    pub(super) fn join_within(&self, limit: Duration) -> bool {
        let mut threads = std::mem::take(&mut lock(&self.shared.threads).0);
        let all = join_within(&mut threads, limit);
        lock(&self.shared.threads).0.extend(threads);
        all
    }

    #[cfg(test)]
    pub(super) fn set_gate(&self, gate: CompileGate) {
        *lock(&self.shared.gate) = Some(gate);
    }

    /// Jobs still in the queues.
    #[cfg(test)]
    pub(super) fn waiting(&self) -> usize {
        self.shared.lanes.iter().map(|l| lock(&l.jobs).len()).sum()
    }
}

impl<J: Job> Drop for Scheduler<J> {
    fn drop(&mut self) {
        self.halt();
    }
}

/// Joins the threads that end within `limit`; false when some still run (they stay in `threads`).
pub(super) fn join_within(threads: &mut Vec<JoinHandle<()>>, limit: Duration) -> bool {
    let t0 = Instant::now();
    loop {
        let (done, running): (Vec<_>, Vec<_>) = threads.drain(..).partition(|t| t.is_finished());
        *threads = running;
        for t in done {
            let _ = t.join();
        }
        if threads.is_empty() {
            return true;
        }
        if t0.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Queues `job` in its lane, starting the lane's threads with its first; the job comes back when
/// no thread can take it.
fn push<J: Job>(shared: &Arc<Shared<J>>, mut job: J, sent: &Sender<J::Done>) -> Result<(), J> {
    let lane = job.lane();
    let at = lane as usize;
    {
        let mut t = lock(&shared.threads);
        if shared.halt.load(Ordering::Acquire) {
            return Err(job);
        }
        if !t.1[at] {
            for n in 0..shared.counts[at].max(1) {
                let (shared, sent) = (shared.clone(), sent.clone());
                let thread = std::thread::Builder::new()
                    .name(format!("nativ64-compile-{at}.{n}"))
                    .stack_size(STACK)
                    .spawn(move || work(&shared, lane, &sent));
                if let Ok(thread) = thread {
                    t.0.push(thread);
                    t.1[at] = true;
                }
            }
            if !t.1[at] {
                return Err(job);
            }
        }
    }
    job.spool();
    let q = &shared.lanes[at];
    let mut jobs = lock(&q.jobs);
    if shared.halt.load(Ordering::Acquire) {
        return Err(job);
    }
    // read under the queue's lock: `urge` marks the queued ones after it records the serial
    if lock(&shared.urged).contains(&job.serial()) {
        job.set_urgent();
    }
    count_queued(job.words());
    // under the lock, so that no `start` line comes before it
    Entry::of(&job).log("queue", None);
    jobs.push(job);
    q.wake.notify_one();
    Ok(())
}

/// A compile thread of `lane`.
fn work<J: Job>(shared: &Arc<Shared<J>>, lane: Lane, sent: &Sender<J::Done>) {
    nativ64::handles::unpin_current_thread();
    // SAFETY: the calling thread's own priority; a refusal leaves it as it was.
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 19);
    }
    let q = &shared.lanes[lane as usize];
    let halt = &shared.halt;
    loop {
        let (job, permit) = {
            let _turn = lock(&q.turn);
            let job = {
                let mut g = lock(&q.jobs);
                loop {
                    if halt.load(Ordering::Acquire) {
                        return;
                    }
                    let plan: Vec<(bool, usize)> =
                        g.iter().map(|j| (j.urgent(), j.cost())).collect();
                    if let Some(at) = next_job(&plan) {
                        let job = g.swap_remove(at);
                        count_taken(job.words());
                        break job;
                    }
                    g = q.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            };
            // the permit first: a job waiting for it holds no words in memory
            let permit = match lane {
                Lane::Translate => None,
                Lane::Long => Some(shared.budget.long()),
                Lane::Helper => shared.helper.acquire(job.words(), halt),
                Lane::Ordinary | Lane::Giant => shared.budget.acquire(job.words(), halt),
            };
            (job, permit)
        };
        // the owner left while this thread waited for the budget
        if halt.load(Ordering::Acquire) {
            return;
        }
        // test-only: hold the compile until the test releases the gate
        #[cfg(test)]
        {
            let held = lock(&shared.gate).clone();
            if let Some(g) = held {
                let mut released = lock(&g.0);
                while !*released {
                    released = g.1.wait(released).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        let entry = Entry::of(&job);
        entry.log("start", None);
        let step = job.run(lane);
        // the helper lane's time includes the wait for a child slot: said apart
        let child_wait = (lane == Lane::Helper).then(crate::compile_helper::take_child_wait);
        entry.log("end", child_wait);
        // before the job is queued anywhere else: never two budgets at once
        drop(permit);
        if halt.load(Ordering::Acquire) {
            J::discard(step);
            return;
        }
        match step {
            Step::Done(done) => {
                let _ = sent.send(done);
            }
            Step::Again(job) => {
                if let Err(job) = push(shared, job, sent) {
                    if halt.load(Ordering::Acquire) {
                        J::discard(Step::Again(job));
                        return;
                    }
                    let _ = sent.send(job.fail("no compile thread could be started".into()));
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Holds a fake compile until released: a child that is stuck, or a long driver compile.
    #[derive(Clone, Default)]
    struct Gate(Arc<(Mutex<bool>, Condvar)>);

    impl Gate {
        fn open(&self) {
            *lock(&self.0 .0) = true;
            self.0 .1.notify_all();
        }

        fn pass(&self) {
            let mut open = lock(&self.0 .0);
            while !*open {
                open = self.0 .1.wait(open).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    /// What happens to a fake job in one lane.
    struct Stop {
        lane: Lane,
        words: usize,
        gate: Option<Gate>,
    }

    fn at(lane: Lane, words: usize) -> Stop {
        Stop {
            lane,
            words,
            gate: None,
        }
    }

    fn held(lane: Lane, words: usize, gate: &Gate) -> Stop {
        Stop {
            lane,
            words,
            gate: Some(gate.clone()),
        }
    }

    /// The lanes a job passes through; `outcome` is its answer at the last one.
    struct Fake {
        serial: u64,
        urgent: bool,
        stops: VecDeque<Stop>,
        outcome: Result<(), &'static str>,
        /// What the threads saw: `(serial, lane)` in the order the work started.
        seen: Arc<Mutex<Vec<(u64, Lane)>>>,
    }

    type Answer = (u64, Result<(), String>);

    impl Job for Fake {
        type Done = Answer;

        fn serial(&self) -> u64 {
            self.serial
        }

        fn urgent(&self) -> bool {
            self.urgent
        }

        fn set_urgent(&mut self) {
            self.urgent = true;
        }

        fn cost(&self) -> usize {
            self.words()
        }

        fn words(&self) -> usize {
            self.stops[0].words
        }

        fn kind(&self) -> &'static str {
            "fake"
        }

        fn lane(&self) -> Lane {
            self.stops[0].lane
        }

        fn run(mut self, lane: Lane) -> Step<Self, Answer> {
            assert_eq!(lane, self.lane());
            lock(&self.seen).push((self.serial, lane));
            let stop = self.stops.pop_front().expect("a stop");
            if let Some(g) = &stop.gate {
                g.pass();
            }
            if self.stops.is_empty() {
                Step::Done((self.serial, self.outcome.map_err(String::from)))
            } else {
                Step::Again(self)
            }
        }

        fn fail(self, why: String) -> Answer {
            (self.serial, Err(why))
        }

        fn discard(_: Step<Self, Answer>) {}
    }

    struct Bench {
        sched: Scheduler<Fake>,
        budget: Arc<Budget>,
        helper: Arc<Budget>,
        seen: Arc<Mutex<Vec<(u64, Lane)>>>,
        done: Vec<Answer>,
    }

    impl Bench {
        /// The threads of the running title: 2 translators, 4 ordinary, 3 helper.
        fn new(limit: usize) -> Bench {
            Bench::with(Budget::new(Rule::Words(limit), usize::MAX))
        }

        fn with(budget: Arc<Budget>) -> Bench {
            let helper = Budget::new(Rule::Words(6 << 20), usize::MAX);
            Bench {
                sched: Scheduler::new([2, 4, 1, 1, 3], budget.clone(), helper.clone()),
                budget,
                helper,
                seen: Arc::default(),
                done: Vec::new(),
            }
        }

        fn job(&self, serial: u64, stops: Vec<Stop>) -> Fake {
            Fake {
                serial,
                urgent: false,
                stops: stops.into(),
                outcome: Ok(()),
                seen: self.seen.clone(),
            }
        }

        fn send(&self, serial: u64, stops: Vec<Stop>) {
            assert!(self.sched.send(self.job(serial, stops)));
        }

        /// A raw module whose translation goes to the helper child.
        fn raw_for_helper(&self, serial: u64, child: &Gate) {
            self.send(
                serial,
                vec![
                    at(Lane::Translate, 2000),
                    held(Lane::Helper, 250_000, child),
                ],
            );
        }

        /// Waits until `n` jobs answered; the serials answered so far.
        fn answered(&mut self, n: usize) -> Vec<u64> {
            let t0 = Instant::now();
            while self.done.len() < n {
                self.done.extend(self.sched.try_done());
                assert!(
                    t0.elapsed() < Duration::from_secs(20),
                    "only {:?} answered; started {:?}",
                    self.done,
                    lock(&self.seen)
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            let mut serials: Vec<u64> = self.done.iter().map(|d| d.0).collect();
            serials.sort_unstable();
            serials
        }

        fn started(&self, serial: u64, lane: Lane) -> bool {
            lock(&self.seen).contains(&(serial, lane))
        }

        fn until_started(&self, serial: u64, lane: Lane) {
            until(|| self.started(serial, lane));
        }

        fn end(self) {
            self.sched.halt();
            assert!(self.sched.join_within(Duration::from_secs(20)));
            assert_eq!(self.budget.inflight(), (0, 0));
            assert_eq!(self.helper.inflight(), (0, 0));
        }
    }

    fn until(what: impl Fn() -> bool) {
        let t0 = Instant::now();
        while !what() {
            assert!(t0.elapsed() < Duration::from_secs(20), "never happened");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_raw_job_waiting_for_the_helper_does_not_stop_a_graphics_job() {
        let mut b = Bench::new(16 * 1024);
        let child = Gate::default();
        // more than the threads of any lane
        for serial in 0..12 {
            b.raw_for_helper(serial, &child);
        }
        b.until_started(0, Lane::Helper);
        // a graphics pipeline above the whole budget: it needs nothing else in flight
        b.send(100, vec![at(Lane::Ordinary, 200_000)]);
        assert_eq!(b.answered(1), [100]);
        assert_eq!(b.budget.inflight(), (0, 0), "no in-process permit is held");
        assert!(b.helper.inflight().0 >= 1);
        child.open();
        assert_eq!(b.answered(13).len(), 13);
        b.end();
    }

    #[test]
    fn a_stuck_child_with_every_lane_full_stops_no_other_lane() {
        let mut b = Bench::new(16 * 1024);
        let child = Gate::default();
        for serial in 0..20 {
            b.raw_for_helper(serial, &child);
        }
        // raw modules that stay in process, and every other kind
        for serial in 100..120 {
            b.send(
                serial,
                vec![at(Lane::Translate, 100), at(Lane::Ordinary, 9000)],
            );
        }
        for serial in 200..220 {
            b.send(serial, vec![at(Lane::Ordinary, 150_000)]);
        }
        b.send(300, vec![at(Lane::Giant, 2 << 20)]);
        b.send(400, vec![at(Lane::Long, 500_000)]);
        let answered = b.answered(42);
        assert!(answered.iter().all(|&s| s >= 100));
        // and a job sent now still passes
        b.send(999, vec![at(Lane::Ordinary, 1)]);
        b.answered(43);
        // the owner leaves: the threads behind the stuck child cannot be joined, the others are
        b.sched.halt();
        assert!(!b.sched.join_within(Duration::from_millis(300)));
        assert_eq!(b.budget.inflight(), (0, 0));
        // and once the child ends, they all do and nothing is left charged
        child.open();
        b.end();
    }

    #[test]
    fn a_dead_child_sends_its_module_to_the_in_process_lane() {
        let mut b = Bench::new(16 * 1024);
        let driver = Gate::default();
        b.send(1, vec![held(Lane::Ordinary, 100_000, &driver)]);
        b.until_started(1, Lane::Ordinary);
        // the child fails at once; the fallback waits for the in-process budget
        b.send(
            2,
            vec![at(Lane::Helper, 250_000), at(Lane::Ordinary, 250_000)],
        );
        b.until_started(2, Lane::Helper);
        until(|| b.helper.inflight() == (0, 0));
        assert!(!b.started(2, Lane::Ordinary), "it waits for the budget");
        assert_eq!(b.budget.inflight(), (1, 100_000));
        driver.open();
        assert_eq!(b.answered(2), [1, 2]);
        b.end();
    }

    #[test]
    fn the_budget_returns_to_zero_after_an_error_and_a_refusal() {
        let mut b = Bench::new(16 * 1024);
        let mut failed = b.job(1, vec![at(Lane::Ordinary, 5000)]);
        failed.outcome = Err("the driver refused");
        assert!(b.sched.send(failed));
        // refused at translation: no lane with a budget is ever reached
        let mut refused = b.job(2, vec![at(Lane::Translate, 100)]);
        refused.outcome = Err("unsupported");
        assert!(b.sched.send(refused));
        let mut helper = b.job(3, vec![at(Lane::Helper, 200_000)]);
        helper.outcome = Err("helper killed");
        assert!(b.sched.send(helper));
        assert_eq!(b.answered(3), [1, 2, 3]);
        assert!(b.done.iter().all(|d| d.1.is_err()));
        assert!(!b.started(2, Lane::Ordinary));
        assert_eq!(b.budget.inflight(), (0, 0));
        assert_eq!(b.helper.inflight(), (0, 0));
        b.end();
    }

    #[test]
    fn a_halt_gives_back_the_budget_of_those_compiling_and_waiting() {
        let b = Bench::new(16 * 1024);
        let driver = Gate::default();
        b.send(1, vec![held(Lane::Ordinary, 100_000, &driver)]);
        b.until_started(1, Lane::Ordinary);
        // taken, and waiting for the budget when the halt comes
        b.send(2, vec![at(Lane::Ordinary, 100_000)]);
        b.send(3, vec![at(Lane::Giant, 2 << 20)]);
        b.send(4, vec![at(Lane::Ordinary, 100_000)]);
        until(|| lock(&b.budget.state).waiting.len() == 2);
        b.sched.halt();
        until(|| lock(&b.budget.state).waiting.is_empty());
        assert_eq!(b.sched.waiting(), 0, "queued jobs are dropped");
        assert!(!b.sched.send(b.job(5, vec![at(Lane::Ordinary, 1)])));
        driver.open();
        let seen = b.seen.clone();
        b.end();
        assert_eq!(*lock(&seen), [(1, Lane::Ordinary)]);
    }

    #[test]
    fn an_urged_job_stays_urgent_when_it_is_handed_back() {
        let mut b = Bench::new(16 * 1024);
        let driver = Gate::default();
        let translator = Gate::default();
        b.send(1, vec![held(Lane::Ordinary, 100_000, &driver)]);
        b.until_started(1, Lane::Ordinary);
        // the lane's taker holds this one, waiting for the budget
        b.send(2, vec![at(Lane::Ordinary, 100_000)]);
        until(|| lock(&b.budget.state).waiting.len() == 1);
        b.send(
            3,
            vec![
                held(Lane::Translate, 1000, &translator),
                at(Lane::Ordinary, 300_000),
            ],
        );
        b.until_started(3, Lane::Translate);
        b.send(4, vec![at(Lane::Ordinary, 200_000)]);
        // in flight in the translator: in no queue
        assert!(!b.sched.urge(3));
        translator.open();
        until(|| b.sched.waiting() == 2);
        driver.open();
        b.answered(4);
        let order: Vec<u64> = lock(&b.seen)
            .iter()
            .filter(|s| s.1 == Lane::Ordinary)
            .map(|s| s.0)
            .collect();
        assert_eq!(order, [1, 2, 3, 4], "3 passes the cheaper 4");
        b.end();
    }

    #[test]
    fn a_job_log_line_names_the_job_the_lane_and_the_time() {
        let entry = Entry {
            serial: 51086,
            kind: "raw",
            words: 2155,
            lane: Lane::Translate,
        };
        assert_eq!(
            entry.line("queue", 12, None),
            "nativ64-gpu: compile job queue serial=51086 kind=raw words=2155 lane=translate t=12"
        );
        let helper = Entry {
            kind: "compute",
            words: 252_905,
            lane: Lane::Helper,
            ..entry
        };
        assert_eq!(
            helper.line("end", 9000, Some(Duration::from_millis(1500))),
            "nativ64-gpu: compile job end serial=51086 kind=compute words=252905 lane=helper \
             t=9000 child_wait=1500"
        );
    }

    #[test]
    fn next_job_takes_the_urgent_first_then_the_smallest() {
        assert_eq!(next_job(&[]), None);
        assert_eq!(next_job(&[(false, 10), (true, 900)]), Some(1));
        assert_eq!(next_job(&[(false, 10), (true, 900), (true, 500)]), Some(2));
        assert_eq!(next_job(&[(false, 30), (false, 10), (false, 20)]), Some(1));
    }

    #[test]
    fn a_module_over_the_budget_runs_alone_and_the_others_fit() {
        let b = Budget::new(Rule::Words(2000), usize::MAX);
        let state = |jobs, words| BudgetState {
            jobs,
            words,
            ..Default::default()
        };
        assert!(b.fits(&state(0, 0), 4 << 20));
        assert!(b.fits(&state(1, 100), 1000));
        assert!(!b.fits(&state(1, 1500), 1000));
        assert!(!b.fits(&state(1, 1), usize::MAX));
    }

    #[test]
    fn the_memory_there_is_bounds_the_compiles_beside_the_first() {
        let available = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let probe = available.clone();
        let rule = Rule::Memory(Box::new(move || probe.load(Ordering::Acquire)));
        let mut b = Bench::with(Budget::new(rule, 8));
        let driver = Gate::default();
        for serial in 0..6 {
            b.send(serial, vec![held(Lane::Ordinary, 465_000, &driver)]);
        }
        // low memory: one at a time
        until(|| lock(&b.seen).len() == 1 && lock(&b.budget.state).waiting.len() == 1);
        std::thread::sleep(3 * BUDGET_PERIOD);
        assert_eq!(b.budget.inflight(), (1, 465_000));
        // memory freed by others, with no permit given back: one more starts, then no other
        available.store(compile_bytes(465_000) * 2, Ordering::Release);
        until(|| lock(&b.seen).len() == 2);
        std::thread::sleep(3 * BUDGET_PERIOD);
        assert_eq!(b.budget.inflight().0, 2);
        // plenty: the compiler's share is the bound, four of these
        available.store(u64::MAX, Ordering::Release);
        until(|| lock(&b.seen).len() == 4);
        std::thread::sleep(3 * BUDGET_PERIOD);
        assert_eq!(b.budget.inflight().0, 4);
        driver.open();
        b.answered(6);
        b.end();
    }

    #[test]
    fn the_cpu_slots_bound_the_compiles_and_a_long_one_takes_a_slot() {
        let rule = Rule::Memory(Box::new(|| u64::MAX));
        let mut b = Bench::with(Budget::new(rule, 3));
        let driver = Gate::default();
        b.send(100, vec![held(Lane::Long, 500_000, &driver)]);
        b.until_started(100, Lane::Long);
        for serial in 0..6 {
            b.send(serial, vec![held(Lane::Ordinary, 1000, &driver)]);
        }
        until(|| lock(&b.seen).len() == 3 && lock(&b.budget.state).waiting.len() == 1);
        std::thread::sleep(3 * BUDGET_PERIOD);
        assert_eq!(lock(&b.seen).len(), 3);
        driver.open();
        b.answered(7);
        b.end();
    }

    #[test]
    fn a_long_compile_leaves_one_other_start_when_memory_is_short() {
        let mut b = Bench::with(Budget::new(Rule::Memory(Box::new(|| 0)), 1));
        let driver = Gate::default();
        b.send(100, vec![held(Lane::Long, 500_000, &driver)]);
        b.until_started(100, Lane::Long);
        // it may take half an hour: the others do not wait for it
        b.send(1, vec![at(Lane::Ordinary, 1000)]);
        assert_eq!(b.answered(1), [1]);
        driver.open();
        b.answered(2);
        b.end();
    }

    #[test]
    fn an_exclusive_permit_gives_back_all_it_took() {
        let b = Budget::new(Rule::Memory(Box::new(|| u64::MAX)), 8);
        let halt = AtomicBool::new(false);
        let whole = b.acquire(usize::MAX, &halt).unwrap();
        assert!(!b.fits(&lock(&b.state), 1));
        drop(whole);
        let _one = b.acquire(1000, &halt).unwrap();
        assert!(b.fits(&lock(&b.state), 1000));
    }

    #[test]
    fn the_headroom_is_the_least_of_the_machine_and_the_cgroup() {
        let gib = 1u64 << 30;
        assert_eq!(headroom(20 * gib, None, 0), 18 * gib);
        assert_eq!(headroom(20 * gib, Some(5 * gib), 0), 4 * gib);
        assert_eq!(headroom(3 * gib, Some(16 * gib), 0), gib);
        assert_eq!(headroom(20 * gib, Some(5 * gib), gib), 3 * gib);
        assert_eq!(headroom(gib, None, gib), 0);
        assert_eq!(headroom(20 * gib, Some(gib / 2), 0), 0);
    }
}
