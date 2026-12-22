//! Waiting for the pipelines whose skipped work would not be redone, within a time budget.
//!
//! While shaders compile (cold driver cache), a dispatch whose pipeline is still pending is
//! skipped. For a draw that costs a few frames of a wrong picture. For a program that writes
//! buffers other programs read back or reuse (counters, pools, lists), the skipped writes
//! leave those readers counting or reusing stale data, and the title's pools fill up. So such
//! a program is moved to the front of the compile queue and waited for, instead of skipped;
//! image-only programs are still skipped freely, and so are draws, but for the first fill of a
//! render target (`latedraw.rs`), which shares this budget. The wait of a frame is bounded:
//! once its budget is spent the old behaviour (skip, and hold the stale writers) applies.
//!
//! The wait of a program is bounded too: it may wait up to one frame budget in all at full
//! length; if it is still not built, it only gets a short wait ([`SHORT`]) every [`SPACING`]
//! frames, and nothing past [`TOTAL_BUDGETS`] frame budgets. A program that compiles for
//! a minute would otherwise cost a full budget in every one of its frames.

use crate::fx::HashMap;
use std::sync::OnceLock;
use std::time::Duration;

/// `NATIV64_WRITER_WAIT_MS`: the wait budget of one frame in milliseconds (default 1000, 0
/// turns the rule off), read once.
pub(super) fn budget_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("NATIV64_WRITER_WAIT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000)
    })
}

/// The longest later wait of a program that already waited a full budget.
const SHORT: Duration = Duration::from_millis(50);
/// The frames between two short waits of one program.
const SPACING: u64 = 30;
/// The bound of all the waits of one program, in frame budgets.
const TOTAL_BUDGETS: u32 = 2;

/// What one program's waits came to so far.
#[derive(Clone, Copy, Debug, Default)]
struct Waited {
    total: Duration,
    /// The frame of its last wait.
    last: u64,
}

/// What the waits of one frame came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    /// Dispatches and first-fill draws that waited.
    pub waits: u32,
    /// Of those, the ones that ran because their program was built in time.
    pub ran: u32,
    /// Of those, the ones skipped after all (the budget ran out).
    pub gave_up: u32,
    /// Milliseconds spent waiting.
    pub ms: u64,
}

/// The time the waits of the current frame may still take.
#[derive(Debug)]
pub(super) struct Budget {
    /// The budget of a frame (0: the rule is off).
    per_frame: Duration,
    /// Spent so far in this frame.
    spent: Duration,
    /// This frame's counts.
    stats: Stats,
    /// The waits of each program (by pipeline serial) not built yet.
    programs: HashMap<u64, Waited>,
    /// Waited so far in this run.
    total: Duration,
}

impl Default for Budget {
    fn default() -> Self {
        Budget::new(Duration::from_millis(budget_ms()))
    }
}

impl Budget {
    /// A budget of `per_frame` for each frame.
    pub(super) fn new(per_frame: Duration) -> Budget {
        Budget {
            per_frame,
            spent: Duration::ZERO,
            stats: Stats::default(),
            programs: HashMap::default(),
            total: Duration::ZERO,
        }
    }

    /// Whether the rule is on.
    pub(super) fn on(&self) -> bool {
        !self.per_frame.is_zero()
    }

    /// What is left of this frame's budget (never negative).
    pub(super) fn remaining(&self) -> Duration {
        self.per_frame.saturating_sub(self.spent)
    }

    /// How long the program `serial` may be waited for in `frame`: zero means skip it.
    pub(super) fn allow(&self, serial: u64, frame: u64) -> Duration {
        let left = self.remaining();
        let Some(w) = self.programs.get(&serial) else {
            return left;
        };
        if w.total < self.per_frame {
            return left.min(self.per_frame - w.total);
        }
        if frame.saturating_sub(w.last) < SPACING {
            return Duration::ZERO;
        }
        let bound = self.per_frame * TOTAL_BUDGETS;
        left.min(SHORT).min(bound.saturating_sub(w.total))
    }

    /// The program `serial` is built, waited for or not: its waits are forgotten, and a
    /// later rebuild of it (evicted, compiled again) starts afresh.
    pub(super) fn built(&mut self, serial: u64) {
        if !self.programs.is_empty() {
            self.programs.remove(&serial);
        }
    }

    /// The time waited so far in this run.
    pub(super) fn total(&self) -> Duration {
        self.total
    }

    /// Records a wait of `took` for the program `serial` in `frame`, and whether it was
    /// built in time.
    pub(super) fn charge(&mut self, serial: u64, frame: u64, took: Duration, built: bool) {
        if built {
            self.built(serial);
        } else {
            let w = self.programs.entry(serial).or_default();
            w.total += took;
            w.last = frame;
        }
        self.total += took;
        self.spent += took;
        self.stats.waits += 1;
        self.stats.ms += took.as_millis() as u64;
        if built {
            self.stats.ran += 1;
        } else {
            self.stats.gave_up += 1;
        }
    }

    /// Ends the frame: its counts, and a full budget for the next one.
    pub(super) fn new_frame(&mut self) -> Stats {
        self.spent = Duration::ZERO;
        std::mem::take(&mut self.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The remaining time shrinks with each wait and stops at zero.
    #[test]
    fn remaining_shrinks_and_never_goes_negative() {
        let mut b = Budget::new(Duration::from_millis(100));
        assert_eq!(b.remaining(), Duration::from_millis(100));
        b.charge(1, 0, Duration::from_millis(40), true);
        assert_eq!(b.remaining(), Duration::from_millis(60));
        b.charge(2, 0, Duration::from_millis(500), false);
        assert_eq!(b.remaining(), Duration::ZERO);
    }

    /// A new frame returns the counts and restores the budget.
    #[test]
    fn a_new_frame_returns_the_stats_and_resets() {
        let mut b = Budget::new(Duration::from_millis(100));
        b.charge(1, 0, Duration::from_millis(30), true);
        b.charge(2, 0, Duration::from_millis(70), false);
        let s = b.new_frame();
        assert_eq!(
            s,
            Stats {
                waits: 2,
                ran: 1,
                gave_up: 1,
                ms: 100
            }
        );
        assert_eq!(b.remaining(), Duration::from_millis(100));
        assert_eq!(b.new_frame(), Stats::default());
    }

    /// One dispatch of the program `serial` per frame, built `left` of waiting from now
    /// (compile threads are not modelled apart from the waits): the waits of each frame.
    fn run(b: &mut Budget, serial: u64, frames: u64, mut left: Duration) -> Vec<(u64, Duration)> {
        let mut waits = Vec::new();
        for frame in 0..frames {
            let allow = b.allow(serial, frame);
            if !allow.is_zero() {
                let took = allow.min(left);
                let built = took == left;
                left -= took;
                b.charge(serial, frame, took, built);
                waits.push((frame, took));
                if built {
                    break;
                }
            }
            b.new_frame();
        }
        waits
    }

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn a_program_that_takes_77_s_costs_a_bounded_wait() {
        let mut b = Budget::new(1000 * MS);
        let waits = run(&mut b, 1, 10_000, 77_000 * MS);
        assert_eq!(waits[0], (0, 1000 * MS), "one full budget");
        assert!(waits[1..].iter().all(|w| w.1 <= SHORT));
        assert!(waits.windows(2).all(|w| w[1].0 - w[0].0 >= SPACING));
        assert_eq!(b.total(), 1000 * MS * TOTAL_BUDGETS);
        assert_eq!(b.allow(1, 1_000_000), Duration::ZERO);
        // another program still has its own full budget
        b.new_frame();
        assert_eq!(b.allow(2, 10_000), 1000 * MS);
    }

    #[test]
    fn a_program_built_during_its_first_wait_is_not_held() {
        let mut b = Budget::new(1000 * MS);
        assert_eq!(run(&mut b, 1, 10, 300 * MS), [(0, 300 * MS)]);
        assert_eq!(b.total(), 300 * MS);
        // evicted and compiled again: a full budget again
        b.new_frame();
        assert_eq!(b.allow(1, 1), 1000 * MS);
    }

    /// A program that shares its first frame keeps the rest of its full budget.
    #[test]
    fn a_first_wait_cut_by_the_frame_budget_is_completed_later() {
        let mut b = Budget::new(1000 * MS);
        b.charge(1, 0, 900 * MS, false);
        assert_eq!(b.allow(2, 0), 100 * MS);
        b.charge(2, 0, 100 * MS, false);
        assert_eq!(b.allow(2, 0), Duration::ZERO, "the frame's budget is spent");
        b.new_frame();
        assert_eq!(b.allow(2, 1), 900 * MS);
    }

    /// A failed program is not dispatched again (`get` says `Failed` before any wait): its
    /// only cost is the wait it was in.
    #[test]
    fn a_failed_program_costs_only_the_wait_it_failed_in() {
        let mut b = Budget::new(1000 * MS);
        b.charge(1, 0, 200 * MS, false);
        b.new_frame();
        assert_eq!(b.total(), 200 * MS);
        assert_eq!(b.allow(2, 1), 1000 * MS);
    }

    /// A zero budget is the rule off.
    #[test]
    fn zero_is_off() {
        assert!(!Budget::new(Duration::ZERO).on());
        assert!(Budget::new(Duration::from_millis(1)).on());
    }
}
