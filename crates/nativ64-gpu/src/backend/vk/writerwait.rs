//! Waiting for the compute programs that write persistent state, within a time budget.
//!
//! While shaders compile (cold driver cache), a dispatch whose pipeline is still pending is
//! skipped. For a draw that costs a few frames of a wrong picture. For a program that writes
//! buffers other programs read back or reuse (counters, pools, lists), the skipped writes
//! leave those readers counting or reusing stale data, and the title's pools fill up. So such
//! a program is moved to the front of the compile queue and waited for, instead of skipped;
//! draws and image-only programs are still skipped freely. The wait of a frame is bounded:
//! once its budget is spent the old behaviour (skip, and hold the stale writers) applies.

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

/// What the waits of one frame came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    /// Dispatches that waited.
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

    /// Records a wait of `took`, and whether the program was built in time.
    pub(super) fn charge(&mut self, took: Duration, built: bool) {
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
        b.charge(Duration::from_millis(40), true);
        assert_eq!(b.remaining(), Duration::from_millis(60));
        b.charge(Duration::from_millis(500), false);
        assert_eq!(b.remaining(), Duration::ZERO);
    }

    /// A new frame returns the counts and restores the budget.
    #[test]
    fn a_new_frame_returns_the_stats_and_resets() {
        let mut b = Budget::new(Duration::from_millis(100));
        b.charge(Duration::from_millis(30), true);
        b.charge(Duration::from_millis(70), false);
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

    /// A zero budget is the rule off.
    #[test]
    fn zero_is_off() {
        assert!(!Budget::new(Duration::ZERO).on());
        assert!(Budget::new(Duration::from_millis(1)).on());
    }
}
