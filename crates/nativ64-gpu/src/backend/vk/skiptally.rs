//! `NATIV64_SKIP_TALLY=<frames>`: counts the draws, mesh dispatches and dispatches the replay
//! skipped, per (kind, pipeline, reason), and every `<frames>` presented frames prints the
//! biggest first (then starts a new count). Tells which refused pipeline costs a scene most.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// How many lines one report prints.
const TOP: usize = 60;

/// The report period in presented frames; None when the variable is unset, empty or 0.
pub(super) fn period() -> Option<u64> {
    static P: OnceLock<Option<u64>> = OnceLock::new();
    *P.get_or_init(|| period_of(std::env::var("NATIV64_SKIP_TALLY").ok().as_deref()))
}

fn period_of(v: Option<&str>) -> Option<u64> {
    v?.trim().parse().ok().filter(|&n: &u64| n > 0)
}

#[derive(Default)]
struct Tally {
    counts: HashMap<String, u64>,
    frames: u64,
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);

/// Counts one skip of `kind` (draw, mesh, dispatch) by `pipeline` for `why` (its numbers
/// folded, so one reason is one line). `pipeline` is only called when the tally is on.
pub(super) fn note(kind: &str, pipeline: impl FnOnce() -> String, why: &str) {
    if period().is_none() {
        return;
    }
    let key = format!("{kind} {}: {}", pipeline(), super::number_pattern(why));
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    *t.get_or_insert_with(Default::default)
        .counts
        .entry(key)
        .or_default() += 1;
}

/// A frame was presented: prints and clears the tally every `period` frames.
pub(crate) fn present() {
    let Some(p) = period() else { return };
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    let t = t.get_or_insert_with(Default::default);
    t.frames += 1;
    if !t.frames.is_multiple_of(p) {
        return;
    }
    for line in report(&std::mem::take(&mut t.counts), t.frames, p) {
        eprintln!("nativ64-gpu: {line}");
    }
}

/// The report lines: a total, then the `TOP` biggest keys (ties by name).
fn report(counts: &HashMap<String, u64>, frame: u64, period: u64) -> Vec<String> {
    let total: u64 = counts.values().sum();
    let mut v: Vec<(&String, &u64)> = counts.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let mut out = vec![format!(
        "skip tally frame {frame} (last {period}): {total} skipped, {} kinds",
        v.len()
    )];
    out.extend(
        v.iter()
            .take(TOP)
            .map(|(k, n)| format!("skip tally   {n:>7} {k}")),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn period_parses_positive_numbers_only() {
        assert_eq!(period_of(Some("600")), Some(600));
        assert_eq!(period_of(Some(" 60 ")), Some(60));
        assert_eq!(period_of(Some("0")), None);
        assert_eq!(period_of(Some("")), None);
        assert_eq!(period_of(Some("x")), None);
        assert_eq!(period_of(None), None);
    }

    #[test]
    fn report_puts_the_biggest_first() {
        let mut c = HashMap::new();
        c.insert("draw #1: a".to_string(), 3);
        c.insert("dispatch #2: b".to_string(), 10);
        c.insert("mesh #3: c".to_string(), 3);
        let r = report(&c, 600, 300);
        assert_eq!(r[0], "skip tally frame 600 (last 300): 16 skipped, 3 kinds");
        assert!(r[1].ends_with("10 dispatch #2: b"));
        assert!(r[2].ends_with("3 draw #1: a"));
        assert!(r[3].ends_with("3 mesh #3: c"));
    }
}
