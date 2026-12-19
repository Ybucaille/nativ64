//! `NATIV64_SPLIT=<from>[:<frames>]`: where the wall time of each presented frame goes, for the
//! frames `from` to `from + frames - 1` (100 by default) and `MARGIN` frames on each side.
//!
//! Each frame logs one `nativ64-split:` line, and after the last frame a table of the mean and
//! median of every column before, in and after the window. The columns add up to `gap`, the
//! time between two presents on the GPU thread:
//!
//! - `begin`, `prep`, `sync_*`: what an execute does before it records its commands (reaping,
//!   the residency scan, the texture sync with its own submission: recording, `vkQueueSubmit`,
//!   fence wait, the rest);
//! - `main_*`: the recording of the lists, the submission, the fence wait for the GPU, and
//!   `post`, what follows the wait (collecting, readbacks, freeing); `main_other` is what the
//!   execute spends outside those (pipeline prefetch, command buffer begin and reset);
//! - `exec_other`: the execute's time that no part above covers;
//! - `present`: the previous present's own time; `idle`: the rest, the GPU thread waiting for
//!   the title or in its own queue code.
//!
//! `chunks`, `ovl_rec` and `late` are the counters of `NATIV64_OVERLAP` (`overlap.rs`): the chunks of
//! the draw command buffer submitted before its last one, the ms of recording done while one was on
//! the GPU, and the CPU accesses to title memory made while one was (must stay 0).
//!
//! `gpu` and `gpu_cmds` are the GPU time of the submissions and of the timed commands
//! (`gputime.rs`, which times only the window frames and reports its twenty costliest programs
//! once, at the window's end). `of_*` columns are included in the ones above them. The timing
//! of the margin frames is the reference for the cost of timing the window's: the difference
//! of `gap` and of `main_wait`.

use std::sync::Mutex;
use std::time::Instant;

/// Frames measured without GPU timestamps on each side of the window.
const MARGIN: u64 = 20;

/// The window: first frame and how many.
pub(super) fn window() -> Option<(u64, u64)> {
    static W: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *W.get_or_init(|| parse(std::env::var("NATIV64_SPLIT").ok().as_deref()))
}

fn parse(v: Option<&str>) -> Option<(u64, u64)> {
    let v = v?.trim();
    let (from, count) = match v.split_once(':') {
        Some((a, b)) => (a, b.parse().ok()?),
        None => (v, 100),
    };
    let from: u64 = from.parse().ok()?;
    (from > 0 && count > 0).then_some((from, count))
}

pub(super) fn enabled() -> bool {
    window().is_some()
}

/// Whether the frame being built is in the window (`building` is the number it will have when
/// presented); true everywhere when no window is set.
pub(super) fn in_window(building: u64) -> bool {
    window().is_none_or(|(from, count)| (from..from + count).contains(&building))
}

/// The columns, in ms per frame.
const NAMES: [&str; 30] = [
    "gap",
    "begin",
    "prep",
    "sync_rec",
    "sync_q",
    "sync_wait",
    "sync_other",
    "main_other",
    "main_rec",
    "main_q",
    "main_wait",
    "post",
    "exec_other",
    "present",
    "idle",
    "gpu",
    "gpu_cmds",
    "execs",
    "draws",
    "of_watch",
    "of_upload",
    "of_pipes",
    "chunks",
    "ovl_rec",
    "late",
    "lost_floor",
    "lost_period",
    "lost_open",
    "lost_batch",
    "lost_end",
];
const GAP: usize = 0;
const BEGIN: usize = 1;
const PREP: usize = 2;
const SYNC_REC: usize = 3;
const SYNC_Q: usize = 4;
const SYNC_WAIT: usize = 5;
const SYNC_OTHER: usize = 6;
const MAIN_OTHER: usize = 7;
const MAIN_REC: usize = 8;
const MAIN_Q: usize = 9;
const MAIN_WAIT: usize = 10;
const POST: usize = 11;
const EXEC_OTHER: usize = 12;
const PRESENT: usize = 13;
const IDLE: usize = 14;
const GPU: usize = 15;
const GPU_CMDS: usize = 16;
const EXECS: usize = 17;
const DRAWS: usize = 18;
const OF_WATCH: usize = 19;
const OF_UPLOAD: usize = 20;
const OF_PIPES: usize = 21;
const CHUNKS: usize = 22;
const OVL_REC: usize = 23;
const LATE: usize = 24;
const LOST: usize = 25;
/// The columns that are counts, not nanoseconds.
const COUNTS: [usize; 4] = [EXECS, DRAWS, CHUNKS, LATE];

type Row = (u64, [f64; NAMES.len()]);

struct State {
    /// The frame being built: nanoseconds (counts for `COUNTS`) per column.
    cur: [u64; NAMES.len()],
    rows: Vec<Row>,
    last_present: Option<Instant>,
    last_present_ns: u64,
    printed: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
    cur: [0; NAMES.len()],
    rows: Vec::new(),
    last_present: None,
    last_present_ns: 0,
    printed: false,
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// One finished execute: the `exec_take` totals, its wall time, its sync half, the thread's
/// submit totals at the start of the sync, at its end and after the main submission (recording,
/// queue submit, fence wait, in ns), the time after the submission, and the draws. `record` is
/// the execute's second half, `post` included.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute(
    took: &[u64; super::profile::EXECS],
    total: std::time::Duration,
    sync: std::time::Duration,
    record: std::time::Duration,
    submits: [(u64, u64, u64); 3],
    post: std::time::Duration,
    draws: usize,
    overlap: super::overlap::Totals,
) {
    if !enabled() {
        return;
    }
    use super::profile::Exec;
    let [s0, s1, s2] = submits;
    let (total, sync, record, post) = (
        total.as_nanos() as u64,
        sync.as_nanos() as u64,
        record.as_nanos() as u64,
        post.as_nanos() as u64,
    );
    let begin =
        took[Exec::ReapNs as usize] + took[Exec::BeginNs as usize] + took[Exec::PlacedNs as usize];
    let prep = took[Exec::PrepNs as usize];
    let (sync_rec, sync_q, sync_wait) = (s1.0 - s0.0, s1.1 - s0.1, s1.2 - s0.2);
    let sync_other = sync.saturating_sub(prep + sync_rec + sync_q + sync_wait);
    let (main_rec, main_q, main_wait) = (s2.0 - s1.0, s2.1 - s1.1, s2.2 - s1.2);
    let main_other = record.saturating_sub(main_rec + main_q + main_wait + post);
    let exec_other = total.saturating_sub(begin + sync + record);
    let mut s = state();
    let c = &mut s.cur;
    c[BEGIN] += begin;
    c[PREP] += prep;
    c[SYNC_REC] += sync_rec;
    c[SYNC_Q] += sync_q;
    c[SYNC_WAIT] += sync_wait;
    c[SYNC_OTHER] += sync_other;
    c[MAIN_OTHER] += main_other;
    c[MAIN_REC] += main_rec;
    c[MAIN_Q] += main_q;
    c[MAIN_WAIT] += main_wait;
    c[POST] += post;
    c[EXEC_OTHER] += exec_other;
    c[EXECS] += 1;
    c[DRAWS] += draws as u64;
    c[OF_WATCH] += took[Exec::WatchNs as usize];
    c[OF_UPLOAD] += took[Exec::UploadNs as usize];
    c[OF_PIPES] += took[Exec::PipelineNs as usize];
    c[CHUNKS] += overlap.chunks;
    c[OVL_REC] += overlap.rec_ns;
    c[LATE] += overlap.late;
    for (k, v) in overlap.lost.iter().enumerate() {
        c[LOST + k] += v;
    }
}

/// The GPU time of one timed submission: its span and the sum of its timed commands, in ns.
pub(super) fn gpu(submission_ns: u64, commands_ns: u64) {
    if enabled() {
        let mut s = state();
        s.cur[GPU] += submission_ns;
        s.cur[GPU_CMDS] += commands_ns;
    }
}

/// The present call: its guard stores its own duration for the next frame's row.
pub(super) struct PresentGuard(Option<Instant>);

impl Drop for PresentGuard {
    fn drop(&mut self) {
        if let Some(t) = self.0 {
            state().last_present_ns = t.elapsed().as_nanos() as u64;
        }
    }
}

/// At a present, `frame` having been counted: closes the row of the frame just built.
pub(super) fn present(frame: u64) -> PresentGuard {
    let Some((from, count)) = window() else {
        return PresentGuard(None);
    };
    let now = Instant::now();
    for l in close(&mut state(), frame, from, count, now) {
        eprintln!("{l}");
    }
    PresentGuard(Some(now))
}

/// The lines a present at `now` prints: the frame's row when it is in the measured range, and the
/// table after the last one.
fn close(s: &mut State, frame: u64, from: u64, count: u64, now: Instant) -> Vec<String> {
    let cur = std::mem::replace(&mut s.cur, [0; NAMES.len()]);
    let prev = s.last_present.replace(now);
    let present_ns = s.last_present_ns;
    let first = from.saturating_sub(MARGIN).max(1);
    let last = from + count + MARGIN - 1;
    let mut out = Vec::new();
    if let Some(prev) = prev.filter(|_| (first..=last).contains(&frame)) {
        let gap = now.duration_since(prev).as_nanos() as u64;
        let exec_total: u64 = [
            BEGIN, PREP, SYNC_REC, SYNC_Q, SYNC_WAIT, SYNC_OTHER, MAIN_OTHER, MAIN_REC, MAIN_Q,
            MAIN_WAIT, POST, EXEC_OTHER,
        ]
        .iter()
        .map(|&i| cur[i])
        .sum();
        let mut row = [0.0; NAMES.len()];
        for (i, v) in cur.iter().enumerate() {
            row[i] = if COUNTS.contains(&i) {
                *v as f64
            } else {
                *v as f64 / 1e6
            };
        }
        row[GAP] = gap as f64 / 1e6;
        row[PRESENT] = present_ns as f64 / 1e6;
        row[IDLE] = gap.saturating_sub(exec_total + present_ns) as f64 / 1e6;
        out.push(line(frame, from, count, &row));
        s.rows.push((frame, row));
    }
    if frame == last && !s.printed {
        s.printed = true;
        out.extend(table(&s.rows, from, count));
    }
    out
}

/// At the end of the run: the table of what was measured, if the window did not end.
pub(super) fn finish() {
    super::overlap::print_why();
    let Some((from, count)) = window() else {
        return;
    };
    let mut s = state();
    if !s.printed && !s.rows.is_empty() {
        s.printed = true;
        for l in table(&s.rows, from, count) {
            eprintln!("{l}");
        }
    }
}

fn part(frame: u64, from: u64, count: u64) -> &'static str {
    if frame < from {
        "before"
    } else if frame < from + count {
        "window"
    } else {
        "after"
    }
}

fn line(frame: u64, from: u64, count: u64, row: &[f64; NAMES.len()]) -> String {
    let mut out = format!("nativ64-split: frame {frame} {}:", part(frame, from, count));
    for (i, (n, v)) in NAMES.iter().zip(row).enumerate() {
        if COUNTS.contains(&i) {
            out += &format!(" {n} {v:.0}");
        } else {
            out += &format!(" {n} {v:.1}");
        }
    }
    out
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() {
        0.0
    } else {
        v[v.len() / 2]
    }
}

/// Mean and median of every column, per group of frames.
fn table(rows: &[Row], from: u64, count: u64) -> Vec<String> {
    let mut out = vec![format!(
        "nativ64-split: table, frames {from} to {} (margin {MARGIN} each side); ms per frame, \
         mean / median",
        from + count - 1
    )];
    for group in ["before", "window", "after"] {
        let sel: Vec<&Row> = rows
            .iter()
            .filter(|r| part(r.0, from, count) == group)
            .collect();
        if sel.is_empty() {
            continue;
        }
        let mut l = format!("nativ64-split: {group} ({} frames):", sel.len());
        for (i, n) in NAMES.iter().enumerate() {
            let mut col: Vec<f64> = sel.iter().map(|r| r.1[i]).collect();
            let mean = col.iter().sum::<f64>() / col.len() as f64;
            let med = median(&mut col);
            l += &format!(" {n} {mean:.1}/{med:.1}");
        }
        out.push(l);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_present_closes_the_row_of_its_frame() {
        let mut s = State {
            cur: [0; NAMES.len()],
            rows: Vec::new(),
            last_present: None,
            last_present_ns: 2_000_000,
            printed: false,
        };
        let t0 = Instant::now();
        // the first present has no start to measure from
        assert!(close(&mut s, 1, 1, 2, t0).is_empty());
        s.cur[BEGIN] = 3_000_000;
        s.cur[EXECS] = 2;
        let l = close(&mut s, 2, 1, 2, t0 + std::time::Duration::from_millis(10));
        assert_eq!(l.len(), 1, "{l:?}");
        assert!(
            l[0].starts_with("nativ64-split: frame 2 window: gap 10.0 begin 3.0"),
            "{}",
            l[0]
        );
        assert!(l[0].contains("present 2.0 idle 5.0"), "{}", l[0]);
        assert!(l[0].contains("execs 2"), "{}", l[0]);
        // the table comes after the last margin frame
        let l = close(&mut s, 22, 1, 2, t0 + std::time::Duration::from_millis(20));
        assert!(l.len() > 1 && l[1].contains("table"), "{l:?}");
        assert!(close(&mut s, 23, 1, 2, t0 + std::time::Duration::from_millis(30)).is_empty());
    }

    #[test]
    fn the_window_is_a_first_frame_and_a_count() {
        assert_eq!(parse(Some("2200:100")), Some((2200, 100)));
        assert_eq!(parse(Some(" 2200 ")), Some((2200, 100)));
        for bad in [
            None,
            Some(""),
            Some("0"),
            Some("a:2"),
            Some("5:0"),
            Some("5:x"),
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_table_groups_the_frames_around_the_window() {
        let mut a = [0.0; NAMES.len()];
        a[GAP] = 10.0;
        let mut b = a;
        b[GAP] = 30.0;
        let rows = vec![(5, a), (10, b), (11, b), (40, a)];
        let t = table(&rows, 10, 2);
        assert_eq!(t.len(), 4, "{t:?}");
        assert!(t[1].starts_with("nativ64-split: before (1 frames):"));
        assert!(
            t[2].contains("window (2 frames): gap 30.0/30.0"),
            "{}",
            t[2]
        );
        assert!(t[3].contains("after (1 frames): gap 10.0/10.0"));
        assert!(line(10, 10, 2, &b).contains("frame 10 window: gap 30.0"));
    }
}
