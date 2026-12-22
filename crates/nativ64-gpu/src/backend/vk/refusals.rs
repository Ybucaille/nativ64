//! Counts the presents a window refused (no image to draw into, an error) and says what to
//! rebuild when they go on. Pure bookkeeping: the clock is passed in, `swapchain.rs` acts.
//!
//! A compositor keeps the commits of a `wl_surface` in order and may hold the first one back.
//! Every later commit then waits behind it, also those of a new swapchain on that surface, and
//! no image comes back. A new swapchain still hands out its unused images, so an accepted
//! present proves nothing until one more than the swapchain has was accepted.

use std::time::{Duration, Instant};

/// Refused presents in a row before anything is rebuilt.
const LIMIT: u32 = 5;
/// The shortest time between the first refusal and a rebuild, doubled at each further one.
const FIRST_WAIT: Duration = Duration::from_secs(2);
const LONGEST_WAIT: Duration = Duration::from_secs(120);
/// New windows made for one that stays refused; each is visible to the user.
const MAX_SURFACES: u32 = 3;
/// The time between two lines of the log, doubled at each line of the same freeze.
const FIRST_QUIET: Duration = Duration::from_secs(10);
const LONGEST_QUIET: Duration = Duration::from_secs(320);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// `vkAcquireNextImageKHR` gave no image in time: the compositor holds them all.
    NoImage,
    /// The surface has no area.
    NoArea,
    /// The compositor has not configured the window yet.
    NotConfigured,
    /// The surface itself is lost.
    SurfaceLost,
    /// Another Vulkan call failed.
    Failed(&'static str, ash::vk::Result),
    /// A failure outside a Vulkan call (no format, no memory type).
    Other,
}

impl std::fmt::Display for Why {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Why::NoImage => f.write_str("the compositor gives no image back"),
            Why::NoArea => f.write_str("the window has no area"),
            Why::NotConfigured => f.write_str("the window is not configured yet"),
            Why::SurfaceLost => f.write_str("the surface is lost"),
            Why::Failed(call, r) => write!(f, "{call}: {r}"),
            Why::Other => f.write_str("the swapchain cannot be made"),
        }
    }
}

/// What to do before the next present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Nothing,
    /// A new swapchain that does not inherit the old one's images.
    NewSwapchain,
    /// A new host window and surface: nothing queued on the old one holds it back.
    NewSurface,
}

/// The refusals since the window last showed pictures.
struct Freeze {
    since: Instant,
    refused: u64,
    /// Refusals and time since the last rebuild (or the start).
    since_step: u32,
    step_at: Instant,
    /// Rebuilds asked for.
    steps: u32,
    /// Presents accepted since the last refusal or the last new swapchain.
    accepted: usize,
    /// The swapchain is newer than the freeze: its unused images prove nothing.
    new_images: bool,
    next_line: Option<Instant>,
    quiet: Duration,
}

#[derive(Default)]
pub(super) struct Refusals {
    freeze: Option<Freeze>,
    total: u64,
    /// New surfaces asked for, and when the last one was.
    surfaces: u32,
    surface_at: Option<Instant>,
    /// No line for a new freeze before this time (a slow compositor refuses now and then).
    calm_until: Option<Instant>,
}

impl Refusals {
    /// Presents refused in a row, rebuilds included.
    pub fn in_a_row(&self) -> u64 {
        self.freeze.as_ref().map_or(0, |f| f.refused)
    }

    /// A present was refused. `visible`: the window is known to be on a screen, so a refusal is
    /// not just the compositor ignoring a hidden window. Returns the line to log, if any.
    pub fn refused(&mut self, why: Why, now: Instant, visible: bool) -> (Option<String>, Step) {
        self.total += 1;
        let calm = self.calm_until.is_some_and(|t| now < t);
        let f = self.freeze.get_or_insert_with(|| Freeze {
            since: now,
            refused: 0,
            since_step: 0,
            step_at: now,
            steps: 0,
            accepted: 0,
            new_images: false,
            next_line: (!calm).then_some(now),
            quiet: FIRST_QUIET,
        });
        f.refused += 1;
        // A window without area or configure cannot be cured: it does not lead to a rebuild.
        f.since_step += u32::from(!matches!(why, Why::NoArea | Why::NotConfigured));
        f.accepted = 0;
        if f.next_line.is_none() && now - f.since >= FIRST_WAIT {
            f.next_line = Some(now);
        }
        let mut line = None;
        if f.next_line.is_some_and(|t| now >= t) {
            line = Some(format!(
                "present refused: {why} ({} in a row in {:.1} s, {} in the run)",
                f.refused,
                (now - f.since).as_secs_f64(),
                self.total
            ));
            f.next_line = Some(now + f.quiet);
            self.calm_until = Some(now + FIRST_QUIET);
            f.quiet = (f.quiet * 2).min(LONGEST_QUIET);
        }
        let wait = (FIRST_WAIT * (1 << f.steps.saturating_sub(1).min(6))).min(LONGEST_WAIT);
        let lost = why == Why::SurfaceLost;
        let due = match why {
            Why::NoArea | Why::NotConfigured => false,
            // nothing else can work: at once the first time
            Why::SurfaceLost if f.steps == 0 => true,
            _ => f.since_step >= LIMIT && now - f.step_at >= wait,
        };
        if !due {
            return (line, Step::Nothing);
        }
        if self
            .surface_at
            .is_some_and(|t| now - t >= Duration::from_secs(600))
        {
            self.surfaces = 0;
        }
        let step = if lost || (f.steps % 2 == 1 && visible && self.surfaces < MAX_SURFACES) {
            self.surfaces += 1;
            self.surface_at = Some(now);
            Step::NewSurface
        } else {
            Step::NewSwapchain
        };
        f.steps += 1;
        f.since_step = 0;
        f.step_at = now;
        let what = match step {
            Step::NewSurface => "a new window and surface",
            _ => "a new swapchain",
        };
        let line = format!(
            "present refused: {why} ({} in a row in {:.1} s): making {what}",
            f.refused,
            (now - f.since).as_secs_f64()
        );
        (Some(line), step)
    }

    /// A new swapchain was made, for whatever reason (a resize too).
    pub fn rebuilt(&mut self) {
        if let Some(f) = self.freeze.as_mut() {
            f.new_images = true;
            f.accepted = 0;
        }
    }

    /// A present was accepted by a swapchain of `images` images. Returns the line to log when
    /// that ends a freeze which had one.
    pub fn accepted(&mut self, images: usize, now: Instant) -> Option<String> {
        let f = self.freeze.as_mut()?;
        f.accepted += 1;
        if f.accepted <= if f.new_images { images } else { 0 } {
            return None;
        }
        let f = self.freeze.take()?;
        f.next_line?;
        Some(format!(
            "the window takes pictures again after {} refused presents in {:.1} s, {} rebuilds",
            f.refused,
            (now - f.since).as_secs_f64(),
            f.steps
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGES: usize = 4;

    /// One present each `ms`: refused until a step comes. Returns it and the presents it took.
    fn until_step(r: &mut Refusals, now: &mut Instant, ms: u64, visible: bool) -> (Step, u32) {
        for n in 1..10_000 {
            *now += Duration::from_millis(ms);
            let (_, step) = r.refused(Why::NoImage, *now, visible);
            if step != Step::Nothing {
                return (step, n);
            }
        }
        panic!("never rebuilt");
    }

    #[test]
    fn refusals_in_a_row_lead_to_a_new_swapchain_then_a_new_surface() {
        let (mut r, mut now) = (Refusals::default(), Instant::now());
        assert_eq!(
            until_step(&mut r, &mut now, 1000, true),
            (Step::NewSwapchain, LIMIT)
        );
        // the new swapchain's own images are accepted though the surface is still stuck
        r.rebuilt();
        for _ in 0..IMAGES {
            assert_eq!(r.accepted(IMAGES, now), None, "no proof of a cure");
        }
        assert_eq!(
            until_step(&mut r, &mut now, 1000, true),
            (Step::NewSurface, LIMIT)
        );
        r.rebuilt();
        for _ in 0..IMAGES {
            assert_eq!(r.accepted(IMAGES, now), None);
        }
        let line = r.accepted(IMAGES, now).expect("an image came back");
        assert!(line.contains("after 10 refused presents"), "{line}");
        assert_eq!(r.in_a_row(), 0);
    }

    #[test]
    fn a_resize_does_not_pass_for_a_cure() {
        let (mut r, now) = (Refusals::default(), Instant::now());
        r.refused(Why::NoImage, now, true);
        r.rebuilt();
        for _ in 0..IMAGES {
            assert_eq!(r.accepted(IMAGES, now), None);
        }
        r.refused(Why::NoImage, now, true);
        assert_eq!(r.in_a_row(), 2, "the same freeze goes on");
    }

    #[test]
    fn a_window_not_known_to_be_visible_is_never_replaced() {
        let (mut r, mut now) = (Refusals::default(), Instant::now());
        for _ in 0..6 {
            assert_eq!(
                until_step(&mut r, &mut now, 100, false).0,
                Step::NewSwapchain
            );
        }
    }

    #[test]
    fn rebuilds_grow_rare_and_new_windows_are_few() {
        let (mut r, mut now) = (Refusals::default(), Instant::now());
        let t0 = now;
        let mut surfaces = 0;
        let mut steps = 0;
        while now - t0 < Duration::from_secs(500) {
            surfaces += u32::from(until_step(&mut r, &mut now, 16, true).0 == Step::NewSurface);
            steps += 1;
        }
        assert_eq!(surfaces, MAX_SURFACES);
        // after 2, 2, 4, 8, 16, 32, 64 s, then every 120 s
        assert_eq!(steps, 11, "rebuilds until the first one past 500 s");
    }

    #[test]
    fn a_slow_compositor_rebuilds_nothing() {
        let (mut r, mut now) = (Refusals::default(), Instant::now());
        let mut lines = 0;
        for _ in 0..500 {
            now += Duration::from_millis(100);
            let (line, step) = r.refused(Why::NoImage, now, true);
            assert_eq!(step, Step::Nothing);
            lines += usize::from(line.is_some());
            r.accepted(IMAGES, now);
        }
        assert!(lines <= 6, "{lines} lines in 50 s");
    }

    #[test]
    fn a_window_without_area_waits_and_a_lost_surface_does_not() {
        let (mut r, mut now) = (Refusals::default(), Instant::now());
        for _ in 0..100 {
            now += Duration::from_secs(1);
            assert_eq!(r.refused(Why::NoArea, now, true).1, Step::Nothing);
        }
        let mut r = Refusals::default();
        assert_eq!(r.refused(Why::SurfaceLost, now, false).1, Step::NewSurface);
        assert_eq!(r.refused(Why::SurfaceLost, now, false).1, Step::Nothing);
    }

    #[test]
    fn waiting_for_a_configure_does_not_count_towards_a_rebuild() {
        let (mut r, mut now) = (Refusals::default(), Instant::now());
        for _ in 0..100 {
            now += Duration::from_millis(100);
            r.refused(Why::NotConfigured, now, true);
        }
        assert_eq!(r.refused(Why::NoImage, now, true).1, Step::Nothing);
    }

    #[test]
    fn the_log_has_the_first_refusal_then_few_lines() {
        let (mut r, mut now) = (Refusals::default(), Instant::now());
        let (line, _) = r.refused(Why::NoImage, now, false);
        assert!(line.unwrap().contains("gives no image back"));
        let mut lines = 0;
        for _ in 0..6000 {
            now += Duration::from_millis(100);
            lines += usize::from(r.refused(Why::NoImage, now, false).0.is_some());
        }
        assert!((3..20).contains(&lines), "{lines} lines in 10 min");
    }
}
