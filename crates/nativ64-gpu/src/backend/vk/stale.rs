//! The chain of skipped compute programs ("the chain is skipped together").
//!
//! A compute dispatch whose pipeline is still compiling is skipped. When that program is the
//! one that resets a GPU counter, the programs that only add to the counter keep running: the
//! counter is never reset, and the indirect dispatch fed by it grows every frame. So the small
//! buffers a skipped program would have written (counters, argument records, at most
//! [`MAX_STATE`] bytes each) are remembered, with the pipeline that started the chain (its
//! root); a dispatch that would write such memory is skipped too (it would build on state its
//! root did not prepare), and what it would have written joins the chain. Readers still run:
//! the state they see is stale but frozen, so nothing grows, while skipping them blanked whole
//! effects (a title run lost its tone mapping, ~850 dispatches a frame). The chain is
//! released when the root runs for real, or when it is no longer pending (built but never
//! dispatched again, or failed). A root that stays pending but has had no dispatch for
//! [`IDLE_FRAMES`] frames is abandoned (its scene is gone): its chain expires.
//!
//! The memory of a dispatch comes from its blob's own layout metadata (the used-resource
//! table and the descriptors the list bound): nothing here names a program.
//! `NATIV64_STALE_CHAIN=0` turns the rule off.

use super::gpumem::GpuMemory;
use super::rootblock::RootArgs;
use crate::d3d12::descriptor::{self, View};
use crate::fx::HashMap;
use crate::shader::native::UsedResource;
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::OnceLock;

/// The largest buffer the chain tracks: counters and indirect argument records are small;
/// large buffers (lists, images as buffers) are written in parts by many programs, and
/// tracking them would skip every one of them.
pub(super) const MAX_STATE: u64 = 64 << 10;

/// The presents without a skipped dispatch of its root after which a chain expires.
///
/// A root that is still dispatched must never expire: its writers would run again while its
/// reset does not, and the counter would grow. So this is far above the period of a program
/// that the title dispatches only every few frames (amortised updates: a handful to a few
/// tens of frames); a root dispatched every frame refreshes its chain each time. The price
/// of a high value is only how long the writers of the next scene wait: 2 s at 60 fps,
/// 12 s at 10 fps.
pub(super) const IDLE_FRAMES: u64 = 120;

/// A half-open range of title addresses.
pub(super) type Range = (u64, u64);

/// `NATIV64_STALE_CHAIN=0` turns the rule off (on by default).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATIV64_STALE_CHAIN").as_deref() != Ok("0"))
}

/// Whether one of `writes` is a small buffer, the persistent state worth waiting for.
pub(super) fn writes_state(writes: &[Range]) -> bool {
    writes
        .iter()
        .any(|&(s, e)| e.saturating_sub(s) <= MAX_STATE)
}

/// Whether two half-open ranges share an address (adjacent ranges do not).
pub(super) fn overlaps(a: Range, b: Range) -> bool {
    a.0 < a.1 && b.0 < b.1 && a.0 < b.1 && b.0 < a.1
}

/// The memory a skipped program would have written, and who started the chain.
#[derive(Default)]
pub(super) struct StaleChain {
    /// `(start, end, root)`: the root is the serial of the compiling pipeline.
    entries: Vec<(u64, u64, u64)>,
    /// The frame of the last skipped dispatch of each root.
    seen: HashMap<u64, u64>,
    /// Entries expired so far in this run.
    expired: u64,
    /// The used-resource table of each compute blob, parsed once per pipeline serial.
    used: HashMap<u64, Rc<Vec<UsedResource>>>,
}

impl StaleChain {
    /// Nothing is stale: the common case, which costs nothing.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn add(&mut self, start: u64, end: u64, root: u64) {
        if start < end && end - start <= MAX_STATE && !self.entries.contains(&(start, end, root)) {
            self.entries.push((start, end, root));
        }
    }

    /// The pipeline `root` is compiling and its dispatch is skipped at `frame`: `writes`
    /// are stale. A dispatch with no tracked write still keeps the root's chain alive.
    pub fn on_compiling(&mut self, root: u64, writes: &[Range], frame: u64) {
        self.seen.insert(root, frame);
        for &(s, e) in writes {
            self.add(s, e, root);
        }
    }

    /// Whether a built pipeline's dispatch must be skipped: one of its `writes` overlaps the
    /// chain. Gives the roots it overlaps, and adds its `writes` under them.
    /// A root is never skipped for its own chain (it runs and releases it, `ran`), only for
    /// another root's.
    pub fn check(&mut self, serial: u64, writes: &[Range]) -> Option<Vec<u64>> {
        let mut roots: Vec<u64> = self
            .entries
            .iter()
            .filter(|&&(s, e, root)| root != serial && writes.iter().any(|&r| overlaps((s, e), r)))
            .map(|e| e.2)
            .collect();
        roots.sort_unstable();
        roots.dedup();
        if roots.is_empty() {
            return None;
        }
        for &root in &roots {
            for &(s, e) in writes {
                self.add(s, e, root);
            }
        }
        Some(roots)
    }

    /// The pipeline `serial` was dispatched for real: its chain is released.
    pub fn ran(&mut self, serial: u64) {
        self.entries.retain(|e| e.2 != serial);
    }

    /// Drops the chains whose root had no skipped dispatch for more than [`IDLE_FRAMES`]
    /// frames before `frame`; gives the number of entries dropped.
    pub fn expire(&mut self, frame: u64) -> u64 {
        self.seen
            .retain(|_, last| frame.saturating_sub(*last) <= IDLE_FRAMES);
        let before = self.entries.len();
        self.entries.retain(|e| self.seen.contains_key(&e.2));
        let gone = (before - self.entries.len()) as u64;
        self.expired += gone;
        gone
    }

    /// Entries expired so far in this run.
    pub fn expired(&self) -> u64 {
        self.expired
    }

    /// Drops the entries whose root is no longer pending.
    pub fn prune(&mut self, pending: impl Fn(u64) -> bool) {
        self.entries.retain(|e| pending(e.2));
    }

    /// A test's table for `serial`, whose blob is not a real one.
    #[cfg(test)]
    pub fn set_used(&mut self, serial: u64, used: Vec<UsedResource>) {
        self.used.insert(serial, Rc::new(used));
    }

    /// The used-resource table of the compute blob of pipeline `serial`.
    pub fn used_of(&mut self, serial: u64, blob: &[u8]) -> Rc<Vec<UsedResource>> {
        self.used
            .entry(serial)
            .or_insert_with(|| {
                let used = crate::shader::parse(blob)
                    .ok()
                    .and_then(|p| p.record().map(|r| r.used.clone()))
                    .unwrap_or_default();
                Rc::new(used)
            })
            .clone()
    }
}

/// The buffer range a descriptor names, or none (an image, an unknown slot, no GPU memory).
fn buffer_range(view: View) -> Option<Range> {
    let (address, size) = match view {
        View::Shader(res, _) | View::Unordered(res, _, _) => {
            let (rd, address) = crate::d3d12::resource::info_of_checked(res as *mut c_void)?;
            (rd.dimension == 1).then_some((address, rd.width))?
        }
        View::Placed(_, rd, vd) if rd[0] == 1 => (
            u64::from(vd[10]) | u64::from(vd[11]) << 32,
            u64::from(rd[4]) | u64::from(rd[5]) << 32,
        ),
        _ => return None,
    };
    let end = address.checked_add(size)?;
    (address != 0 && size != 0).then_some((address, end))
}

/// The buffers a dispatch may write among those its descriptor tables name (its UAVs).
pub(super) fn dispatch_writes(
    used: &[UsedResource],
    croot: &RootArgs,
    mem: &mut GpuMemory,
) -> Vec<Range> {
    let mut writes = Vec::new();
    for u in used {
        if u.root_type != 3 || u.kind != 3 {
            continue;
        }
        let Some(&table) = croot.tables.get(&u32::from(u.root_slot)) else {
            continue;
        };
        let at = table + 4 * u64::from(u.table_offset);
        if mem.translate(at, 32).is_none() {
            continue;
        }
        if let Some(r) = descriptor::view(at).and_then(buffer_range) {
            writes.push(r);
        }
    }
    writes
}

#[cfg(test)]
mod tests {
    use super::*;

    const C: Range = (0x1000, 0x1100);
    const A: Range = (0x2000, 0x2010);
    const GROUP: u64 = 32768;

    /// The title's pattern: R resets the counter C, P (appender) adds to it, B (argument
    /// builder) copies it into A, D (indirect consumer) reads A. `order` is the frame's order.
    struct Model {
        chain: StaleChain,
        on: bool,
        c: u64,
        a: u64,
        /// The group count each frame's D dispatched.
        groups: Vec<u64>,
        ran: Vec<char>,
        /// Presents so far.
        frame: u64,
    }

    const R: u64 = 1;

    impl Model {
        fn new(on: bool) -> Self {
            Model {
                chain: StaleChain::default(),
                on,
                c: 0,
                a: 0,
                groups: Vec::new(),
                ran: Vec::new(),
                frame: 0,
            }
        }

        /// One program of the frame; `ready` says whether R is compiled.
        fn run(&mut self, p: char, ready: bool) {
            let (serial, writes): (u64, &[Range]) = match p {
                'R' => (R, &[C]),
                'P' => (2, &[C]),
                'B' => (3, &[A]),
                _ => (4, &[]),
            };
            if p == 'R' && !ready {
                if self.on {
                    self.chain.on_compiling(serial, writes, self.frame);
                }
                return;
            }
            if self.on && !self.chain.is_empty() && self.chain.check(serial, writes).is_some() {
                return;
            }
            if self.on {
                self.chain.ran(serial);
            }
            self.ran.push(p);
            match p {
                'R' => self.c = 0,
                'P' => self.c += GROUP,
                'B' => self.a = self.c,
                _ => self.groups.push(self.a),
            }
        }

        fn frames(&mut self, order: &str, n: usize, ready_at: usize) {
            for f in 0..n {
                for p in order.chars() {
                    self.run(p, f >= ready_at);
                }
                self.present();
            }
        }

        fn present(&mut self) {
            self.frame += 1;
            self.chain.expire(self.frame);
        }

        fn most(&self) -> u64 {
            self.groups.iter().copied().max().unwrap_or(0)
        }
    }

    #[test]
    fn a_reset_still_compiling_does_not_let_the_count_grow() {
        let mut m = Model::new(true);
        m.frames("RPBD", 6, 6);
        assert!(m.most() <= GROUP, "{:?}", m.groups);
        // the same model without the rule: P runs every frame, so the count grows
        let mut off = Model::new(false);
        off.frames("RPBD", 6, 6);
        assert_eq!(
            off.groups,
            [GROUP, 2 * GROUP, 3 * GROUP, 4 * GROUP, 5 * GROUP, 6 * GROUP]
        );
    }

    #[test]
    fn the_same_holds_with_the_reset_at_the_end_of_the_frame() {
        let mut m = Model::new(true);
        m.frames("PBDR", 10, 6);
        assert!(m.most() <= GROUP, "{:?}", m.groups);
        let mut off = Model::new(false);
        off.frames("PBDR", 6, 6);
        assert!(off.most() > GROUP);
    }

    #[test]
    fn the_chain_is_released_once_the_reset_runs() {
        let mut m = Model::new(true);
        m.frames("RPBD", 6, 6);
        assert!(!m.chain.is_empty());
        let before = m.ran.len();
        m.frames("RPBD", 2, 0);
        assert!(m.chain.is_empty());
        assert_eq!(m.ran.len() - before, 8, "R, P, B and D all ran again");
        assert_eq!(m.groups.last(), Some(&GROUP));
    }

    #[test]
    fn pruning_a_root_that_is_no_longer_pending_releases_the_chain() {
        let mut m = Model::new(true);
        m.frames("RPBD", 2, 6);
        m.chain.prune(|s| s == R);
        assert!(!m.chain.is_empty());
        m.chain.prune(|_| false);
        assert!(m.chain.is_empty());
        m.run('P', false);
        assert_eq!(m.ran.last(), Some(&'P'));
    }

    #[test]
    fn an_unrelated_program_is_never_skipped() {
        let mut chain = StaleChain::default();
        chain.on_compiling(R, &[C], 0);
        assert_eq!(chain.check(9, &[(0x6000, 0x6100)]), None);
        // a reader of the stale counter runs on frozen state; a writer of it is skipped
        assert_eq!(chain.check(3, &[A]), None);
        assert_eq!(chain.check(2, &[C]), Some(vec![R]));
        // a large buffer is never tracked
        chain.on_compiling(R, &[(0x10_0000, 0x10_0000 + 2 * MAX_STATE)], 0);
        assert_eq!(chain.check(5, &[(0x10_0000, 0x10_0010)]), None);
    }

    #[test]
    fn a_root_runs_for_its_own_chain_but_not_against_another_root() {
        let mut c = StaleChain::default();
        c.on_compiling(1, &[(0, 16)], 0);
        c.on_compiling(2, &[(100, 116)], 0);
        // root 2, now built, writes what root 1 left stale: skipped
        assert_eq!(c.check(2, &[(8, 12)]), Some(vec![1]));
        // root 1 itself is never skipped for its own chain
        assert_eq!(c.check(1, &[(0, 16)]), None);
        c.ran(1);
        assert_eq!(c.check(2, &[(8, 12)]), None);
    }

    /// The scene that dispatched R is left while R still compiles: the next scene's writer
    /// of the same counter waits `IDLE_FRAMES` frames, no longer.
    #[test]
    fn a_scene_change_releases_the_chain_of_a_root_still_pending() {
        let n = IDLE_FRAMES as usize;
        let mut m = Model::new(true);
        m.frames("RPBD", 6, usize::MAX);
        let held = m.chain.entries.len() as u64;
        // the last dispatch of R was in frame 5; the next scene has no R
        m.frames("P", n - 1, usize::MAX);
        assert_eq!(m.c, 0, "held while R may still come back");
        assert!(!m.chain.is_empty());
        m.frames("P", 1, usize::MAX);
        assert!(m.chain.is_empty());
        assert_eq!(m.chain.expired(), held);
        assert_eq!(m.c, 0, "the chain expires at the present, after P");
        m.frames("P", 1, usize::MAX);
        assert_eq!(m.c, GROUP);
    }

    #[test]
    fn a_root_still_dispatched_never_expires() {
        let mut m = Model::new(true);
        m.frames("RPBD", 5000, usize::MAX);
        assert!(m.most() <= GROUP);
        assert_eq!(m.c, 0);
        assert_eq!(m.chain.expired(), 0);
        // amortised: dispatched once every IDLE_FRAMES frames, and with no tracked write
        for f in 0..5000 {
            if f % IDLE_FRAMES == 0 {
                m.chain.on_compiling(R, &[], m.frame);
            }
            m.run('P', false);
            m.present();
        }
        assert_eq!(m.c, 0);
        assert_eq!(m.chain.expired(), 0);
    }

    #[test]
    fn a_failed_root_is_released_at_once_and_is_not_counted_as_expired() {
        let mut chain = StaleChain::default();
        chain.on_compiling(R, &[C], 0);
        chain.prune(|_| false);
        assert!(chain.is_empty());
        assert_eq!(chain.expire(10 * IDLE_FRAMES), 0);
        assert_eq!(chain.expired(), 0);
    }

    #[test]
    fn overlap_is_half_open() {
        assert!(overlaps((0, 10), (9, 20)));
        assert!(!overlaps((0, 10), (10, 20)));
        assert!(!overlaps((10, 20), (0, 10)));
        assert!(overlaps((5, 6), (0, 100)));
        assert!(!overlaps((5, 5), (0, 100)));
    }
}
