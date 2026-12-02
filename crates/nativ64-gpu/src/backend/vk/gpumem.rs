//! GPU memory (chunk 10a, `docs/shaders.md`, Chunk 10 design): title addresses are host
//! addresses, so the backend imports the host pages a draw reads and hands the shader (and the
//! vertex and index bindings) device addresses translated **on the CPU**.
//!
//! `GpuMemory` keeps the imports by host range. A miss imports the run of committed pages the
//! memory table reports around the address (`nativ64::api_ms_win_core_memory::committed_run`),
//! or the memory of a descriptor heap that owns its own (`descriptor::heap_ranges`); anything
//! else (an address outside both, a page that is not committed) does not translate, and the
//! caller skips the draw. The ranges the table or a heap records as changed
//! (`take_gpu_changes`) drop the imports overlapping them at the start of each submission:
//! the queue is idle between submissions, so a dropped import is never in use.
//!
//! Imports never overlap: a new range that overlaps imports is imported as their union (see
//! `UNION_CAP`), so that two ranges across a window's end do not evict each other forever.
//! Ranges that only touch stay separate imports. Commits are not recorded as changes: a run that
//! grew after its import (more pages committed next to it) is imported again, bigger, when a
//! translate runs past the old import. A replaced import is kept (`retired`) until the next
//! `sync`, since commands already recorded in the submission in progress name its buffer; that
//! `sync` reports its range as dropped, so the view records pointing into it are written again.
//!
//! shortcuts: a run is imported in windows of `WINDOW` (an access longer than the window gets
//! its own import, so a driver limit on the allocation size surfaces as an import error,
//! logged, and the draw is skipped); the run is shrunk inwards to the import alignment, so a
//! run smaller than it cannot be imported;
//! a pointer stored in memory is not translated (the stage is skipped instead, see
//! `Translated::memory_addresses`).

use super::{log_once, profile, Gpu, HostBuffer};
use ash::vk;
use nativ64::api_ms_win_core_memory as table;
use std::collections::BTreeMap;

/// Whether a device range is addressable by a built V#, which keeps 48 bits of base (the shader
/// sign-extends them): the range lies in one half of the canonical 48-bit space.
fn addressable(address: u64, len: u64) -> bool {
    let canonical = |a: u64| (((a << 16) as i64) >> 16) as u64 == a;
    let last = address.wrapping_add(len.max(1) - 1);
    canonical(address) && canonical(last) && address >> 47 == last >> 47
}

/// The most a miss imports around the address (more when the access itself is longer): the
/// driver pins the host pages of an import, and a title can commit a multi-gigabyte run (2.2 GB
/// in the first title) of which a draw reads a few megabytes.
const WINDOW: usize = 8 << 20;
/// Window over pool-backed (shared) memory: the driver pins, and so populates, all of an import,
/// and the title commits big pools it touches sparsely, so those imports stay small.
const POOL_WINDOW: usize = 256 << 10;

/// Where a title address lives on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapped {
    pub buffer: vk::Buffer,
    /// Offset of the address in `buffer`.
    pub offset: u64,
    /// The device address of the same byte.
    pub address: vk::DeviceAddress,
}

/// The most `prepare` merges into one import: windows that only touch (no overlap) stop
/// merging there. Overlapping windows (an access running past its window) always merge.
const MERGE_CAP: usize = WINDOW;

/// The most the union of a new range with the imports it overlaps may span; past it the new
/// range replaces them alone. Measured on a 900 s run of the first title (unions simulated on
/// its imports, never retiring idle ones, so an upper bound): 681 unions, 678 up to 32 MiB,
/// two up to 64 MiB, the biggest 108 MiB. The cap is above all of them: past it, two ranges
/// would evict each other again.
const UNION_CAP: usize = 128 << 20;

/// What to import for `start..end`, which overlaps the imports `olds`: the union of them all,
/// each old one clipped to `run` (the committed memory around `start` now: an import must only
/// cover mapped memory, and an old one may reach past it until the next `sync` drops it), or
/// `start..end` alone when that spans more than `cap` bytes. Imports are disjoint, so the union
/// overlaps no import beyond `olds`.
fn union(
    (start, end): (usize, usize),
    olds: &[(usize, usize)],
    run: (usize, usize),
    cap: usize,
) -> (usize, usize) {
    let (lo, hi) = olds.iter().fold((start, end), |(lo, hi), &(a, b)| {
        (lo.min(a.max(run.0)), hi.max(b.min(run.1)))
    });
    if hi - lo <= cap {
        (lo, hi)
    } else {
        (start, end)
    }
}

/// A window a miss imports, with the aligned run it lies in (windows of different runs never
/// merge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Need {
    start: usize,
    end: usize,
    run: (usize, usize),
}

/// `va..va+len` (at least 1 byte) as host addresses.
fn bounds(va: u64, len: u64) -> Option<(usize, usize)> {
    let at = usize::try_from(va).ok()?;
    let end = at.checked_add(usize::try_from(len.max(1)).ok()?)?;
    Some((at, end))
}

/// The imports covering `needs`: per run, windows that overlap merge, and windows that touch
/// merge while the result stays within `cap` bytes.
fn coalesce(mut needs: Vec<Need>, cap: usize) -> Vec<(usize, usize)> {
    needs.sort_unstable_by_key(|n| (n.run, n.start, n.end));
    let mut out: Vec<Need> = Vec::new();
    for n in needs {
        if let Some(last) = out.last_mut() {
            let merged_end = last.end.max(n.end);
            if last.run == n.run
                && (n.start < last.end || (n.start == last.end && merged_end - last.start <= cap))
            {
                last.end = merged_end;
                continue;
            }
        }
        out.push(n);
    }
    out.into_iter().map(|n| (n.start, n.end)).collect()
}

/// The part of the window `lo..hi` an import of the access `at..end` pins: the access, grown
/// on each side while the pages are resident (`mincore`), aligned outwards to `align` within
/// the window. Pinning a page the title never touched makes the kernel give it real memory
/// (anonymous memory reads the shared zero page until then), so the pages past the ones the
/// title wrote stay out until an access reaches them. The whole window when the kernel cannot
/// tell.
fn resident_extent(window: (usize, usize), access: (usize, usize), align: usize) -> (usize, usize) {
    const PAGE: usize = 4096;
    let (lo, hi) = window;
    let base = lo & !(PAGE - 1);
    let mut v = vec![0u8; (hi - base).div_ceil(PAGE)];
    // SAFETY: `v` holds one byte per page of the page-aligned range.
    if unsafe { libc::mincore(base as *mut libc::c_void, hi - base, v.as_mut_ptr()) } != 0 {
        return window;
    }
    let resident: Vec<bool> = v.iter().map(|b| b & 1 != 0).collect();
    let (first, last) = grow_resident(
        &resident,
        (access.0 - base) / PAGE,
        (access.1 - 1 - base) / PAGE,
    );
    let start = (base + first * PAGE) / align * align;
    let end = (base + (last + 1) * PAGE).next_multiple_of(align);
    (start.max(lo), end.min(hi))
}

/// `first..=last` (page indices) grown on each side over the pages `resident` says are.
fn grow_resident(resident: &[bool], mut first: usize, mut last: usize) -> (usize, usize) {
    while first > 0 && resident[first - 1] {
        first -= 1;
    }
    while last + 1 < resident.len() && resident[last + 1] {
        last += 1;
    }
    (first, last)
}

/// What an import's device range is: pages of the host the driver pinned, or (with the xmem pool
/// in device memory) a run of consecutive slots of a pool chunk, which costs no driver call and
/// pins nothing.
enum Source<'g> {
    Host(HostBuffer<'g>),
    Pool {
        buffer: vk::Buffer,
        address: vk::DeviceAddress,
    },
}

impl Source<'_> {
    fn handle(&self) -> vk::Buffer {
        match self {
            Source::Host(h) => h.buffer,
            Source::Pool { buffer, .. } => *buffer,
        }
    }

    fn address(&self) -> vk::DeviceAddress {
        match self {
            Source::Host(h) => h.address,
            Source::Pool { address, .. } => *address,
        }
    }

    /// Bytes of host memory the driver pins for it (what the import cap counts).
    fn pinned(&self) -> usize {
        match self {
            Source::Host(h) => h.len,
            Source::Pool { .. } => 0,
        }
    }

    fn is_pool(&self) -> bool {
        matches!(self, Source::Pool { .. })
    }
}

struct Import<'g> {
    end: usize,
    buffer: Source<'g>,
    /// The `epoch` of the last submission that translated an address in it.
    used: u64,
}

/// Imports unused for this many submissions are dropped: the driver pins (and populates) the
/// pages of an import, so an import nobody reads any more only holds host memory.
const IDLE_SUBMISSIONS: u64 = 300;
/// An import used in the submission that just finished or the one before it is never dropped
/// for the cap, and does not count toward it: the next submission translates it again, and
/// dropping it made every frame import (and rewrite the view records of) what the last one
/// had imported. Nor is one used since the previous frame began (`end_frame`): a frame of
/// dozens of submissions has a working set above the cap in heavy scenes, and dropping the
/// part its first submissions used made each frame import thousands of windows again
/// (seconds per frame).
const PROTECTED_SUBMISSIONS: u64 = 1;
/// Most bytes kept imported across submissions beyond the protected imports (see
/// `PROTECTED_SUBMISSIONS`): past it, the least recently used of the others go.
/// An import maps memory the title already has (no copy, no VRAM), but a cap below the working
/// set of the view records made every submission drop dozens of windows and rewrite thousands
/// of view records to import them again (tens of ms per frame). `NATIV64_IMPORT_CAP_MB`
/// overrides it for measurement.
const IMPORT_CAP: usize = 2048 << 20;
/// All imports, protected ones included, stay within this many times the cap: without presents
/// (loading, transitions) the previous frame never ends, and everything imported since would
/// stay protected, so pinned, for good.
const HARD_CAP_FACTOR: usize = 2;

fn import_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NATIV64_IMPORT_CAP_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(IMPORT_CAP, |mb| mb << 20)
    })
}

pub struct GpuMemory<'g> {
    gpu: &'g Gpu,
    imports: BTreeMap<usize, Import<'g>>,
    /// Imports replaced by a bigger one during the submission in progress, by start.
    retired: Vec<(usize, Import<'g>)>,
    /// Submissions that synced.
    epoch: u64,
    /// The ranges the last `sync` saw changed (the placed images over them go too).
    changed: Vec<(usize, usize)>,
    /// The `(start, end)` title ranges of the imports the last `sync` dropped.
    dropped: Vec<(usize, usize)>,
    /// The `epoch` the frame in progress began at (`end_frame`).
    frame_start: u64,
    /// The `epoch` the previous frame began at: imports used since are protected from the cap
    /// (None before two frames ended).
    last_frame_start: Option<u64>,
}

impl<'g> GpuMemory<'g> {
    pub fn new(gpu: &'g Gpu) -> Self {
        table::watch_gpu_changes();
        crate::xmem::return_big_blocks_to_the_host();
        GpuMemory {
            gpu,
            imports: BTreeMap::new(),
            retired: Vec::new(),
            epoch: 0,
            changed: Vec::new(),
            dropped: Vec::new(),
            frame_start: 0,
            last_frame_start: None,
        }
    }

    /// A frame was presented: the imports it and the next one use are kept over the cap.
    pub fn end_frame(&mut self) {
        self.last_frame_start = Some(self.frame_start);
        self.frame_start = self.epoch;
    }

    /// The title ranges `(start, end)` of the imports the last `sync` dropped: what was
    /// translated into them has another device address now.
    pub fn dropped(&self) -> &[(usize, usize)] {
        &self.dropped
    }

    /// The ranges the last `sync` saw changed.
    pub fn changed(&self) -> &[(usize, usize)] {
        &self.changed
    }

    /// Bytes imported.
    pub fn imported_bytes(&self) -> usize {
        self.imports.values().map(|i| i.buffer.pinned()).sum()
    }

    /// Drops the imports not used for `idle` submissions, then the least recently used while
    /// more than `cap` bytes are imported, not counting (and never dropping) the imports used in
    /// the last `PROTECTED_SUBMISSIONS + 1` submissions or since the previous frame began; then
    /// the least recently used of all while more than `HARD_CAP_FACTOR * cap` bytes are imported.
    /// True when any went.
    fn retire(&mut self, idle: u64, cap: usize) -> bool {
        let epoch = self.epoch;
        let before = self.imports.len();
        let dropped = &mut self.dropped;
        self.imports.retain(|&s, i| {
            // pool spans pin nothing and records may point into them: they go only when the
            // memory they cover changes
            let keep = i.buffer.is_pool() || epoch - i.used <= idle;
            if !keep {
                dropped.push((s, i.end));
            }
            keep
        });
        let since = self.last_frame_start.unwrap_or(u64::MAX);
        let protected = |i: &Import<'_>| epoch - i.used <= PROTECTED_SUBMISSIONS || i.used >= since;
        let mut bytes: usize = self
            .imports
            .values()
            .filter(|i| !protected(i))
            .map(|i| i.buffer.pinned())
            .sum();
        if bytes > cap {
            let mut by_age: Vec<(u64, usize)> = self
                .imports
                .iter()
                .filter(|(_, i)| !protected(i) && !i.buffer.is_pool())
                .map(|(&s, i)| (i.used, s))
                .collect();
            by_age.sort_unstable();
            for (_, s) in by_age {
                if bytes <= cap {
                    break;
                }
                if let Some(i) = self.imports.remove(&s) {
                    bytes -= i.buffer.pinned();
                    self.dropped.push((s, i.end));
                }
            }
        }
        let hard = cap.saturating_mul(HARD_CAP_FACTOR);
        let mut all = self.imported_bytes();
        if all > hard {
            let mut by_age: Vec<(u64, usize)> = self
                .imports
                .iter()
                .filter(|(_, i)| !i.buffer.is_pool())
                .map(|(&s, i)| (i.used, s))
                .collect();
            by_age.sort_unstable();
            for (_, s) in by_age {
                if all <= hard {
                    break;
                }
                if let Some(i) = self.imports.remove(&s) {
                    all -= i.buffer.pinned();
                    self.dropped.push((s, i.end));
                }
            }
        }
        self.imports.len() != before
    }

    /// How many ranges are imported.
    pub fn imports(&self) -> usize {
        self.imports.len()
    }

    /// How many replaced imports are waiting for the submission to finish.
    pub fn retired(&self) -> usize {
        self.retired.len()
    }

    /// Drops the imports overlapping a range the memory table or a heap recorded as changed.
    /// Called with the GPU idle. True when anything changed (device addresses may differ now).
    #[cfg(test)]
    pub fn sync(&mut self) -> bool {
        self.sync_keeping(|_| Vec::new())
    }

    /// `sync`, where `held` gets the `(start, end)` ranges of the imports about to go for being
    /// idle (in address order) and answers, one flag each, whether a record still holds an
    /// address in them: those are used (shaders read them through the view table every
    /// submission without a translate), so they stay.
    pub fn sync_keeping(&mut self, held: impl FnOnce(&[(usize, usize)]) -> Vec<bool>) -> bool {
        // a replaced import goes now: what was translated into it (view records) has another
        // device address, like a dropped one's, or it would keep naming freed memory
        self.dropped.clear();
        let replaced = std::mem::take(&mut self.retired);
        self.dropped
            .extend(replaced.iter().map(|(s, i)| (*s, i.end)));
        drop(replaced);
        let replaced = !self.dropped.is_empty();
        self.epoch += 1;
        self.changed = table::take_gpu_changes();
        let changed = !self.changed.is_empty();
        let mut any = changed || replaced;
        if changed {
            let changes = std::mem::take(&mut self.changed);
            self.forget(&changes);
            self.changed = changes;
        }
        self.keep_held(IDLE_SUBMISSIONS, held);
        any |= self.retire(IDLE_SUBMISSIONS, import_cap());
        // the imports over every range changed before this sync are gone: pool slots left
        // with no view since the previous one can give their zero pages back
        crate::xmem::note_gpu_sync();
        crate::xmem::release_unviewed();
        any
    }

    /// Marks used the imports idle for more than `idle` submissions that `held` says a record
    /// still points into.
    fn keep_held(&mut self, idle: u64, held: impl FnOnce(&[(usize, usize)]) -> Vec<bool>) {
        let epoch = self.epoch;
        let idle: Vec<(usize, usize)> = self
            .imports
            .iter()
            .filter(|(_, i)| epoch - i.used > idle && !i.buffer.is_pool())
            .map(|(&s, i)| (s, i.end))
            .collect();
        if idle.is_empty() {
            return;
        }
        for ((s, _), keep) in idle.iter().zip(held(&idle)) {
            if let Some(i) = self.imports.get_mut(s).filter(|_| keep) {
                i.used = epoch;
            }
        }
    }

    pub fn forget(&mut self, changes: &[(usize, usize)]) {
        let dropped = &mut self.dropped;
        self.imports.retain(|&start, i| {
            let hit = changes
                .iter()
                .any(|&(a, n)| a < i.end && start < a.saturating_add(n));
            if hit {
                dropped.push((start, i.end));
            }
            !hit
        });
        // Pool spans are not kept for good (a bigger one replaces them silently), so a record may
        // point into pool memory no span covers now: every change is reported.
        if crate::xmem::chunked() {
            dropped.extend(changes.iter().map(|&(a, n)| (a, a.saturating_add(n))));
        }
    }

    /// The device side of `len` bytes (at least 1) at title address `va`, importing the memory
    /// on first use; None when the address is not memory we can import, or the range runs out
    /// of what is imported.
    pub fn translate(&mut self, va: u64, len: u64) -> Option<Mapped> {
        let (at, end) = bounds(va, len)?;
        if profile::enabled() {
            crate::xmem::note_gpu_access(at, end - at);
        }
        if let Some(m) = self.hit(at, end) {
            return Some(m);
        }
        if crate::xmem::chunked() {
            if let Some(done) = self.import_pool(at, end) {
                done?;
                return self.hit(at, end);
            }
        }
        let need = self.plan(at, end)?;
        self.import(need.start, need.end)?;
        self.hit(at, end)
    }

    /// Makes `at..end` reachable when it lies in pool pages of device memory (the span of
    /// consecutive slots around it replaces the spans it overlaps). None when it does not start
    /// in a pool page; `Some(None)` (logged) when its pages are not consecutive slots.
    fn import_pool(&mut self, at: usize, end: usize) -> Option<Option<()>> {
        match crate::xmem::pool_span(at, end) {
            crate::xmem::PoolSpan::NotPool => None,
            crate::xmem::PoolSpan::Broken => {
                log_once(format!(
                    "GPU memory: {at:#x} (+{:#x}) is in pool pages that are not consecutive \
                     slots of one chunk",
                    end - at
                ));
                Some(None)
            }
            crate::xmem::PoolSpan::Span {
                start,
                end: span_end,
                buffer,
                address,
            } => {
                if !addressable(address, (span_end - start) as u64) {
                    log_once(format!(
                        "GPU memory: the pool address {address:#x} of {start:#x}.. is not a \
                         48-bit address"
                    ));
                    return Some(None);
                }
                for (s, _) in self.overlapping(start, span_end) {
                    if let Some(i) = self.imports.remove(&s) {
                        if !i.buffer.is_pool() {
                            self.retired.push((s, i));
                        }
                    }
                }
                self.imports.insert(
                    start,
                    Import {
                        end: span_end,
                        buffer: Source::Pool { buffer, address },
                        used: self.epoch,
                    },
                );
                profile::count(profile::Count::PoolSpans, 1);
                Some(Some(()))
            }
        }
    }

    /// The bytes imported from title address `va` on, in the import holding it (0 if none):
    /// how far a shader may read from its device address.
    pub fn reach(&self, va: u64) -> u64 {
        let Ok(at) = usize::try_from(va) else {
            return 0;
        };
        match self.imports.range(..=at).next_back() {
            Some((_, i)) if at < i.end => (i.end - at) as u64,
            _ => 0,
        }
    }

    /// Imports, ahead of the `translate` calls that will follow, what the accesses `(va, len)`
    /// not yet imported need, the windows of a run that touch or overlap merged into one
    /// import of at most `MERGE_CAP` bytes: many small accesses over a pool (one
    /// `POOL_WINDOW` window each) then cost one driver call instead of one each, and only the
    /// windows they read are pinned, as before. What fails to import here is tried again, a
    /// window at a time, by `translate`.
    pub fn prepare(&mut self, accesses: &[(u64, u64)]) {
        let needs: Vec<Need> = accesses
            .iter()
            .filter_map(|&(va, len)| {
                let (at, end) = bounds(va, len)?;
                if self.hit_quiet(at, end) {
                    return None;
                }
                // pool pages of device memory need no import
                if crate::xmem::chunked() && crate::xmem::is_pool_backed(at) {
                    return None;
                }
                self.plan(at, end)
            })
            .collect();
        for (start, end) in coalesce(needs, MERGE_CAP) {
            self.import(start, end);
        }
    }

    /// The import holding `at..end`, marked used.
    fn hit(&mut self, at: usize, end: usize) -> Option<Mapped> {
        let (&start, i) = self.imports.range_mut(..=at).next_back()?;
        if at < i.end && end <= i.end {
            i.used = self.epoch;
            return Some(Self::mapped(start, i, at));
        }
        None
    }

    /// Whether an import holds `at..end` (not marked used).
    fn hit_quiet(&self, at: usize, end: usize) -> bool {
        self.imports
            .range(..=at)
            .next_back()
            .is_some_and(|(_, i)| at < i.end && end <= i.end)
    }

    /// The window a miss on `at..end` imports; None (logged) when the access does not fit an
    /// import of its run.
    fn plan(&self, at: usize, end: usize) -> Option<Need> {
        let (start, run_end) = self.run_around(at)?;
        let align = self.gpu.import_alignment().max(1);
        let (start, run_end) = (start.next_multiple_of(align), run_end / align * align);
        if !(start <= at && end <= run_end) {
            log_once(format!(
                "GPU memory: {at:#x} (+{:#x}) does not fit an import of {start:#x}..{run_end:#x} \
                 (alignment {align:#x})",
                end - at
            ));
            return None;
        }
        // Only a window of the run is imported (see `WINDOW`), aligned to the window and
        // extended to the end of the access when that crosses the window's end.
        let window = if crate::xmem::is_pool_backed(at) {
            POOL_WINDOW
        } else {
            WINDOW
        }
        .next_multiple_of(align);
        let run = (start, run_end);
        let lo = start + (at - start) / window * window;
        let hi = run_end.min((lo + window).max(end.next_multiple_of(align)));
        if crate::xmem::is_pool_backed(at) {
            return Some(Need {
                start: lo,
                end: hi,
                run,
            });
        }
        let (start, end) = resident_extent((lo, hi), (at, end), align);
        Some(Need { start, end, run })
    }

    /// The `(start, end)` of the imports overlapping `start..end`, last first.
    fn overlapping(&self, start: usize, end: usize) -> Vec<(usize, usize)> {
        // disjoint: their ends are in the order of their starts
        self.imports
            .range(..end)
            .rev()
            .take_while(|(_, i)| i.end > start)
            .map(|(&s, i)| (s, i.end))
            .collect()
    }

    /// `start..end` grown over the imports it overlaps (see `union`).
    fn widen(&self, start: usize, end: usize) -> (usize, usize) {
        let olds = self.overlapping(start, end);
        if olds.iter().all(|&(a, b)| start <= a && b <= end) {
            return (start, end);
        }
        let Some((a, b)) = self.run_around(start) else {
            return (start, end);
        };
        let align = self.gpu.import_alignment().max(1);
        let run = (a.next_multiple_of(align), b / align * align);
        union((start, end), &olds, run, UNION_CAP)
    }

    /// Imports `start..end`, together with the imports overlapping it (see `union`), which it
    /// replaces.
    fn import(&mut self, start: usize, end: usize) -> Option<()> {
        // a scene's imports add up to a host stall (`nativ64::stall`)
        let _busy = nativ64::stall::busy();
        let (start, end) = self.widen(start, end);
        let old: Vec<usize> = self
            .overlapping(start, end)
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        let ti = profile::start();
        let t0 = std::time::Instant::now();
        let step = profile::step(profile::Step::Import);
        super::replay::ABSENT_IMPORTED.fetch_add(
            super::replay::absent_bytes(start, end - start),
            std::sync::atomic::Ordering::Relaxed,
        );
        let imported = self.gpu.import_host(start as *mut u8, end - start);
        drop(step);
        profile::stop(profile::Phase::Import, ti);
        profile::count(profile::Count::Imports, 1);
        if crate::xmem::is_pool_backed(start) {
            profile::count(profile::Count::ImportsPool, 1);
            profile::count(profile::Count::ImportsPoolBytes, (end - start) as u64);
        } else {
            profile::count(profile::Count::ImportsAnonBytes, (end - start) as u64);
        }
        profile::exec_since(profile::Exec::ImportNs, t0);
        profile::exec_add(profile::Exec::Imports, 1);
        let buffer = match imported {
            Ok(b) => b,
            Err(e) => {
                log_once(format!(
                    "GPU memory: cannot import {start:#x}..{end:#x}: {e}"
                ));
                return None;
            }
        };
        if !addressable(buffer.address, buffer.len as u64) {
            log_once(format!(
                "GPU memory: the device address {:#x} of {start:#x}.. is not a 48-bit address",
                buffer.address
            ));
            return None;
        }
        for s in old {
            if let Some(i) = self.imports.remove(&s) {
                self.retired.push((s, i));
            }
        }
        self.imports.insert(
            start,
            Import {
                end,
                buffer: Source::Host(buffer),
                used: self.epoch,
            },
        );
        Some(())
    }

    /// The host range around `at` an import may cover: the committed run of the memory table,
    /// else the memory of a descriptor heap.
    fn run_around(&self, at: usize) -> Option<(usize, usize)> {
        table::committed_run(at).or_else(|| {
            crate::d3d12::descriptor::heap_ranges()
                .into_iter()
                .find(|&(a, n)| a <= at && at < a + n)
                .map(|(a, n)| (a, a + n))
        })
    }

    fn mapped(start: usize, i: &Import<'_>, at: usize) -> Mapped {
        let offset = (at - start) as u64;
        Mapped {
            buffer: i.buffer.handle(),
            offset,
            address: i.buffer.address() + offset,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;

    const RW: u32 = 0x04;
    const COMMIT: u32 = table::MEM_COMMIT;
    const RESERVE: u32 = table::MEM_RESERVE;

    #[test]
    fn imports_on_demand_reuses_and_forgets_changed_ranges() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 0x40000, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 0x40000);
        let first = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(m.imports(), 1);
        // the same run again, further in: the same buffer
        let second = m.translate(a as u64 + 0x2100, 4).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(first.buffer, second.buffer);
        assert_eq!(second.address - first.address, 0x2000);
        assert_eq!(first.offset, 0x100);
        // a range running past the import does not translate
        assert!(m.translate(a as u64 + 0x3fff0, 0x20).is_none());
        // a decommitted page is recorded as changed: the import is dropped, and the page no
        // longer translates, while its neighbours import again
        table::free(a + 0x1000, 0x1000, table::MEM_DECOMMIT).unwrap();
        m.sync();
        assert_eq!(m.imports(), 0);
        assert!(m.translate(a as u64 + 0x1000, 4).is_none());
        assert!(m.translate(a as u64 + 0x2000, 4).is_some());
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
        assert_eq!(m.imports(), 0);
    }

    #[test]
    fn a_run_that_grew_is_imported_again_and_the_old_import_outlives_the_submission() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 0x100000, RESERVE, RW, None).unwrap();
        table::alloc(a, 0x40000, COMMIT, RW, None).unwrap();
        touch(a, 0x40000);
        let first = m.translate(a as u64 + 0x100, 16).unwrap();
        // not committed yet
        assert!(m.translate(a as u64 + 0x50000, 4).is_none());
        assert_eq!(m.imports(), 1);
        // more pages are committed next to the run (no change is recorded)
        table::alloc(a + 0x40000, 0x40000, COMMIT, RW, None).unwrap();
        touch(a + 0x40000, 0x40000);
        m.sync();
        assert_eq!(m.imports(), 1);
        let grown = m.translate(a as u64 + 0x50000, 4).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.retired(), 1);
        assert_ne!(first.buffer, grown.buffer);
        // the whole run is one buffer now, the earlier addresses included
        let again = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(again.buffer, grown.buffer);
        assert_eq!(grown.address - again.address, 0x50000 - 0x100);
        // the next submission lets the old import go, reported as dropped: a view record
        // translated into it names freed memory until it is written again
        assert!(m.sync(), "a replaced import is a change");
        assert_eq!(m.retired(), 0);
        let old = (a + 0x100, a + 0x110);
        assert!(
            m.dropped().iter().any(|&(s, e)| s <= old.0 && old.1 <= e),
            "{:x?}",
            m.dropped()
        );
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_huge_run_is_imported_in_windows() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let run = 4 * WINDOW;
        let a = table::alloc(0, run, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, run);
        let first = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(m.imports(), 1);
        // an address in another window imports that window only
        let far = m.translate((a + 3 * WINDOW + 8) as u64, 4).unwrap();
        assert_eq!(m.imports(), 2);
        assert_ne!(first.buffer, far.buffer);
        assert_eq!(far.offset, 8);
        // an access across a window's end gets an import covering it
        let across = m.translate((a + WINDOW - 8) as u64, 16).unwrap();
        assert_eq!(across.offset, WINDOW as u64 - 8);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn overlapping_imports_become_their_union() {
        let run = (0, 1000);
        let u = |new, olds: &[(usize, usize)]| union(new, olds, run, 500);
        assert_eq!(u((100, 200), &[]), (100, 200));
        // shifted partial overlap, either side
        assert_eq!(u((150, 250), &[(100, 200)]), (100, 250));
        assert_eq!(u((50, 150), &[(100, 200)]), (50, 200));
        // an old one enclosed by the new range, and one enclosing it
        assert_eq!(u((100, 400), &[(200, 300)]), (100, 400));
        assert_eq!(u((200, 300), &[(100, 400)]), (100, 400));
        // a chain: the new range bridges several imports
        let chain = [(300, 400), (200, 250), (100, 180)];
        assert_eq!(u((150, 350), &chain), (100, 400));
        // up to the cap, then the new range alone
        assert_eq!(u((400, 600), &[(100, 450)]), (100, 600));
        assert_eq!(u((400, 601), &[(100, 450)]), (400, 601));
        // never past the memory still mapped
        assert_eq!(
            union((300, 400), &[(100, 350), (380, 600)], (200, 500), 500),
            (200, 500)
        );
    }

    #[test]
    fn ranges_across_a_window_end_do_not_evict_each_other() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let across = (a + WINDOW - 8) as u64;
        let next = (a + WINDOW + 0x20000) as u64;
        // a window that only touches the first stays its own import
        m.translate(a as u64 + 8, 4).unwrap();
        m.translate(next, 4).unwrap();
        assert_eq!(m.imports(), 2);
        // an access across both windows bridges them: one import of the two
        let first = m.translate(across, 16).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.imported_bytes(), 2 * WINDOW);
        assert_eq!(m.retired(), 2, "kept for the submission in progress");
        for _ in 0..3 {
            assert_eq!(m.translate(next, 4).unwrap().buffer, first.buffer);
            assert_eq!(m.translate(across, 16).unwrap(), first);
        }
        assert_eq!(m.retired(), 2);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_shifted_overlap_is_imported_with_the_old_range() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let across = (a + WINDOW - 8) as u64;
        let next = (a + WINDOW + 0x20000) as u64;
        // the first window grown past its end, then the second one over that tail
        m.translate(across, 16).unwrap();
        let second = m.translate(next, 4).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.imported_bytes(), 2 * WINDOW);
        assert_eq!(m.translate(across, 16).unwrap().buffer, second.buffer);
        assert_eq!(m.retired(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_union_leaves_out_memory_no_longer_committed() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 2 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 2 * WINDOW);
        m.translate((a + WINDOW - 8) as u64, 16).unwrap();
        // decommitted during the submission: the import still covers it until the next sync
        table::free(a, 0x10000, table::MEM_DECOMMIT).unwrap();
        // the run starts further now, and so do its windows: this one overlaps the import
        m.translate((a + WINDOW + 8) as u64, 0x20000 - 8).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(m.imported_bytes(), WINDOW + 0x10000);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn accesses_across_a_window_end_settle_on_one_import() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let run = 2 * WINDOW;
        let a = table::alloc(0, run, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, run);
        // a frame's accesses: across the first window's end, in the second window, in the first
        let frame = |m: &mut GpuMemory| {
            m.translate((a + WINDOW - 8) as u64, 16).unwrap();
            m.translate((a + WINDOW + 0x2000) as u64, 4).unwrap();
            m.translate(a as u64 + 0x100, 16).unwrap();
        };
        frame(&mut m);
        m.sync();
        let imports = m.imports();
        // the next frames translate the same addresses: no import replaces another
        for _ in 0..3 {
            frame(&mut m);
            assert_eq!(m.retired(), 0, "an import was replaced again");
            assert_eq!(m.imports(), imports);
            assert!(!m.sync(), "the imports changed");
        }
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn a_frame_of_many_submissions_keeps_its_imports_over_the_cap() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let at = |w: usize| (a + w * WINDOW + 8) as u64;
        // each frame: four submissions, one window each; a cap of two windows (hard cap: four)
        let frame = |m: &mut GpuMemory| {
            for w in 0..4 {
                m.translate(at(w), 4).unwrap();
                m.sync_keeping(|_| Vec::new());
                m.retire(IDLE_SUBMISSIONS, 2 * WINDOW);
            }
            m.end_frame();
        };
        frame(&mut m);
        frame(&mut m);
        let first: Vec<_> = (0..4).map(|w| m.translate(at(w), 4).unwrap()).collect();
        for _ in 0..3 {
            frame(&mut m);
            assert!(m.dropped().is_empty(), "{:x?}", m.dropped());
            for (w, f) in first.iter().enumerate() {
                assert_eq!(m.translate(at(w), 4).unwrap(), *f);
            }
        }
        // frames that only use the first window: the others go once two frames passed
        for _ in 0..3 {
            m.translate(at(0), 4).unwrap();
            m.sync();
            m.retire(IDLE_SUBMISSIONS, WINDOW / 2);
            m.end_frame();
        }
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn protected_imports_stay_within_the_hard_cap() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let at = |w: usize| (a + w * WINDOW + 8) as u64;
        // two frames ended, then none (a loading screen): every import made since stays
        // protected from the soft cap
        m.end_frame();
        m.end_frame();
        for w in 0..4 {
            m.translate(at(w), 4).unwrap();
            m.sync();
            m.retire(IDLE_SUBMISSIONS, WINDOW);
        }
        assert!(
            m.imported_bytes() <= HARD_CAP_FACTOR * WINDOW,
            "{:#x}",
            m.imported_bytes()
        );
        // the least recently used went: the last window is still imported
        assert!(m.hit_quiet(at(3) as usize, at(3) as usize + 4));
        assert!(!m.hit_quiet(at(0) as usize, at(0) as usize + 4));
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn idle_and_surplus_imports_are_retired() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        for w in 0..4 {
            m.translate((a + w * WINDOW + 8) as u64, 4).unwrap();
        }
        assert_eq!(m.imports(), 4);
        // over the cap: the least recently used (first translated) go first, once they are
        // older than the protected submissions
        m.sync();
        assert!(
            !m.retire(u64::MAX, 2 * WINDOW),
            "used last submission: protected"
        );
        assert_eq!(m.imports(), 4);
        m.sync();
        assert!(m.retire(u64::MAX, 2 * WINDOW));
        assert_eq!(m.imports(), 2);
        assert!(m.imported_bytes() <= 2 * WINDOW);
        assert!(m.translate((a + 3 * WINDOW + 8) as u64, 4).is_some());
        assert_eq!(m.imports(), 2, "the newest import was kept");
        // an import read in every submission outlives the idle one
        let busy = (a + 3 * WINDOW + 8) as u64;
        for _ in 0..=IDLE_SUBMISSIONS {
            m.sync();
            m.translate(busy, 4).unwrap();
        }
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn an_import_used_in_the_frame_survives_the_cap() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 4 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 4 * WINDOW);
        let at = |w: usize| (a + w * WINDOW + 8) as u64;
        let first: Vec<_> = (0..4).map(|w| m.translate(at(w), 4).unwrap()).collect();
        // a cap of two windows, a working set of four: every submission uses all of them
        for _ in 0..5 {
            m.sync();
            assert!(!m.retire(IDLE_SUBMISSIONS, 2 * WINDOW));
            assert!(m.dropped().is_empty(), "{:x?}", m.dropped());
            for (w, f) in first.iter().enumerate() {
                assert_eq!(m.translate(at(w), 4).unwrap(), *f);
            }
            assert_eq!(m.imports(), 4);
        }
        // the working set shrinks to one window: the others go once older than the protection
        for _ in 0..3 {
            m.sync();
            m.retire(IDLE_SUBMISSIONS, 0);
            m.translate(at(0), 4).unwrap();
        }
        assert_eq!(m.imports(), 1);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn an_idle_import_a_record_points_into_stays() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, 2 * WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 2 * WINDOW);
        let held = (a + 8) as u64;
        let first = m.translate(held, 4).unwrap();
        m.translate((a + WINDOW + 8) as u64, 4).unwrap();
        assert_eq!(m.imports(), 2);
        // neither is translated again; a record holds the first one's address
        let mut asked = Vec::new();
        for _ in 0..=IDLE_SUBMISSIONS + 1 {
            m.sync_keeping(|idle| {
                asked.extend_from_slice(idle);
                idle.iter().map(|&(s, e)| s <= a + 8 && a + 8 < e).collect()
            });
        }
        assert_eq!(m.imports(), 1, "the import nobody points into went");
        assert_eq!(asked.len(), 2, "each idle import was asked about once");
        assert_eq!(
            m.translate(held, 4).unwrap(),
            first,
            "the held one was kept"
        );
        table::release(a).unwrap();
        m.sync();
    }

    /// Writes every page of `a..a + len` (committed title memory): the title used it.
    fn touch(a: usize, len: usize) {
        // SAFETY: committed, writable memory of the table.
        unsafe { std::ptr::write_bytes(a as *mut u8, 1, len) };
    }

    #[test]
    fn an_import_leaves_out_the_pages_the_title_never_touched() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let a = table::alloc(0, WINDOW, RESERVE | COMMIT, RW, None).unwrap();
        touch(a, 0x10000);
        m.translate(a as u64 + 0x100, 16).unwrap();
        // (transparent huge pages make the touched part up to 2 MiB: what lies 2 MiB or more
        // away from both ends of the window is never populated by the title)
        let (mid, mid_len) = (a + (2 << 20), 3 << 20);
        let untouched = || super::super::replay::absent_bytes(mid, mid_len);
        assert!(m.imported_bytes() < WINDOW);
        assert_eq!(
            untouched(),
            mid_len as u64,
            "the import populated untouched pages"
        );
        // the title writes further: an access there translates from one import that holds
        // the earlier pages too
        touch(a + 0x10000, 0x10000);
        let further = m.translate(a as u64 + 0x18000, 4).unwrap();
        let again = m.translate(a as u64 + 0x100, 16).unwrap();
        assert_eq!(m.imports(), 1);
        assert_eq!(again.buffer, further.buffer);
        assert_eq!(further.address - again.address, 0x18000 - 0x100);
        // an access to a page never written pins the pages around it only
        m.translate((a + WINDOW - 0x1000) as u64, 4).unwrap();
        assert_eq!(m.imports(), 2);
        assert_eq!(untouched(), mid_len as u64);
        table::release(a).unwrap();
        m.sync();
    }

    #[test]
    fn the_resident_pages_around_an_access_are_its_extent() {
        let r = [false, true, true, false, true, true, true, false];
        assert_eq!(grow_resident(&r, 5, 5), (4, 6));
        assert_eq!(grow_resident(&r, 3, 3), (1, 6));
        assert_eq!(grow_resident(&r, 0, 0), (0, 2));
        assert_eq!(grow_resident(&r, 7, 7), (4, 7));
        assert_eq!(grow_resident(&[false], 0, 0), (0, 0));
    }

    #[test]
    fn touching_windows_merge_up_to_the_cap_and_overlapping_ones_always() {
        let w = POOL_WINDOW;
        let run = (0, 64 * w);
        let other = (64 * w, 128 * w);
        let need = |start, end, run| Need { start, end, run };
        let needs = vec![
            need(2 * w, 3 * w, run),
            need(0, w, run),
            need(w, 2 * w, run),
            // the same window twice
            need(w, 2 * w, run),
            // a gap, then a window and an access running past it into the next
            need(5 * w, 6 * w, run),
            need(6 * w, 7 * w + 8, run),
            need(7 * w, 8 * w, run),
            // touching, but in another run
            need(64 * w, 65 * w, other),
        ];
        assert_eq!(
            coalesce(needs.clone(), 3 * w),
            vec![(0, 3 * w), (5 * w, 8 * w), (64 * w, 65 * w)]
        );
        // a smaller cap stops touching windows, never overlapping ones
        assert_eq!(
            coalesce(needs, 2 * w),
            vec![
                (0, 2 * w),
                (2 * w, 3 * w),
                (5 * w, 6 * w),
                (6 * w, 8 * w),
                (64 * w, 65 * w)
            ]
        );
        assert!(coalesce(Vec::new(), w).is_empty());
    }

    #[test]
    fn prepared_pool_windows_are_one_import() {
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        use crate::xmem::*;
        let Some(g) = gpu_or_skip() else { return };
        if !g.imports_shared_memory() {
            println!("skipped: the driver does not import shared memory (device-memory pool)");
            return;
        }
        let mut m = GpuMemory::new(&g);
        let n = 64; // 4 MiB of pool pages: 16 windows
        let mut count = n;
        let mut pages = vec![0usize; n];
        // SAFETY: the console calls on a fresh reservation and pages of the pool.
        let base = unsafe {
            let base = XMemVirtualAlloc(std::ptr::null_mut(), n << 16, 0x2000, 3, RW);
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
                1
            );
            assert_eq!(XMemMapPhysicalPages(base, n, pages.as_ptr()), base);
            base as usize
        } as u64;
        let w = POOL_WINDOW as u64;
        // windows 0, 1, 2 (touching), then 5: two imports
        let accesses = [
            (base + 8, 16),
            (base + w + 8, 16),
            (base + 2 * w, 4),
            (base + 5 * w, 4),
        ];
        m.prepare(&accesses);
        assert_eq!(m.imports(), 2);
        let first = m.translate(base + 8, 16).unwrap();
        let third = m.translate(base + 2 * w, 4).unwrap();
        assert_eq!(first.buffer, third.buffer);
        assert_eq!(third.address - first.address, 2 * w - 8);
        assert!(m.translate(base + 5 * w, 4).is_some());
        // what is imported already is not imported again
        m.prepare(&accesses);
        assert_eq!(m.imports(), 2);
        assert_eq!(m.retired(), 0);
    }

    #[test]
    fn memory_outside_the_table_does_not_translate() {
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        let v = vec![0u8; 8192];
        assert!(m.translate(v.as_ptr() as u64, 4).is_none());
        assert!(m.translate(0, 4).is_none());
        assert_eq!(m.imports(), 0);
    }

    #[test]
    fn descriptor_heap_memory_translates() {
        use crate::d3d12::descriptor::{create_descriptor_heap, heap_ranges};
        let Some(g) = gpu_or_skip() else { return };
        let mut m = GpuMemory::new(&g);
        // kind 0 (views), 4 descriptors; the zero words after the description are no placement
        let desc = [0u32, 4, 0, 0, 0, 0, 0, 0];
        let mut out = std::ptr::null_mut();
        // SAFETY: a description with room after it, and a valid out pointer.
        let hr = unsafe {
            create_descriptor_heap(
                std::ptr::null_mut(),
                desc.as_ptr().cast(),
                &crate::d3d12::descriptor::DESCRIPTOR_HEAP_IIDS[0],
                &mut out,
            )
        };
        assert_eq!(hr, 0);
        let (a, n) = *heap_ranges().last().unwrap();
        assert!(m.translate(a as u64 + 8, 8).is_some());
        assert!(m.translate((a + n) as u64, 4).is_none());
    }

    fn rss_shmem_kb() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .unwrap()
            .lines()
            .find_map(|l| l.strip_prefix("RssShmem:"))
            .map(|v| v.trim().trim_end_matches("kB").trim().parse().unwrap())
            .unwrap()
    }

    #[test]
    fn importing_pool_memory_does_not_populate_it() {
        // The measure is process-wide: the tests that import memory must not run beside it.
        let _changes = crate::backend::vk::tests::gpu_changes_lock();
        use crate::xmem::*;
        let Some(g) = gpu_or_skip() else { return };
        if !g.imports_shared_memory() {
            println!("skipped: the driver does not import shared memory (device-memory pool)");
            return;
        }
        let mut m = GpuMemory::new(&g);
        let n = 128; // 8 MiB of pool pages
        let mut count = n;
        let mut pages = vec![0usize; n];
        let base = unsafe {
            let base = XMemVirtualAlloc(std::ptr::null_mut(), n << 16, 0x2000, 3, RW);
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
                1
            );
            assert_eq!(XMemMapPhysicalPages(base, n, pages.as_ptr()), base);
            base as usize
        };
        assert!(is_pool_backed(base + 0x1000));
        assert!(!is_pool_backed(base + (n << 16)));
        let before = rss_shmem_kb();
        m.translate(base as u64 + 0x100, 16).unwrap();
        let after = rss_shmem_kb();
        eprintln!("RssShmem import: before {before} kB after {after} kB");
        assert!(
            after - before < 512,
            "import populated {} kB",
            after - before
        );
    }
}
