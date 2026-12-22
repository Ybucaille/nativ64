//! The one-off draws whose pipeline is still being compiled.
//!
//! A title fills some lookup tables once: one rectangle over a small render target. Skipping
//! that draw while its pipeline compiles leaves the table empty for the whole run. So the
//! *first fill* of a target (a direct rectangle into a colour target that never received
//! anything) is waited for within the frame's budget (`writerwait.rs`), and, if the pipeline
//! is still not built, kept and drawn at the start of a later execute. The kept draw is
//! dropped when a target was written meanwhile (a pass of every frame repairs itself), when a
//! target is gone or changed, or when the memory it reads changed. `NATIV64_LATE_DRAW=0`
//! turns both off.

use super::draw::{covers_a_target, pipeline_data, ListState, Skip};
use super::pipeline::{Built, Outcome};
use super::replay::VkBackend;
use crate::d3d12::command::Command;
use crate::d3d12::pipeline::PipelineData;
use crate::d3d12::resource::{info_of_checked, ResourceDesc};
use crate::xobj::XObject;
use ash::{vk, Device};
use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::Instant;

/// The most draws kept.
const CAP: usize = 64;
/// The bytes hashed behind a root view, a vertex buffer or an index buffer.
const VIEW_BYTES: usize = 4096;
/// The bytes hashed from the start of a root table.
const TABLE_BYTES: usize = 256;

fn switch(value: Option<&str>) -> bool {
    value != Some("0")
}

/// `NATIV64_LATE_DRAW=0`, read once.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(std::env::var("NATIV64_LATE_DRAW").ok().as_deref()))
}

/// Whether a draw is a first fill. `written` says, for each bound colour target that is a
/// resource, whether it already received something.
fn is_first_fill(direct: bool, covers: bool, mut written: impl Iterator<Item = bool>) -> bool {
    direct && covers && written.any(|w| !w)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Built,
    Pending,
    Failed,
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Draw,
    Keep,
    Drop(&'static str),
}

/// What becomes of a kept draw. `inputs_changed` is only asked once the pipeline is built.
fn decide(
    state: State,
    gone: bool,
    written: bool,
    inputs_changed: impl FnOnce() -> bool,
) -> Verdict {
    if state == State::Failed {
        Verdict::Drop("its pipeline failed")
    } else if gone {
        Verdict::Drop("a target is gone or changed")
    } else if written {
        Verdict::Drop("a target was written meanwhile")
    } else if state == State::Pending {
        Verdict::Keep
    } else if inputs_changed() {
        Verdict::Drop("its inputs changed")
    } else {
        Verdict::Draw
    }
}

/// A target of a kept draw, as it was then.
struct Target {
    resource: usize,
    desc: ResourceDesc,
    address: u64,
    colour: bool,
    /// It had already received something when the draw was skipped.
    written: bool,
}

/// A reference on a pipeline object, so that the title's `Release` cannot free it.
struct Held(usize);

impl Held {
    /// # Safety
    /// `ptr` is a live pipeline object of ours.
    unsafe fn new(ptr: usize) -> Held {
        XObject::<PipelineData>::add_ref(ptr as *mut c_void);
        Held(ptr)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: the reference `new` took.
        unsafe { XObject::<PipelineData>::release(self.0 as *mut c_void) };
    }
}

struct Kept {
    list: ListState,
    command: Command,
    pipeline: Held,
    targets: Vec<Target>,
    inputs: u64,
    /// The pipeline's description, for the log.
    name: String,
}

impl Kept {
    fn size(&self) -> String {
        let t = self.targets.iter().find(|t| t.colour && !t.written);
        t.map_or_else(String::new, |t| {
            format!("{}x{}", t.desc.width, t.desc.height)
        })
    }

    fn log(&self, what: &str) {
        eprintln!(
            "nativ64-gpu: first fill of a {} target {what}: pipeline {}",
            self.size(),
            self.name
        );
    }
}

/// The draws kept until their pipeline is built.
#[derive(Default)]
pub(super) struct LateDraws {
    kept: Vec<Kept>,
    /// A kept draw is being recorded: it is neither waited for nor kept a second time.
    drawing: bool,
}

impl LateDraws {
    pub(super) fn len(&self) -> usize {
        self.kept.len()
    }
}

/// Appends to `out` the bytes at `address`, `len` at most: committed title memory, or the
/// own memory of a live descriptor heap (not in the title's memory table).
fn read(out: &mut Vec<u8>, address: u64, len: usize) {
    out.extend(address.to_le_bytes());
    let at = address as usize;
    let end = match nativ64::api_ms_win_core_memory::committed_run(at) {
        Some((_, end)) => {
            super::capture::note(address, len.min(end - at) as u64);
            end
        }
        None => match crate::d3d12::descriptor::heap_ranges()
            .into_iter()
            .find(|&(a, n)| a <= at && at < a + n)
        {
            Some((a, n)) => a + n,
            None => return,
        },
    };
    super::overlap::cpu_access();
    // SAFETY: inside one committed run of the title's memory, or one heap's allocation.
    out.extend_from_slice(unsafe {
        std::slice::from_raw_parts(at as *const u8, len.min(end - at))
    });
}

/// A hash of the memory a draw with the state `list` reads through its root views, its root
/// tables and its vertex and index buffers.
fn inputs_hash(list: &ListState) -> u64 {
    let mut b = Vec::new();
    for &a in list.root.views.values() {
        read(&mut b, a, VIEW_BYTES);
    }
    for &a in list.root.tables.values() {
        read(&mut b, a, TABLE_BYTES);
    }
    for v in list.vertex.values() {
        read(&mut b, v.address, (v.size as usize).min(VIEW_BYTES));
    }
    if let Some(i) = list.index {
        read(&mut b, i.address, (i.size as usize).min(VIEW_BYTES));
    }
    crate::shader::fnv1a64(&b)
}

impl VkBackend<'_> {
    fn received_something(&self, res: usize) -> bool {
        matches!(self.images.get(&res), Some(Some(t)) if t.gpu_owned)
    }

    /// Whether the draw `c`, with the state bound, is a first fill.
    fn first_fill(&self, c: &Command) -> bool {
        let written = (self.draw.list.targets().iter().flatten())
            .filter(|t| info_of_checked(t.resource as *mut c_void).is_some())
            .map(|t| self.received_something(t.resource));
        is_first_fill(true, covers_a_target(c), written)
    }

    /// The pipeline of the pending direct draw `c`, waited for when it is a first fill and the
    /// frame's budget allows.
    pub(super) fn await_first_fill(
        &mut self,
        c: &Command,
        pd: &PipelineData,
        rect: bool,
        over: &[u32],
    ) -> Option<Built> {
        if !enabled() || self.late.drawing || !self.writer_wait.on() || !self.first_fill(c) {
            return None;
        }
        let left = self.writer_wait.allow(pd.serial, self.frames);
        if left.is_zero() {
            return None;
        }
        let t0 = Instant::now();
        let ok = self.draw.pipelines.wait_built(pd, rect, over, t0 + left);
        self.writer_wait
            .charge(pd.serial, self.frames, t0.elapsed(), ok);
        if !ok {
            return None;
        }
        let size = (self.draw.list.targets().iter().flatten())
            .filter(|t| !self.received_something(t.resource))
            .find_map(|t| info_of_checked(t.resource as *mut c_void))
            .map_or_else(String::new, |(d, _)| format!("{}x{}", d.width, d.height));
        eprintln!(
            "nativ64-gpu: first fill of a {size} target waited for ({} ms): pipeline {}",
            t0.elapsed().as_millis(),
            self.describe_bound_pipeline()
        );
        let draw = &mut self.draw;
        let bl = draw.bindless.as_mut()?.as_mut()?;
        match draw.pipelines.get(bl, &mut draw.samplers, pd, rect, over) {
            Outcome::Built(b) => Some(b.clone()),
            _ => None,
        }
    }

    /// Keeps the direct draw `c`, just skipped for its pending pipeline, if it is a first fill.
    pub(super) fn keep_late(&mut self, c: &Command) {
        if !enabled() || !self.first_fill(c) {
            return;
        }
        let ptr = self.draw.list.pipeline;
        // SAFETY: the pointer was recorded from a live pipeline object of ours.
        if ptr == 0 || unsafe { pipeline_data(ptr) }.is_none() {
            return;
        }
        let list = &self.draw.list;
        let bound = (list.targets().iter().flatten().map(|t| (t.resource, true)))
            .chain(list.depth().map(|t| (t.resource, false)));
        let targets: Vec<Target> = bound
            .filter_map(|(resource, colour)| {
                let (desc, address) = info_of_checked(resource as *mut c_void)?;
                Some(Target {
                    resource,
                    desc,
                    address,
                    colour,
                    written: self.received_something(resource),
                })
            })
            .collect();
        let kept = Kept {
            inputs: inputs_hash(list),
            list: list.clone(),
            command: c.clone(),
            // SAFETY: `pipeline_data` accepted it just above.
            pipeline: unsafe { Held::new(ptr) },
            targets,
            name: self.describe_bound_pipeline(),
        };
        // one per target, the newest wins
        self.late.kept.retain(|old| {
            !old.targets.iter().any(|o| {
                o.colour
                    && kept
                        .targets
                        .iter()
                        .any(|n| n.colour && n.resource == o.resource)
            })
        });
        if self.late.kept.len() >= CAP {
            self.late.kept.remove(0).log("dropped: too many kept");
        }
        self.late.kept.push(kept);
    }

    /// Draws the kept draws whose pipeline is now built. `cb` is recording, outside a
    /// rendering instance.
    pub(super) fn draw_late(&mut self, d: &Device, cb: vk::CommandBuffer) {
        if self.late.kept.is_empty() {
            return;
        }
        for mut kept in std::mem::take(&mut self.late.kept) {
            // SAFETY: `Held` keeps the object alive.
            let Some(pd) = (unsafe { pipeline_data(kept.pipeline.0) }) else {
                continue;
            };
            let rect = kept.list.rectangles();
            let draw = &mut self.draw;
            let Some(Some(bl)) = draw.bindless.as_mut() else {
                self.late.kept.push(kept);
                continue;
            };
            let state = match draw.pipelines.get(bl, &mut draw.samplers, pd, rect, &[]) {
                Outcome::Built(_) => State::Built,
                Outcome::Pending(_) => State::Pending,
                Outcome::Failed(_) => State::Failed,
            };
            let gone = kept
                .targets
                .iter()
                .any(|t| info_of_checked(t.resource as *mut c_void) != Some((t.desc, t.address)));
            let written = (kept.targets.iter())
                .any(|t| t.colour && !t.written && self.received_something(t.resource));
            match decide(state, gone, written, || {
                inputs_hash(&kept.list) != kept.inputs
            }) {
                Verdict::Keep => self.late.kept.push(kept),
                Verdict::Drop(why) => kept.log(&format!("dropped: {why}")),
                Verdict::Draw => {
                    std::mem::swap(&mut self.draw.list, &mut kept.list);
                    self.late.drawing = true;
                    let r = self.try_draw(d, cb, &kept.command, None, &[]);
                    self.late.drawing = false;
                    std::mem::swap(&mut self.draw.list, &mut kept.list);
                    match r {
                        Ok(()) => {
                            self.stats.drawn += 1;
                            kept.log("drawn late");
                        }
                        // a variant of the pipeline for a target of a twin format
                        Err(Skip::Compiling(_)) => self.late.kept.push(kept),
                        Err(
                            Skip::Pipeline(w)
                            | Skip::Memory(w)
                            | Skip::Target(w)
                            | Skip::State(w)
                            | Skip::Stale(w),
                        ) => kept.log(&format!("dropped: {w}")),
                    }
                }
            }
        }
        self.end_rendering(d, cb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_only_at_zero() {
        assert!(switch(None));
        assert!(switch(Some("1")));
        assert!(!switch(Some("0")));
    }

    #[test]
    fn a_first_fill_is_a_direct_rectangle_into_an_untouched_target() {
        let fill = |direct, covers, w: &[bool]| is_first_fill(direct, covers, w.iter().copied());
        assert!(fill(true, true, &[false]));
        assert!(fill(true, true, &[true, false]));
        assert!(!fill(true, true, &[true]));
        assert!(!fill(true, true, &[]));
        assert!(!fill(false, true, &[false]));
        assert!(!fill(true, false, &[false]));
    }

    #[test]
    fn a_kept_draw_is_drawn_only_when_nothing_changed() {
        use State::{Built, Failed, Pending};
        let same = || false;
        assert_eq!(decide(Built, false, false, same), Verdict::Draw);
        assert_eq!(decide(Pending, false, false, same), Verdict::Keep);
        // a pending draw's inputs are not looked at yet
        assert_eq!(
            decide(Pending, false, false, || unreachable!()),
            Verdict::Keep
        );
        for (state, gone, written, changed) in [
            (Failed, false, false, false),
            (Built, true, false, false),
            (Pending, true, false, false),
            (Built, false, true, false),
            (Pending, false, true, false),
            (Built, false, false, true),
        ] {
            let v = decide(state, gone, written, || changed);
            assert!(matches!(v, Verdict::Drop(_)), "{v:?}");
        }
    }

    /// A root table in a descriptor heap's own memory, which is not title memory: its
    /// descriptors are part of what the draw reads.
    #[test]
    fn a_table_in_a_descriptor_heaps_own_memory_is_hashed() {
        use crate::d3d12::descriptor::{
            create_descriptor_heap, DescriptorHeapData, DESCRIPTOR_HEAP_IIDS,
        };
        // kind 0 (views), 16 descriptors; the zero words after the description are no placement
        let desc = [0u32, 16, 0, 0, 0, 0, 0, 0];
        let mut heap = std::ptr::null_mut();
        // SAFETY: a description with room after it, and a valid out pointer.
        let hr = unsafe {
            create_descriptor_heap(
                std::ptr::null_mut(),
                desc.as_ptr().cast(),
                &DESCRIPTOR_HEAP_IIDS[0],
                &mut heap,
            )
        };
        assert_eq!(hr, 0);
        // SAFETY: the heap object just made.
        let start = unsafe { XObject::<DescriptorHeapData>::data(heap) }.start;
        let mut list = ListState::default();
        list.root.tables.insert(0, start);
        let before = inputs_hash(&list);
        assert_eq!(inputs_hash(&list), before);
        // SAFETY: inside the heap's own memory.
        unsafe { (start as *mut u8).add(40).write(1) };
        assert_ne!(inputs_hash(&list), before);
    }
}
