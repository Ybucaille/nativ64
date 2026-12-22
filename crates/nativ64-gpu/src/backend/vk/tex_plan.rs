//! Texture planning from the CPU: what each draw of an execute could read according to its
//! stages' recipes (`recipe.rs`).
//!
//! `NATIV64_TEX_PLAN=shadow` only reports it, against what the root tables reach and, with
//! sampling feedback, against what the GPU sampled. `NATIV64_TEX_PLAN=cpu` also gives those
//! views (the candidates) their images before the rest of the heap gets any
//! (`VkBackend::fill_candidates`): the ones of the execute first, then those of the draws of
//! the last frames. `NATIV64_TEX_PLAN=only` also makes no extra image (`fill_extras`) for the
//! heap of an execute whose draws are all planned: a draw whose result is incomplete asks for
//! them only when it can read the heap at any slot (no recipe, an image access without an
//! expression, or a heap offset the recipe does not settle); one that indexes a table it binds
//! is bounded by the table's ranges, which the root scan makes resident already. No program
//! and no translation key depends on either mode.
//!
//! `residency::scan` calls [`Plan::draw`] for every draw, before it drops the tables it has
//! already read: two draws with the same tables can differ in a root constant. The recipes are
//! evaluated over title memory as it is when the execute is replayed. A load from a range the
//! GPU writes (copies, fills, the buffer UAVs of the programs seen) keeps its value and marks
//! the draw incomplete (`Unknown::GpuWritten`).
//!
//! shortcuts: buffer writes through the resource heap are not tracked; the written ranges of
//! an execute are those of its own commands up to the draw and those of the execute before.

use super::log_once;
use super::recipe::{Buffer, Descriptor, Node, NodeId, Recipes, Unknown};
use super::residency::Heap;
use super::rootblock::RootArgs;
use crate::d3d12::descriptor::{self, View};
use crate::d3d12::resource::{info_of_checked, ResourceDesc};
use crate::fx::{HashMap, HashSet};
use nativ64::api_ms_win_core_memory as table;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Loads and slots evaluated in one execute (a cap of its own: the scan has its own).
const PLAN_CAP: u64 = 1 << 22;
/// Values of one node.
const VALUES: usize = 256;
/// Bytes of a view slot.
const SLOT: u64 = 32;

/// What `NATIV64_TEX_PLAN` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    Shadow,
    Cpu,
    /// `cpu`, and a heap whose draws are all planned is not filled with extras.
    Only,
}

impl Mode {
    /// The candidates of the draws get their images first.
    pub(super) fn candidates(self) -> bool {
        matches!(self, Mode::Cpu | Mode::Only)
    }
}

fn mode_from(v: Option<&str>) -> Mode {
    match v {
        Some("shadow") => Mode::Shadow,
        Some("cpu") => Mode::Cpu,
        Some("only") => Mode::Only,
        _ => Mode::Off,
    }
}

#[cfg(test)]
thread_local! {
    /// The mode of the calling thread's test, over the environment's.
    pub(super) static FORCED: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

pub(super) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = FORCED.get() {
        return m;
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_from(std::env::var("NATIV64_TEX_PLAN").ok().as_deref()))
}

/// The draws are planned (`shadow` or `cpu`).
pub(super) fn enabled() -> bool {
    mode() != Mode::Off
}

/// The title's memory and descriptors as the evaluator sees them.
pub(super) trait World {
    /// `(address, bytes)` of the buffer view in the descriptor slot at `slot`.
    fn buffer(&self, slot: u64) -> Result<(u64, u64), Unknown>;
    /// The dword at `address`, None when it cannot be read.
    fn dword(&self, address: u64) -> Option<u32>;
    /// The registry index of the view in the descriptor slot at `slot`.
    fn view(&self, slot: u64) -> Result<u32, Unknown>;
}

/// Title memory and the view registry. Slots are only asked for inside a bound heap.
struct Title;

impl World for Title {
    fn buffer(&self, slot: u64) -> Result<(u64, u64), Unknown> {
        let view = descriptor::view(slot).ok_or(Unknown::NoDescriptor)?;
        let (_, address, size, _) =
            super::bindless::buffer_view(&view).ok_or(Unknown::NotABuffer)?;
        Ok((address, size))
    }

    fn dword(&self, address: u64) -> Option<u32> {
        let _pin = table::pin_committed(usize::try_from(address).ok()?, 4)?;
        // SAFETY: committed, and pinned while read.
        Some(unsafe { std::ptr::read_unaligned(address as *const u32) })
    }

    fn view(&self, slot: u64) -> Result<u32, Unknown> {
        // SAFETY: the caller checked the slot lies in a bound heap.
        unsafe { descriptor::registry_index_at(slot) }
            .filter(|&i| i != 0 && descriptor::view_at(i as usize).is_some())
            .ok_or(Unknown::NoDescriptor)
    }
}

/// The ranges the GPU writes: disjoint, `start -> end`.
#[derive(Default, Debug)]
pub(super) struct Written(BTreeMap<u64, u64>);

impl Written {
    pub(super) fn add(&mut self, mut start: u64, len: u64) {
        let mut end = start.saturating_add(len);
        if len == 0 {
            return;
        }
        while let Some((&s, &e)) = self.0.range(..=end).next_back() {
            if e < start {
                break;
            }
            (start, end) = (start.min(s), end.max(e));
            self.0.remove(&s);
        }
        self.0.insert(start, end);
    }

    fn overlaps(&self, start: u64, len: u64) -> bool {
        self.0
            .range(..start.saturating_add(len))
            .next_back()
            .is_some_and(|(_, &end)| end > start)
    }
}

/// The reasons a result is not complete, a bit per `Unknown`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Reasons(u16);

impl Reasons {
    const ALL: [Unknown; 11] = [
        Unknown::Dependency,
        Unknown::Cycle,
        Unknown::Limit,
        Unknown::NoRecipe,
        Unknown::Unset,
        Unknown::Overflow,
        Unknown::OutOfBounds,
        Unknown::Unreadable,
        Unknown::NotABuffer,
        Unknown::NoDescriptor,
        Unknown::GpuWritten,
    ];

    fn add(&mut self, u: Unknown) {
        self.0 |= 1 << u as u16;
    }

    fn join(&mut self, other: Reasons) {
        self.0 |= other.0;
    }

    #[cfg(test)]
    pub(super) fn has(self, u: Unknown) -> bool {
        self.0 & 1 << u as u16 != 0
    }

    pub(super) fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn iter(self) -> impl Iterator<Item = Unknown> {
        Self::ALL
            .iter()
            .copied()
            .filter(move |&u| self.0 & 1 << u as u16 != 0)
    }
}

/// The values a node can take, and why there may be others.
#[derive(Clone, Default)]
struct Set {
    values: Vec<u32>,
    why: Reasons,
}

impl Set {
    fn push(&mut self, v: u32) {
        if !self.values.contains(&v) {
            if self.values.len() < VALUES {
                self.values.push(v);
            } else {
                self.why.add(Unknown::Limit);
            }
        }
    }
}

/// The state of a draw a recipe is evaluated in.
pub(super) struct Draw<'a> {
    pub(super) args: &'a RootArgs,
    /// The bound view heaps.
    pub(super) heaps: &'a [Heap],
}

/// What one evaluation found.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Reach {
    /// `(descriptor slot, registry index)` of the views, in the order of the recipe's images.
    pub(super) views: Vec<(u64, u32)>,
    pub(super) why: Reasons,
}

struct Eval<'a, W: World> {
    draw: &'a Draw<'a>,
    world: &'a W,
    written: &'a Written,
    budget: &'a mut u64,
    nodes: Vec<Set>,
}

impl<W: World> Eval<'_, W> {
    fn spend(&mut self, why: &mut Reasons) -> bool {
        match self.budget.checked_sub(1) {
            Some(b) => {
                *self.budget = b;
                true
            }
            None => {
                why.add(Unknown::Limit);
                false
            }
        }
    }

    /// The set of an earlier node; a later or absent one is a cycle.
    fn get(&self, id: NodeId) -> Set {
        self.nodes.get(id as usize).cloned().unwrap_or_else(|| {
            let mut s = Set::default();
            s.why.add(Unknown::Cycle);
            s
        })
    }

    /// The slots `d` can name, inside their heap.
    fn slots(&mut self, d: Descriptor, why: &mut Reasons) -> Vec<u64> {
        let (base, offset) = match d {
            Descriptor::Table { param, offset } => (
                self.draw.args.tables.get(&param).copied().unwrap_or(0),
                offset,
            ),
            Descriptor::Heap { offset } => {
                (self.draw.heaps.first().map_or(0, |h| h.start()), offset)
            }
        };
        let offsets = self.get(offset);
        why.join(offsets.why);
        if base == 0 {
            why.add(Unknown::Unset);
            return Vec::new();
        }
        let Some(heap) = self
            .draw
            .heaps
            .iter()
            .find(|h| (h.start()..h.end()).contains(&base))
        else {
            why.add(Unknown::OutOfBounds);
            return Vec::new();
        };
        let mut out = Vec::new();
        for o in offsets.values {
            match base.checked_add(u64::from(o)) {
                Some(at) if at.checked_add(SLOT).is_some_and(|e| e <= heap.end()) => out.push(at),
                Some(_) => why.add(Unknown::OutOfBounds),
                None => why.add(Unknown::Overflow),
            }
        }
        out
    }

    fn load(&mut self, buffer: Buffer, offset: NodeId) -> Set {
        let offsets = self.get(offset);
        let mut out = Set {
            values: Vec::new(),
            why: offsets.why,
        };
        // `(address, bytes)` of each buffer; a root descriptor has no size
        let mut buffers = Vec::new();
        match buffer {
            Buffer::View(d) => {
                for slot in self.slots(d, &mut out.why) {
                    match self.world.buffer(slot) {
                        Ok((a, n)) => buffers.push((a, Some(n))),
                        Err(u) => out.why.add(u),
                    }
                }
            }
            Buffer::Root { param } => match self.draw.args.views.get(&param) {
                Some(&a) if a != 0 => buffers.push((a, None)),
                _ => out.why.add(Unknown::Unset),
            },
        }
        for (address, size) in buffers {
            for &o in &offsets.values {
                if !self.spend(&mut out.why) {
                    return out;
                }
                let o = u64::from(o);
                if size.is_some_and(|n| o + 4 > n) {
                    out.why.add(Unknown::OutOfBounds);
                    continue;
                }
                let Some(at) = address.checked_add(o) else {
                    out.why.add(Unknown::Overflow);
                    continue;
                };
                if self.written.overlaps(at, 4) {
                    out.why.add(Unknown::GpuWritten);
                }
                match self.world.dword(at) {
                    Some(v) => out.push(v),
                    None => out.why.add(Unknown::Unreadable),
                }
            }
        }
        out
    }

    fn binary(&mut self, a: NodeId, b: NodeId, op: fn(u32, u32) -> Option<u32>) -> Set {
        let (a, b) = (self.get(a), self.get(b));
        let mut out = Set {
            values: Vec::new(),
            why: a.why,
        };
        out.why.join(b.why);
        for &x in &a.values {
            for &y in &b.values {
                if !self.spend(&mut out.why) {
                    return out;
                }
                match op(x, y) {
                    Some(v) => out.push(v),
                    None => out.why.add(Unknown::Overflow),
                }
            }
        }
        out
    }

    fn node(&mut self, node: &Node) -> Set {
        let mut out = Set::default();
        match node {
            Node::Const(v) => out.push(*v),
            Node::RootConstant { param, dword } => {
                match self
                    .draw
                    .args
                    .constants
                    .get(param)
                    .and_then(|c| c.get(*dword as usize))
                {
                    Some(&v) => out.push(v),
                    None => out.why.add(Unknown::Unset),
                }
            }
            Node::Load { buffer, offset } => return self.load(*buffer, *offset),
            Node::Add(a, b) => return self.binary(*a, *b, |x, y| Some(x.wrapping_add(y))),
            Node::Mul(a, b) => return self.binary(*a, *b, u32::checked_mul),
            Node::Shl(a, b) => {
                return self.binary(*a, *b, |x, y| {
                    let r = x.checked_shl(y)?;
                    (r >> y == x).then_some(r)
                })
            }
            Node::Shr(a, b) => return self.binary(*a, *b, u32::checked_shr),
            Node::And(a, b) => return self.binary(*a, *b, |x, y| Some(x & y)),
            Node::Or(a, b) => return self.binary(*a, *b, |x, y| Some(x | y)),
            Node::Union(of) => {
                for &id in of {
                    let s = self.get(id);
                    out.why.join(s.why);
                    s.values.into_iter().for_each(|v| out.push(v));
                }
            }
            Node::Bound { count, max } => {
                let count = self.get(*count);
                out.why.join(count.why);
                for n in count.values {
                    for k in 0..n.clamp(1, *max) {
                        out.push(k);
                    }
                    if n > *max {
                        out.why.add(Unknown::Limit);
                    }
                }
            }
            Node::Unknown(u) => out.why.add(*u),
        }
        out
    }
}

/// What a recipe reads of a draw, each once: the root constants, the tables and the root
/// descriptors. Found once per recipe, so that keying a draw does not walk its nodes.
#[derive(Default)]
pub(super) struct Reads {
    constants: Vec<(u32, u32)>,
    tables: Vec<u32>,
    views: Vec<u32>,
    /// The nodes the images' offsets depend on: the others are never evaluated.
    live: Vec<bool>,
}

/// The nodes `recipes.images` depend on, by id.
fn live_nodes(recipes: &Recipes) -> Vec<bool> {
    let mut live = vec![false; recipes.nodes.len()];
    let mut todo: Vec<NodeId> = recipes
        .images
        .iter()
        .map(|d| match d {
            Descriptor::Table { offset, .. } | Descriptor::Heap { offset } => *offset,
        })
        .collect();
    while let Some(id) = todo.pop() {
        let Some(seen) = live.get_mut(id as usize) else {
            continue;
        };
        if std::mem::replace(seen, true) {
            continue;
        }
        match &recipes.nodes[id as usize] {
            Node::Load { buffer, offset } => {
                todo.push(*offset);
                if let Buffer::View(
                    Descriptor::Table { offset, .. } | Descriptor::Heap { offset },
                ) = buffer
                {
                    todo.push(*offset);
                }
            }
            Node::Add(a, b)
            | Node::Mul(a, b)
            | Node::Shl(a, b)
            | Node::Shr(a, b)
            | Node::And(a, b)
            | Node::Or(a, b) => todo.extend([*a, *b]),
            Node::Union(of) => todo.extend(of.iter().copied()),
            Node::Bound { count, .. } => todo.push(*count),
            Node::Const(_) | Node::RootConstant { .. } | Node::Unknown(_) => {}
        }
    }
    live
}

impl Reads {
    pub(super) fn of(recipes: &Recipes) -> Reads {
        let mut r = Reads {
            live: live_nodes(recipes),
            ..Reads::default()
        };
        let table = |d: &Descriptor, r: &mut Reads| {
            if let Descriptor::Table { param, .. } = d {
                if !r.tables.contains(param) {
                    r.tables.push(*param);
                }
            }
        };
        for node in &recipes.nodes {
            match node {
                Node::RootConstant { param, dword } => {
                    if !r.constants.contains(&(*param, *dword)) {
                        r.constants.push((*param, *dword));
                    }
                }
                Node::Load {
                    buffer: Buffer::View(d),
                    ..
                } => table(d, &mut r),
                Node::Load {
                    buffer: Buffer::Root { param },
                    ..
                } if !r.views.contains(param) => r.views.push(*param),
                _ => {}
            }
        }
        recipes.images.iter().for_each(|d| table(d, &mut r));
        r
    }
}

/// What an evaluation of `recipes` reads of the draw: two draws with the same key reach the
/// same views (the title's memory does not change under the scan of an execute).
fn inputs(recipes: &Arc<Recipes>, reads: &Reads, draw: &Draw, key: &mut Vec<u64>) {
    key.clear();
    key.push(Arc::as_ptr(recipes) as u64);
    key.push(draw.heaps.first().map_or(0, |h| h.start()));
    for (param, dword) in &reads.constants {
        let v = draw.args.constants.get(param);
        let v = v.and_then(|c| c.get(*dword as usize));
        key.push(v.map_or(u64::MAX, |&v| u64::from(v)));
    }
    for param in &reads.tables {
        key.push(draw.args.tables.get(param).copied().unwrap_or(0));
    }
    for param in &reads.views {
        key.push(draw.args.views.get(param).copied().unwrap_or(0));
    }
}

/// The views `recipes` reach in the state of `draw`. Values that could be proved are kept when
/// others cannot.
#[cfg(test)]
pub(super) fn evaluate<W: World>(
    recipes: &Recipes,
    draw: &Draw,
    world: &W,
    written: &Written,
    budget: &mut u64,
) -> Reach {
    evaluate_live(recipes, &live_nodes(recipes), draw, world, written, budget)
}

/// `evaluate` over the nodes `live` marks (`live_nodes`).
fn evaluate_live<W: World>(
    recipes: &Recipes,
    live: &[bool],
    draw: &Draw,
    world: &W,
    written: &Written,
    budget: &mut u64,
) -> Reach {
    let mut e = Eval {
        draw,
        world,
        written,
        budget,
        nodes: Vec::with_capacity(recipes.nodes.len()),
    };
    for (node, &live) in recipes.nodes.iter().zip(live) {
        let set = if live { e.node(node) } else { Set::default() };
        e.nodes.push(set);
    }
    let mut out = Reach::default();
    recipes.unknown.iter().for_each(|&u| out.why.add(u));
    for &d in &recipes.images {
        for slot in e.slots(d, &mut out.why) {
            if !e.spend(&mut out.why) {
                return out;
            }
            match e.world.view(slot) {
                Ok(i) => out.views.push((slot, i)),
                Err(u) => out.why.add(u),
            }
        }
    }
    out
}

/// The pixel blob of the window pane program, whose recipe is written by hand until the
/// general producer covers it.
const WINDOW_BLOB: u64 = 0x3847_97cb_3a5c_9472;
/// Its material table: a buffer view this many bytes into the table at root parameter 0.
const WINDOW_TABLE: u32 = 0xa80;
/// The root constant (parameter 4) with the byte offset of the draw's material record.
const WINDOW_OFFSET: (u32, u32) = (4, 1);
/// The dwords of the record that are heap indices.
const WINDOW_FIELDS: [u32; 6] = [0, 4, 16, 20, 24, 32];

/// The window pane's recipe: `heap[table0[0xa80][constants4[1] + field]]`.
pub(super) fn window_recipes() -> Recipes {
    let mut r = Recipes::default();
    let at = r.node(Node::Const(WINDOW_TABLE));
    let buffer = Buffer::View(Descriptor::Table {
        param: 0,
        offset: at,
    });
    let record = r.node(Node::RootConstant {
        param: WINDOW_OFFSET.0,
        dword: WINDOW_OFFSET.1,
    });
    let five = r.node(Node::Const(5));
    for field in WINDOW_FIELDS {
        let field = r.node(Node::Const(field));
        let offset = r.node(Node::Add(record, field));
        let index = r.node(Node::Load { buffer, offset });
        let offset = r.node(Node::Shl(index, five));
        r.images.push(Descriptor::Heap { offset });
    }
    r
}

/// Whether the root layout rows `(root type, root parameter, user SGPRs)` are those the
/// window's recipe was read from: a table at parameter 0, at least two constants at
/// parameter 4 and the resource heap.
pub(super) fn window_layout(rows: &[(u32, u32, u32)]) -> bool {
    let has =
        |kind: u32, slot: u32, n: u32| rows.iter().any(|r| r.0 == kind && r.1 == slot && r.2 >= n);
    has(3, 0, 1) && has(0, WINDOW_OFFSET.0, 2) && rows.iter().any(|r| r.0 == 5)
}

/// Whether an incomplete result of `recipes` may stand for a slot of the heap nothing bounds:
/// an image access without an expression, or a heap offset (a table's slots are bounded by
/// its declared ranges, which the root scan reads).
fn anywhere(recipes: &Recipes) -> bool {
    !recipes.unknown.is_empty()
        || recipes
            .images
            .iter()
            .any(|d| matches!(d, Descriptor::Heap { .. }))
}

/// What a stage of a pipeline brings to the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StagePlan {
    /// The hash of the blob.
    pub(super) hash: u64,
    /// The stage indexes the resource heap.
    pub(super) heap: bool,
    pub(super) recipes: Option<Arc<Recipes>>,
    pub(super) window: bool,
}

/// The plan of the stage `name` with blob `blob` and layout `rows`: the window's recipe first,
/// else none yet.
pub(super) fn stage_plan(name: &str, blob: &[u8], rows: &[(u32, u32, u32)]) -> StagePlan {
    let hash = crate::shader::fnv1a64(blob);
    let window = name == "pixel" && hash == WINDOW_BLOB && window_layout(rows);
    let heap = rows.iter().any(|r| r.0 == 5);
    if heap && !window {
        super::material_reach::request(hash, name, blob);
        if mode() == Mode::Shadow {
            log_once(format!(
                "tex-plan: no recipe for the {name} program {hash:016x}"
            ));
        }
    }
    StagePlan {
        hash,
        heap,
        recipes: window.then(|| Arc::new(window_recipes())),
        window,
    }
}

/// The counts of one execute.
#[derive(Default)]
struct Execute {
    draws: u64,
    /// Draws with a stage that indexes the heap.
    heap_draws: u64,
    /// Of those, draws with such a stage without a recipe.
    without: u64,
    programs_without: HashSet<u64>,
    /// Draws by reason.
    why: BTreeMap<Unknown, u64>,
    /// Draws evaluated to a complete result.
    complete: u64,
    candidates: BTreeSet<u32>,
    /// The same, in the order the draws reached them.
    ordered: Vec<u32>,
    /// `(slot, registry index)` sets the window's recipe found.
    window: BTreeSet<Vec<(u64, u32)>>,
    /// Some draw can read the heap at a slot nothing proves (see the module's doc).
    whole: bool,
    /// The views of each complete evaluation that reaches some, and the stage-draws that
    /// used it.
    groups: Vec<(Vec<u32>, u64)>,
}

/// What an evaluation of one stage found: kept for the draws that share its inputs.
#[derive(Clone, Copy)]
struct Found {
    why: Reasons,
    whole: bool,
    group: Option<usize>,
}

/// The shadow plan of the backend.
#[derive(Default)]
pub(super) struct Plan {
    execute: Execute,
    executes: u64,
    budget: u64,
    /// Ranges the GPU wrote up to the draw being read, and those of this execute alone.
    written: Written,
    own: Written,
    /// The reasons of each evaluation of the execute, by its `inputs`: draws that share a
    /// material are evaluated once. A write between two of them is not seen (`GpuWritten`).
    memo: HashMap<Vec<u64>, Found>,
    key: Vec<u64>,
    /// What each recipe reads of a draw, by the address of its `Arc` (kept alive here).
    reads: HashMap<usize, (Arc<Recipes>, Arc<Reads>)>,
    /// By registry index, the last frame a draw had it as a candidate.
    recent: HashMap<u32, u64>,
    /// Counted since the last line of `take_line`.
    totals: Totals,
    /// The textures (key and bytes) the root tables, the candidates and the resident GPU
    /// written ones reached in all the executes of the run (`report`).
    union: Union,
}

#[derive(Default)]
struct Union {
    roots: HashMap<(u64, u64), u64>,
    candidates: HashMap<(u64, u64), u64>,
    written: HashMap<(u64, u64), u64>,
}

/// What the plan did since the last memory line.
#[derive(Default)]
struct Totals {
    heap_draws: u64,
    complete: u64,
    without: u64,
    programs_without: HashSet<u64>,
    cpu: std::time::Duration,
    frame: u64,
    executes: u64,
    /// Executes that ask for the heap's extras (`Execute::whole`).
    whole: u64,
    /// Stage-draws with a complete result that reaches views, and those with one of them
    /// without an image.
    reads: u64,
    reads_without_image: u64,
    /// Evaluations made, evaluations found by their inputs, the loads and operations the
    /// first cost and the time they took.
    evals: u64,
    hits: u64,
    units: u64,
    eval_time: std::time::Duration,
}

impl Plan {
    /// Starts an execute; `before` are the ranges the GPU wrote in the one before.
    pub(super) fn begin(&mut self, before: impl Iterator<Item = (u64, u64)>) {
        self.execute = Execute::default();
        self.memo.clear();
        self.executes += 1;
        self.budget = PLAN_CAP;
        self.written = std::mem::take(&mut self.own);
        for (start, len) in before {
            self.written.add(start, len);
        }
    }

    /// The execute's draws can read the heap at a slot nothing proves: its extras are needed
    /// (`NATIV64_TEX_PLAN=only`).
    pub(super) fn needs_extras(&self) -> bool {
        self.execute.whole
    }

    /// The execute is synced: counts its stage-draws that read a view without an image
    /// (`has_image` says whether a registry index has one, or needs none).
    pub(super) fn synced(&mut self, has_image: impl Fn(u32) -> bool) {
        self.totals.executes += 1;
        self.totals.whole += u64::from(self.execute.whole);
        for (views, draws) in &self.execute.groups {
            if !views.iter().all(|&i| has_image(i)) {
                self.totals.reads_without_image += draws;
            }
        }
    }

    /// A range a command of the stream writes on the GPU.
    pub(super) fn write(&mut self, start: u64, len: u64) {
        self.written.add(start, len);
        self.own.add(start, len);
    }

    /// The candidates of the execute in the order the draws reached them, then those of the
    /// draws of the last `keep` frames that this execute does not name (the latest frame
    /// first).
    pub(super) fn candidates(&mut self, frame: u64, keep: u64) -> Vec<u32> {
        self.recent.retain(|_, f| *f + keep >= frame);
        let mut out = self.execute.ordered.clone();
        let mut older: Vec<(u64, u32)> = self
            .recent
            .iter()
            .filter(|(i, _)| !self.execute.candidates.contains(i))
            .map(|(&i, &f)| (u64::MAX - f, i))
            .collect();
        older.sort_unstable();
        out.extend(older.into_iter().map(|(_, i)| i));
        for &i in &self.execute.ordered {
            self.recent.insert(i, frame);
        }
        out
    }

    /// Registry index `i` names another view now.
    pub(super) fn forget(&mut self, i: u32) {
        self.recent.remove(&i);
    }

    /// Time spent evaluating the draws.
    pub(super) fn spent(&mut self, t: std::time::Duration) {
        self.totals.cpu += t;
    }

    /// The counts since the last call, `frame` being the current one.
    pub(super) fn take_line(&mut self, frame: u64) -> String {
        let t = std::mem::take(&mut self.totals);
        self.totals.frame = frame;
        let frames = frame.saturating_sub(t.frame).max(1);
        format!(
            "plan heap draws {} complete {} without recipe yet {} ({} programs), reads of complete \
             draws {} without image {}, executes {} asking for extras {}, plan eval {:.2} \
             ms/frame (evaluations {} for {} loads and operations in {:.2} ms, {} found by their \
             inputs)",
            t.heap_draws,
            t.complete,
            t.without,
            t.programs_without.len(),
            t.reads,
            t.reads_without_image,
            t.executes,
            t.whole,
            t.cpu.as_secs_f64() * 1e3 / frames as f64,
            t.evals,
            t.units,
            t.eval_time.as_secs_f64() * 1e3 / frames as f64,
            t.hits,
        )
    }

    /// One draw or dispatch with the root arguments it reads. `uavs` are the `(root
    /// parameter, slot in the table)` of the unordered access views its programs declare.
    pub(super) fn draw(
        &mut self,
        args: &RootArgs,
        heaps: &[Heap],
        uavs: &[(u32, u32)],
        stages: &[StagePlan],
    ) {
        self.execute.draws += 1;
        let mut why = Reasons::default();
        let (mut heap, mut without, mut whole) = (false, false, false);
        for s in stages {
            heap |= s.heap;
            let found = s
                .recipes
                .clone()
                .or_else(|| super::material_reach::ready(s.hash));
            let Some(r) = &found else {
                if s.heap {
                    without = true;
                    whole = true;
                    why.add(Unknown::NoRecipe);
                    self.execute.programs_without.insert(s.hash);
                    self.totals.programs_without.insert(s.hash);
                }
                continue;
            };
            let draw = Draw { args, heaps };
            let reads = Arc::clone(
                &self
                    .reads
                    .entry(Arc::as_ptr(r) as usize)
                    .or_insert_with(|| (Arc::clone(r), Arc::new(Reads::of(r))))
                    .1,
            );
            inputs(r, &reads, &draw, &mut self.key);
            let found = if let Some(&known) = self.memo.get(&self.key) {
                self.totals.hits += 1;
                known
            } else {
                let (t, before) = (std::time::Instant::now(), self.budget);
                let reach = evaluate_live(
                    r,
                    &reads.live,
                    &draw,
                    &Title,
                    &self.written,
                    &mut self.budget,
                );
                self.totals.evals += 1;
                self.totals.units += before - self.budget;
                self.totals.eval_time += t.elapsed();
                let group = (reach.why.is_empty() && !reach.views.is_empty()).then(|| {
                    let views = reach.views.iter().map(|v| v.1).collect();
                    self.execute.groups.push((views, 0));
                    self.execute.groups.len() - 1
                });
                for &(_, i) in &reach.views {
                    if self.execute.candidates.insert(i) {
                        self.execute.ordered.push(i);
                    }
                }
                let found = Found {
                    why: reach.why,
                    whole: !reach.why.is_empty() && anywhere(r),
                    group,
                };
                if s.window && self.execute.window.len() < 4 {
                    self.execute.window.insert(reach.views);
                }
                self.memo.insert(self.key.clone(), found);
                found
            };
            why.join(found.why);
            whole |= found.whole;
            if let Some(g) = found.group {
                self.execute.groups[g].1 += 1;
                self.totals.reads += 1;
            }
        }
        self.execute.whole |= whole;
        self.execute.heap_draws += u64::from(heap);
        self.execute.without += u64::from(without);
        self.execute.complete += u64::from(heap && why.is_empty());
        self.totals.heap_draws += u64::from(heap);
        self.totals.without += u64::from(without);
        self.totals.complete += u64::from(heap && why.is_empty());
        for u in why.iter() {
            *self.execute.why.entry(u).or_default() += 1;
        }
        // what this draw may write is the GPU's for the draws after it
        for &(param, at) in uavs {
            let Some(&handle) = args.tables.get(&param) else {
                continue;
            };
            let slot = handle.saturating_add(u64::from(at) * SLOT);
            if !heaps.iter().any(|h| (h.start()..h.end()).contains(&slot)) {
                continue;
            }
            if let Some(view @ View::Unordered(..)) = descriptor::view(slot) {
                if let Some((_, address, size, _)) = super::bindless::buffer_view(&view) {
                    self.write(address, size);
                }
            }
        }
    }

    /// The report of the execute: what the recipes found against `roots` (what the root
    /// tables reach) and `sampled` (what the GPU reported, None without feedback).
    pub(super) fn report(&mut self, roots: &[u32], sampled: Option<&[u32]>, resident: &[Resident]) {
        self.note_union(roots, resident);
        let x = &self.execute;
        if x.draws == 0 {
            return;
        }
        let why: Vec<String> = x.why.iter().map(|(u, n)| format!("{u:?} {n}")).collect();
        let n = self.executes;
        eprintln!(
            "tex-plan: execute {n}: draws {}, heap {}, without recipe {} ({} programs), complete {}, \
             unknown draws [{}]; candidates {}, roots {}",
            x.draws,
            x.heap_draws,
            x.without,
            x.programs_without.len(),
            x.complete,
            why.join(", "),
            images(x.candidates.iter().copied()),
            images(roots.iter().copied()),
        );
        eprintln!(
            "tex-plan: execute {n}: union since the start: roots {}; candidates {}; written \
             resident {}; all three {}; resident now {} images {:.1} MiB, placed {} {:.1} MiB",
            sizes(self.union.roots.iter()),
            sizes(self.union.candidates.iter()),
            sizes(self.union.written.iter()),
            sizes(
                self.union
                    .roots
                    .iter()
                    .chain(&self.union.candidates)
                    .chain(&self.union.written)
            ),
            resident.iter().filter(|r| !r.placed).count(),
            mib(resident.iter().filter(|r| !r.placed).map(|r| r.bytes).sum()),
            resident.iter().filter(|r| r.placed).count(),
            mib(resident.iter().filter(|r| r.placed).map(|r| r.bytes).sum()),
        );
        for views in &x.window {
            let list: Vec<String> = views
                .iter()
                .map(|&(slot, i)| format!("slot {slot:#x} view {i} ({})", images([i].into_iter())))
                .collect();
            eprintln!(
                "tex-plan: execute {n}: window, {} views: {}",
                views.len(),
                list.join("; ")
            );
        }
        let Some(sampled) = sampled else {
            return;
        };
        let roots: HashSet<u32> = roots.iter().copied().collect();
        let sampled: BTreeSet<u32> = sampled.iter().copied().filter(|&i| i != 0).collect();
        eprintln!(
            "tex-plan: execute {n}: marks: sampled {}; in roots {}; predicted {}; missed {}; \
             predicted never sampled {}",
            images(sampled.iter().copied()),
            images(sampled.iter().copied().filter(|i| roots.contains(i))),
            images(
                sampled
                    .iter()
                    .copied()
                    .filter(|i| !roots.contains(i) && x.candidates.contains(i))
            ),
            images(
                sampled
                    .iter()
                    .copied()
                    .filter(|i| !roots.contains(i) && !x.candidates.contains(i))
            ),
            images(
                x.candidates
                    .iter()
                    .copied()
                    .filter(|i| !roots.contains(i) && !sampled.contains(i))
            ),
        );
    }
}

/// A texture with an image now.
pub(super) struct Resident {
    pub(super) key: (u64, u64),
    pub(super) bytes: u64,
    pub(super) placed: bool,
    /// The GPU can write it (a target, a copy, an unordered access view).
    pub(super) written: bool,
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

/// "`images` images, `MiB` MiB" of textures, each once.
fn sizes<'a>(of: impl Iterator<Item = (&'a (u64, u64), &'a u64)>) -> String {
    let seen: HashMap<_, _> = of.map(|(k, b)| (*k, *b)).collect();
    format!("{} images {:.1} MiB", seen.len(), mib(seen.values().sum()))
}

impl Plan {
    /// Adds the textures of `roots`, the candidates of the execute and what is resident and
    /// written by the GPU to the union of the run.
    fn note_union(&mut self, roots: &[u32], resident: &[Resident]) {
        for &i in roots {
            if let Some((key, bytes)) = image_of(i) {
                self.union.roots.insert(key, bytes);
            }
        }
        for &i in &self.execute.candidates {
            if let Some((key, bytes)) = image_of(i) {
                self.union.candidates.insert(key, bytes);
            }
        }
        for r in resident.iter().filter(|r| r.written) {
            self.union.written.insert(r.key, r.bytes);
        }
    }
}

/// "`views` views, `images` images, `MiB` MiB" for registry indices: the textures behind
/// them, each once (buffers count as views only).
fn images(indices: impl Iterator<Item = u32>) -> String {
    let mut views = 0u64;
    let mut seen: HashMap<(u64, u64), u64> = HashMap::default();
    for i in indices {
        views += 1;
        if let Some((key, bytes)) = image_of(i) {
            seen.insert(key, bytes);
        }
    }
    let bytes: u64 = seen.values().sum();
    format!(
        "{views} views {} images {:.1} MiB",
        seen.len(),
        bytes as f64 / f64::from(1 << 20)
    )
}

/// What tells two placed textures at one address apart.
pub(super) fn shape(desc: &ResourceDesc) -> u64 {
    desc.width << 32 | u64::from(desc.height) << 8 | u64::from(desc.format)
}

/// The texture behind registry index `i`: what identifies it and its bytes in title memory.
fn image_of(i: u32) -> Option<((u64, u64), u64)> {
    let (key, desc) = match descriptor::view_at(i as usize)? {
        View::Placed(false, rd, vd) => {
            let address = u64::from(vd[10]) | u64::from(vd[11]) << 32;
            let desc = super::textures::placed_desc(&rd);
            ((address, shape(&desc)), desc)
        }
        View::Shader(res, _) | View::Unordered(res, ..) => {
            let (desc, _) = info_of_checked(res as *mut _)?;
            ((res as u64, 0), desc)
        }
        _ => return None,
    };
    if desc.dimension == 1 {
        return None;
    }
    let size = crate::texture::Layout::new(&desc).ok()?.size;
    Some((key, size))
}

#[cfg(test)]
#[path = "material_reach_tests.rs"]
mod material_reach;
