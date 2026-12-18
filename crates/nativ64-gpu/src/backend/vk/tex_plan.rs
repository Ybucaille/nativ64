//! Texture planning from the CPU: what each draw of an execute could read according to its
//! stages' recipes (`recipe.rs`).
//!
//! `NATIV64_TEX_PLAN=shadow` only reports it, against what the root tables reach and, with
//! sampling feedback, against what the GPU sampled. `NATIV64_TEX_PLAN=cpu` also gives those
//! views (the candidates) their images before the rest of the heap gets any
//! (`VkBackend::fill_candidates`): the ones of the execute first, then those of the draws of
//! the last frames. No program and no translation key depends on either mode.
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
use crate::d3d12::resource::info_of_checked;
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
}

fn mode_from(v: Option<&str>) -> Mode {
    match v {
        Some("shadow") => Mode::Shadow,
        Some("cpu") => Mode::Cpu,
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
            Node::Unknown(u) => out.why.add(*u),
        }
        out
    }
}

/// What an evaluation of `recipes` reads of the draw: two draws with the same key reach the
/// same views (the title's memory does not change under the scan of an execute).
fn inputs(recipes: &Arc<Recipes>, draw: &Draw, key: &mut Vec<u64>) {
    key.clear();
    key.push(Arc::as_ptr(recipes) as u64);
    key.push(draw.heaps.first().map_or(0, |h| h.start()));
    let table = |d: &Descriptor, key: &mut Vec<u64>| {
        if let Descriptor::Table { param, .. } = d {
            key.push(draw.args.tables.get(param).copied().unwrap_or(0));
        }
    };
    for node in &recipes.nodes {
        match node {
            Node::RootConstant { param, dword } => {
                let v = draw.args.constants.get(param);
                let v = v.and_then(|c| c.get(*dword as usize));
                key.push(v.map_or(u64::MAX, |&v| u64::from(v)));
            }
            Node::Load { buffer, .. } => match buffer {
                Buffer::View(d) => table(d, key),
                Buffer::Root { param } => {
                    key.push(draw.args.views.get(param).copied().unwrap_or(0));
                }
            },
            _ => {}
        }
    }
    recipes.images.iter().for_each(|d| table(d, key));
}

/// The views `recipes` reach in the state of `draw`. Values that could be proved are kept when
/// others cannot.
pub(super) fn evaluate<W: World>(
    recipes: &Recipes,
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
    for node in &recipes.nodes {
        let set = e.node(node);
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
    memo: HashMap<Vec<u64>, Reasons>,
    key: Vec<u64>,
    /// By registry index, the last frame a draw had it as a candidate.
    recent: HashMap<u32, u64>,
    /// Counted since the last line of `take_line`.
    totals: Totals,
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
            "plan heap draws {} complete {} without recipe yet {} ({} programs), plan eval {:.2} \
             ms/frame",
            t.heap_draws,
            t.complete,
            t.without,
            t.programs_without.len(),
            t.cpu.as_secs_f64() * 1e3 / frames as f64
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
        let (mut heap, mut without) = (false, false);
        for s in stages {
            heap |= s.heap;
            let found = s
                .recipes
                .clone()
                .or_else(|| super::material_reach::ready(s.hash));
            let Some(r) = &found else {
                if s.heap {
                    without = true;
                    why.add(Unknown::NoRecipe);
                    self.execute.programs_without.insert(s.hash);
                    self.totals.programs_without.insert(s.hash);
                }
                continue;
            };
            let draw = Draw { args, heaps };
            inputs(r, &draw, &mut self.key);
            if let Some(&known) = self.memo.get(&self.key) {
                why.join(known);
                continue;
            }
            let reach = evaluate(r, &draw, &Title, &self.written, &mut self.budget);
            self.memo.insert(self.key.clone(), reach.why);
            why.join(reach.why);
            for &(_, i) in &reach.views {
                if self.execute.candidates.insert(i) {
                    self.execute.ordered.push(i);
                }
            }
            if s.window && self.execute.window.len() < 4 {
                self.execute.window.insert(reach.views);
            }
        }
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
    pub(super) fn report(&self, roots: &[u32], sampled: Option<&[u32]>) {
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

/// The texture behind registry index `i`: what identifies it and its bytes in title memory.
fn image_of(i: u32) -> Option<((u64, u64), u64)> {
    let (key, desc) = match descriptor::view_at(i as usize)? {
        View::Placed(false, rd, vd) => {
            let address = u64::from(vd[10]) | u64::from(vd[11]) << 32;
            let desc = super::textures::placed_desc(&rd);
            let shape = desc.width << 32 | u64::from(desc.height) << 8 | u64::from(desc.format);
            ((address, shape), desc)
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
