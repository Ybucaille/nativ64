//! The evaluator of the texture plan over a made-up memory.

use super::*;
use crate::d3d12::command::Command;

const HEAP: u64 = 0x10_000;
const MOVED: u64 = 0x90_000;
const SLOTS: u64 = 256;
const BUFFER: u64 = 0x500_000;

#[derive(Default)]
struct Fake {
    buffers: HashMap<u64, (u64, u64)>,
    views: HashMap<u64, u32>,
    memory: HashMap<u64, u32>,
}

impl World for Fake {
    fn buffer(&self, slot: u64) -> Result<(u64, u64), Unknown> {
        match self.buffers.get(&slot) {
            Some(&b) => Ok(b),
            None if self.views.contains_key(&slot) => Err(Unknown::NotABuffer),
            None => Err(Unknown::NoDescriptor),
        }
    }

    fn dword(&self, address: u64) -> Option<u32> {
        self.memory.get(&address).copied()
    }

    fn view(&self, slot: u64) -> Result<u32, Unknown> {
        self.views.get(&slot).copied().ok_or(Unknown::NoDescriptor)
    }
}

/// Two material records at 0 and 64 of the table's buffer, naming the heap indices 100..106
/// and 110..116, each slot `i` holding the view `1000 + i`.
fn fake() -> Fake {
    let mut f = Fake::default();
    f.buffers
        .insert(HEAP + u64::from(WINDOW_TABLE), (BUFFER, 128));
    for (record, first) in [(0u64, 100u32), (64, 110)] {
        for (k, field) in WINDOW_FIELDS.iter().enumerate() {
            f.memory
                .insert(BUFFER + record + u64::from(*field), first + k as u32);
        }
    }
    for i in 100..116u32 {
        f.views.insert(HEAP + 32 * u64::from(i), 1000 + i);
    }
    f
}

fn args(offset: u32) -> RootArgs {
    let mut a = RootArgs::default();
    a.apply(&Command::RootTable {
        compute: false,
        slot: 0,
        handle: HEAP,
    });
    a.apply(&Command::RootConstants {
        compute: false,
        slot: 4,
        offset: 0,
        values: vec![7, offset],
    });
    a
}

fn eval(f: &Fake, a: &RootArgs, heap: u64, written: &Written) -> Reach {
    let heaps = [Heap::new(heap, SLOTS)];
    let draw = Draw {
        args: a,
        heaps: &heaps,
    };
    evaluate(&window_recipes(), &draw, f, written, &mut { PLAN_CAP })
}

fn indices(r: &Reach) -> Vec<u32> {
    r.views.iter().map(|v| v.1).collect()
}

#[test]
fn the_window_recipe_finds_its_six_views() {
    let r = eval(&fake(), &args(0), HEAP, &Written::default());
    assert_eq!(indices(&r), [1100, 1101, 1102, 1103, 1104, 1105]);
    assert_eq!(r.views[1].0, HEAP + 32 * 101);
    assert!(r.why.is_empty(), "{:?}", r.why);
}

#[test]
fn the_window_layout_is_checked() {
    let rows = [(3, 0, 1), (0, 4, 2), (5, 7, 1)];
    assert!(window_layout(&rows));
    assert!(!window_layout(&rows[..2]));
    assert!(!window_layout(&[(3, 0, 1), (0, 4, 1), (5, 7, 1)]));
    assert!(!window_layout(&[(3, 1, 1), (0, 4, 2), (5, 7, 1)]));
    // another blob with the same layout gets no recipe
    assert!(!stage_plan("pixel", b"not the window", &rows).window);
}

#[test]
fn a_constant_rewritten_in_part_gives_another_record() {
    let f = fake();
    let mut a = args(0);
    let first = eval(&f, &a, HEAP, &Written::default());
    a.apply(&Command::RootConstants {
        compute: false,
        slot: 4,
        offset: 1,
        values: vec![64],
    });
    let second = eval(&f, &a, HEAP, &Written::default());
    assert_eq!(indices(&first)[0], 1100);
    assert_eq!(indices(&second)[0], 1110);
}

#[test]
fn the_views_follow_the_bound_heap() {
    let mut f = fake();
    f.buffers
        .insert(MOVED + u64::from(WINDOW_TABLE), (BUFFER, 128));
    f.views.insert(MOVED + 32 * 100, 5);
    let mut a = args(0);
    a.apply(&Command::RootTable {
        compute: false,
        slot: 0,
        handle: MOVED,
    });
    let r = eval(&f, &a, MOVED, &Written::default());
    assert_eq!(indices(&r), [5]);
    assert!(r.why.has(Unknown::NoDescriptor));
    // the table's handle is in no bound heap
    let r = eval(&f, &a, HEAP, &Written::default());
    assert!(r.views.is_empty() && r.why.has(Unknown::OutOfBounds));
    let r = eval(&f, &RootArgs::default(), HEAP, &Written::default());
    assert!(r.views.is_empty() && r.why.has(Unknown::Unset));
}

#[test]
fn a_load_past_the_view_keeps_the_proved_views() {
    let mut f = fake();
    f.buffers
        .insert(HEAP + u64::from(WINDOW_TABLE), (BUFFER, 28));
    let r = eval(&f, &args(0), HEAP, &Written::default());
    assert_eq!(indices(&r), [1100, 1101, 1102, 1103, 1104]);
    assert!(r.why.has(Unknown::OutOfBounds));
}

#[test]
fn a_view_slot_past_the_heap_and_an_overflowing_index() {
    let mut f = fake();
    f.memory.insert(BUFFER, SLOTS as u32);
    f.memory.insert(BUFFER + 4, 1 << 27);
    let r = eval(&f, &args(0), HEAP, &Written::default());
    assert_eq!(indices(&r), [1102, 1103, 1104, 1105]);
    assert!(r.why.has(Unknown::OutOfBounds) && r.why.has(Unknown::Overflow));
}

#[test]
fn null_slots_and_tables_without_a_buffer_are_unknown() {
    let mut f = fake();
    f.views.remove(&(HEAP + 32 * 100));
    let r = eval(&f, &args(0), HEAP, &Written::default());
    assert_eq!(indices(&r), [1101, 1102, 1103, 1104, 1105]);
    assert!(r.why.has(Unknown::NoDescriptor));
    let at = HEAP + u64::from(WINDOW_TABLE);
    f.buffers.remove(&at);
    f.views.insert(at, 3);
    let r = eval(&f, &args(0), HEAP, &Written::default());
    assert!(r.views.is_empty() && r.why.has(Unknown::NotABuffer));
}

#[test]
fn a_slot_replaced_between_two_executes_is_seen() {
    let mut f = fake();
    let first = eval(&f, &args(0), HEAP, &Written::default());
    f.views.insert(HEAP + 32 * 100, 9);
    let second = eval(&f, &args(0), HEAP, &Written::default());
    assert_eq!((indices(&first)[0], indices(&second)[0]), (1100, 9));
}

#[test]
fn unreadable_and_gpu_written_memory_are_unknown() {
    let mut f = fake();
    f.memory.remove(&BUFFER);
    let r = eval(&f, &args(0), HEAP, &Written::default());
    assert_eq!(indices(&r).len(), 5);
    assert!(r.why.has(Unknown::Unreadable) && !r.why.has(Unknown::GpuWritten));
    let mut w = Written::default();
    w.add(BUFFER + 16, 4);
    let r = eval(&fake(), &args(0), HEAP, &w);
    // the value is kept, the result is not complete
    assert_eq!(indices(&r).len(), 6);
    assert!(r.why.has(Unknown::GpuWritten));
}

#[test]
fn caps_cycles_and_unknown_nodes_are_reported() {
    let f = fake();
    let a = args(0);
    let heaps = [Heap::new(HEAP, SLOTS)];
    let draw = Draw {
        args: &a,
        heaps: &heaps,
    };
    let none = Written::default();
    let r = evaluate(&window_recipes(), &draw, &f, &none, &mut 0);
    assert!(r.views.is_empty() && r.why.has(Unknown::Limit));
    let mut recipes = Recipes::default();
    let later = recipes.node(Node::Add(5, 5));
    let what = recipes.node(Node::Unknown(Unknown::Dependency));
    let known = recipes.node(Node::Const(32 * 101));
    let offset = recipes.node(Node::Union(vec![later, what, known]));
    recipes.images.push(Descriptor::Heap { offset });
    let r = evaluate(&recipes, &draw, &f, &none, &mut { PLAN_CAP });
    assert_eq!(indices(&r), [1101]);
    assert!(r.why.has(Unknown::Cycle) && r.why.has(Unknown::Dependency));
}

#[test]
fn the_inputs_of_an_evaluation_change_with_what_it_reads() {
    let recipes = std::sync::Arc::new(window_recipes());
    let heaps = [Heap::new(HEAP, SLOTS)];
    let key = |a: &RootArgs| {
        let mut key = Vec::new();
        inputs(
            &recipes,
            &Reads::of(&recipes),
            &Draw {
                args: a,
                heaps: &heaps,
            },
            &mut key,
        );
        key
    };
    let a = args(0);
    let mut other = args(0);
    // a constant the recipe does not read
    other.constants.get_mut(&4).unwrap()[0] ^= 1;
    assert_eq!(key(&a), key(&other));
    other.constants.get_mut(&4).unwrap()[1] += 32;
    assert_ne!(key(&a), key(&other));
}

#[test]
fn candidates_are_those_of_the_execute_then_those_of_the_last_frames() {
    let mut plan = Plan::default();
    let execute = |plan: &mut Plan, of: &[u32], frame| {
        plan.begin(std::iter::empty());
        plan.execute.candidates = of.iter().copied().collect();
        plan.execute.ordered = of.to_vec();
        plan.candidates(frame, 1)
    };
    assert_eq!(execute(&mut plan, &[7, 3], 1), [7, 3]);
    assert_eq!(execute(&mut plan, &[9, 3], 2), [9, 3, 7]);
    plan.forget(9);
    // the latest frame first, the forgotten one gone
    assert_eq!(execute(&mut plan, &[], 2), [3, 7]);
    // frames older than `keep` are dropped
    assert!(execute(&mut plan, &[], 4).is_empty());
}

#[test]
fn written_ranges_merge_and_live_one_more_execute() {
    let mut w = Written::default();
    for (start, len) in [(10, 10), (30, 10), (20, 10), (0, 0), (50, 1)] {
        w.add(start, len);
    }
    assert_eq!(w.0.into_iter().collect::<Vec<_>>(), [(10, 40), (50, 51)]);
    let mut plan = Plan::default();
    plan.begin(std::iter::empty());
    plan.write(100, 4);
    plan.begin([(200, 4)].into_iter());
    assert!(plan.written.overlaps(100, 4) && plan.written.overlaps(200, 4));
    plan.begin(std::iter::empty());
    assert!(!plan.written.overlaps(100, 4));
}

/// `heap[i]` for every `i` below a count read at the first dword of the window's table.
fn counted(f: &mut Fake, count: u32, written: &Written) -> Reach {
    for i in 0..16u32 {
        f.views.insert(HEAP + 32 * u64::from(i), 2000 + i);
    }
    f.memory.insert(BUFFER, count);
    let mut r = Recipes::default();
    let at = r.node(Node::Const(WINDOW_TABLE));
    let zero = r.node(Node::Const(0));
    let count = r.node(Node::Load {
        buffer: Buffer::View(Descriptor::Table {
            param: 0,
            offset: at,
        }),
        offset: zero,
    });
    let i = r.node(Node::Bound { count, max: 8 });
    let five = r.node(Node::Const(5));
    let offset = r.node(Node::Shl(i, five));
    r.images.push(Descriptor::Heap { offset });
    let a = args(0);
    let heaps = [Heap::new(HEAP, SLOTS)];
    let draw = Draw {
        args: &a,
        heaps: &heaps,
    };
    evaluate(&r, &draw, f, written, &mut { PLAN_CAP })
}

#[test]
fn a_bound_follows_the_count_read() {
    let mut f = fake();
    let r = counted(&mut f, 3, &Written::default());
    assert_eq!(indices(&r), [2000, 2001, 2002]);
    assert!(r.why.is_empty(), "{:?}", r.why);
    let r = counted(&mut f, 8, &Written::default());
    assert_eq!(indices(&r).len(), 8);
    assert!(r.why.is_empty(), "{:?}", r.why);
    // a loop that runs its body at least once
    let r = counted(&mut f, 0, &Written::default());
    assert_eq!(indices(&r), [2000]);
}

#[test]
fn a_bound_over_the_cap_keeps_the_cap_and_says_so() {
    let mut f = fake();
    let r = counted(&mut f, 9, &Written::default());
    assert_eq!(indices(&r).len(), 8);
    assert!(r.why.has(Unknown::Limit));
}

#[test]
fn a_bound_over_a_gpu_written_count_is_not_complete() {
    let mut f = fake();
    let mut w = Written::default();
    w.add(BUFFER, 4);
    let r = counted(&mut f, 2, &w);
    assert_eq!(indices(&r), [2000, 2001]);
    assert!(r.why.has(Unknown::GpuWritten));
}

#[test]
fn a_bound_over_a_count_that_cannot_be_read_gives_no_value() {
    let mut f = fake();
    for i in 0..16u32 {
        f.views.insert(HEAP + 32 * u64::from(i), 2000 + i);
    }
    f.memory.remove(&BUFFER);
    let r = counted_unreadable(&f);
    assert!(r.views.is_empty());
    assert!(r.why.has(Unknown::Unreadable));
}

fn counted_unreadable(f: &Fake) -> Reach {
    let mut r = Recipes::default();
    let at = r.node(Node::Const(WINDOW_TABLE));
    let zero = r.node(Node::Const(0));
    let count = r.node(Node::Load {
        buffer: Buffer::View(Descriptor::Table {
            param: 0,
            offset: at,
        }),
        offset: zero,
    });
    let i = r.node(Node::Bound { count, max: 8 });
    let five = r.node(Node::Const(5));
    let offset = r.node(Node::Shl(i, five));
    r.images.push(Descriptor::Heap { offset });
    let a = args(0);
    let heaps = [Heap::new(HEAP, SLOTS)];
    let draw = Draw {
        args: &a,
        heaps: &heaps,
    };
    evaluate(&r, &draw, f, &Written::default(), &mut { PLAN_CAP })
}

#[test]
fn only_plans_candidates_like_cpu() {
    assert_eq!(mode_from(Some("only")), Mode::Only);
    assert!(Mode::Only.candidates() && Mode::Cpu.candidates());
    assert!(!Mode::Shadow.candidates() && !Mode::Off.candidates());
}

#[test]
fn only_a_slot_nothing_bounds_asks_for_the_heap() {
    let mut r = Recipes::default();
    let offset = r.node(Node::Const(0));
    r.images.push(Descriptor::Table { param: 1, offset });
    assert!(!anywhere(&r), "a table's ranges are scanned already");
    r.images.push(Descriptor::Heap { offset });
    assert!(anywhere(&r));
    let mut r = Recipes::default();
    r.unknown.push(Unknown::Dependency);
    assert!(anywhere(&r), "an access without an expression");
}

#[test]
fn reads_without_an_image_are_counted_once_per_stage_draw() {
    let mut plan = Plan::default();
    plan.begin(std::iter::empty());
    plan.execute.groups = vec![(vec![1, 2], 3), (vec![4], 5)];
    plan.synced(|i| i != 2);
    assert_eq!(plan.totals.reads_without_image, 3);
    plan.begin(std::iter::empty());
    plan.execute.whole = true;
    plan.execute.groups = vec![(vec![4], 5)];
    plan.synced(|_| true);
    assert_eq!((plan.totals.reads_without_image, plan.totals.whole), (3, 1));
    assert_eq!(plan.totals.executes, 2);
}

#[test]
fn nodes_no_image_depends_on_are_not_evaluated() {
    let f = fake();
    let a = args(0);
    let heaps = [Heap::new(HEAP, SLOTS)];
    let draw = Draw {
        args: &a,
        heaps: &heaps,
    };
    let mut recipes = window_recipes();
    let clean = evaluate(&recipes, &draw, &f, &Written::default(), &mut { PLAN_CAP });
    // a load that nothing uses, and an unknown that nothing reads
    let at = recipes.node(Node::Const(WINDOW_TABLE));
    let zero = recipes.node(Node::Const(0));
    recipes.node(Node::Load {
        buffer: Buffer::View(Descriptor::Table {
            param: 0,
            offset: at,
        }),
        offset: zero,
    });
    recipes.node(Node::Unknown(Unknown::Dependency));
    let (mut with, mut without) = (PLAN_CAP, PLAN_CAP);
    let r = evaluate(&recipes, &draw, &f, &Written::default(), &mut with);
    evaluate(
        &window_recipes(),
        &draw,
        &f,
        &Written::default(),
        &mut without,
    );
    assert_eq!(r, clean);
    assert!(r.why.is_empty());
    assert_eq!(with, without, "the unused load spent nothing");
    let live = live_nodes(&recipes);
    assert!(!live[live.len() - 1] && !live[live.len() - 2]);
}
