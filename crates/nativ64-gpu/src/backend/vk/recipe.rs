//! Which images a stage can read, as data: expressions over the draw's root arguments and the
//! title's tables that the CPU evaluates before the draw, without any change to the programs.
//!
//! A producer (`material_reach.rs`) reads one stage and returns its [`Recipes`]:
//!
//! ```ignore
//! pub(super) fn recipes(blob: &[u8], stage: &str) -> Recipes
//! ```
//!
//! `blob` is the stage's shader blob and `stage` its name in the pipeline ("vertex", "pixel",
//! "compute", "mesh", "amplification"). The result depends on nothing else, so the caller keeps
//! it by the blob's hash. It never lists a value read at one execute.
//!
//! Every image access of the stage that is not a plain root table slot (those the residency
//! scan already follows) is either an entry of `images` or a reason in `unknown`: what is left
//! out of both is taken as "not read".

/// An index into [`Recipes::nodes`]. A node only names nodes before it.
pub(super) type NodeId = u32;

/// Why a set of values or slots is not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Unknown {
    // the producer's
    /// The value depends on something the CPU does not have (a lane, an interpolant, a texel)
    /// or on an operation the producer does not follow.
    Dependency,
    /// A loop without a bound.
    Cycle,
    /// A cap of the producer or of the evaluator was reached.
    Limit,
    // the evaluator's
    /// The program has no recipe.
    NoRecipe,
    /// A root constant, table, root descriptor or heap that was never set.
    Unset,
    /// Address arithmetic overflowed.
    Overflow,
    /// A slot outside its heap, or a load outside its buffer view.
    OutOfBounds,
    /// Memory that cannot be read.
    Unreadable,
    /// A descriptor that holds no buffer view where one is needed.
    NotABuffer,
    /// A slot without a view (null).
    NoDescriptor,
    /// A buffer the GPU writes: what the CPU reads may not be what the draw reads.
    GpuWritten,
}

/// Where a 32-byte view descriptor is. `offset` is in bytes, a 32-bit value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Descriptor {
    /// From the handle of the descriptor table at root parameter `param`.
    Table { param: u32, offset: NodeId },
    /// From the start of the bound resource heap (an index `i` of the heap is offset
    /// `i << 5`).
    Heap { offset: NodeId },
}

/// The memory a load reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Buffer {
    /// The buffer view the descriptor holds.
    View(Descriptor),
    /// The root descriptor at root parameter `param`.
    Root { param: u32 },
}

/// A set of 32-bit values. The operators apply to every pair of the two sets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Node {
    Const(u32),
    /// Dword `dword` of the root constants at root parameter `param`.
    RootConstant {
        param: u32,
        dword: u32,
    },
    /// The dword `offset` bytes into `buffer`.
    Load {
        buffer: Buffer,
        offset: NodeId,
    },
    /// Wrapping, as on the GPU (negative offsets are additions).
    Add(NodeId, NodeId),
    /// `Mul` and `Shl` count lost bits as `Unknown::Overflow`.
    Mul(NodeId, NodeId),
    Shl(NodeId, NodeId),
    Shr(NodeId, NodeId),
    And(NodeId, NodeId),
    Or(NodeId, NodeId),
    /// Any of these (the arms of a phi or a select).
    Union(Vec<NodeId>),
    /// The counter of a loop that runs `count` times (a do-while: its body runs once at
    /// least): every value from 0 up to `count - 1`, for each value `count` can take. Counts
    /// above `max` give the values below `max` and `Unknown::Limit`, since the loop may go on.
    Bound {
        count: NodeId,
        max: u32,
    },
    Unknown(Unknown),
}

/// What one stage can read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Recipes {
    pub(super) nodes: Vec<Node>,
    /// The descriptors of the images the stage samples, loads or stores.
    pub(super) images: Vec<Descriptor>,
    /// Image accesses with no expression at all.
    pub(super) unknown: Vec<Unknown>,
}

impl Recipes {
    /// Adds `node` and returns its id.
    pub(super) fn node(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        (self.nodes.len() - 1) as NodeId
    }
}
