//! The root block of a draw (chunk 10a, `docs/shaders.md`, Chunk 10 design): what the console
//! would have put in the user SGPRs, built from the list's current root arguments and the
//! stage's layout rows, with every address translated to the device.
//!
//! ```text
//! u32 user_data[32]   at   0   a stage's `s[n]` in its user range is `user_data[n]`
//! u64 table_base[32]  at 128   per user SGPR the layout marks as a table: the full address
//! u64 view_table      at 384   device address of the view table
//! u32 table_reach[32] at 392   per table: the bytes imported from `table_base[n]` on (a slot
//!                              past them was never written: the shader reads it as no view)
//! u32 user_high[30]   at 520   user dwords 32..62: a compute program reads its parameters
//!                              past the 16 user SGPRs from memory, up to user dword 46 in
//!                              the first title (`spill_loads`, `shader/spirv/emit/resource.rs`)
//! u64 ranges[8][2]   at 640   the imported extent of each root descriptor's pointer, as
//!                              `[lo, hi)` device addresses (unused entries 0): the shader
//!                              bounds a buffer built from a bare address to what is imported
//! ```
//!
//! A row of the layout (`first dword` = SGPR n, `user sgprs` = count, `slot` = root parameter)
//! is filled by its root type: 0 constants (the values from `table offset` on), 1 root
//! descriptor (the translated address, two dwords), 3 table (the low 32 bits of the
//! translated handle in `user_data[n]`, the full address in `table_base[n]`), 5 and 6 the
//! resource and sampler heaps (their start, as a table: **[unverified]**, no blob with a heap
//! row has run), 4 static samplers (nothing). Rows of both stages are merged (one root
//! signature). A constant or root descriptor the title never set reads as 0; a table or heap
//! never set fails the draw (`FillError::Memory`: a shader would read at address 0).

use crate::d3d12::command::Command;
use crate::d3d12::descriptor::DescriptorHeapData;
use crate::shader::native::RootLayout;
use crate::xobj::XObject;
use std::collections::BTreeMap;
use std::ffi::c_void;

pub const USER_DWORDS: usize = 32;
const TABLE_BASE: usize = 4 * USER_DWORDS;
const VIEW_TABLE: usize = TABLE_BASE + 8 * USER_DWORDS;
const TABLE_REACH: usize = VIEW_TABLE + 8;
/// The user dwords from `USER_DWORDS` on, after the reaches and up to the stride.
const USER_HIGH: usize = TABLE_REACH + 4 * USER_DWORDS;
/// Every user dword a layout row may name (tables only the first `USER_DWORDS`).
pub const ALL_USER_DWORDS: usize = USER_DWORDS + 30;
/// Where the imported extents of the root descriptors start.
const RANGES: usize = USER_HIGH + 4 * (ALL_USER_DWORDS - USER_DWORDS);
/// How many extents the block holds (more distinct root descriptors go unbounded).
pub const RANGE_COUNT: usize = 8;
/// Size of the block.
pub const BLOCK: usize = RANGES + 16 * RANGE_COUNT;
/// Distance between two blocks in the arena (the push constant is any address; this keeps
/// each block on its own cache lines).
pub const STRIDE: usize = 768;

/// The byte offset of user dword `n` in the block.
pub const fn user_offset(n: usize) -> usize {
    if n < USER_DWORDS {
        4 * n
    } else {
        USER_HIGH + 4 * (n - USER_DWORDS)
    }
}

/// The root arguments a list set on its graphics root signature, or (`RootArgs::compute`) on
/// its compute one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RootArgs {
    /// Folds the commands of the compute root signature in (chunk 10c).
    compute: bool,
    pub(super) constants: BTreeMap<u32, Vec<u32>>,
    pub(super) tables: BTreeMap<u32, u64>,
    pub(super) views: BTreeMap<u32, u64>,
    /// Start addresses of the bound resource and sampler heaps.
    resource_heap: u64,
    sampler_heap: u64,
}

impl RootArgs {
    /// The arguments of the compute root signature.
    pub fn compute() -> Self {
        RootArgs {
            compute: true,
            ..Default::default()
        }
    }

    /// Folds a state command in; false when `c` is none of ours.
    pub fn apply(&mut self, c: &Command) -> bool {
        match c {
            Command::RootSignature { compute, .. } if *compute == self.compute => {
                // a new root signature drops the arguments (the heaps stay bound)
                let (r, s) = (self.resource_heap, self.sampler_heap);
                *self = RootArgs {
                    compute: self.compute,
                    ..Default::default()
                };
                (self.resource_heap, self.sampler_heap) = (r, s);
            }
            Command::RootTable {
                compute,
                slot,
                handle,
            } if *compute == self.compute => {
                self.tables.insert(*slot, *handle);
            }
            Command::RootConstants {
                compute,
                slot,
                offset,
                values,
            } if *compute == self.compute => {
                let v = self.constants.entry(*slot).or_default();
                let end = *offset as usize + values.len();
                if v.len() < end {
                    v.resize(end, 0);
                }
                v[*offset as usize..end].copy_from_slice(values);
            }
            Command::RootView {
                compute,
                slot,
                address,
                ..
            } if *compute == self.compute => {
                self.views.insert(*slot, *address);
            }
            Command::Heaps(heaps) => {
                (self.resource_heap, self.sampler_heap) = (0, 0);
                for &h in heaps {
                    // SAFETY: a heap object the list recorded; its data outlives the list.
                    let d = unsafe { XObject::<DescriptorHeapData>::data(h as *mut c_void) };
                    match d.desc.kind {
                        0 => self.resource_heap = d.start,
                        1 => self.sampler_heap = d.start,
                        _ => {}
                    }
                }
            }
            Command::RootSignature { .. }
            | Command::RootTable { .. }
            | Command::RootConstants { .. }
            | Command::RootView { .. } => {}
            _ => return false,
        }
        true
    }
}

/// Why a root block cannot be built.
#[derive(Debug, PartialEq, Eq)]
pub enum FillError {
    /// An address is not GPU memory.
    Memory(String),
    /// The layout rows are inconsistent: they overflow the block or give one user SGPR two
    /// meanings (the stages of a pipeline share one block).
    Layout(String),
}

#[cfg(test)]
thread_local! {
    /// Test fixtures compiled from GLSL read the root block's address as a plain 64-bit pointer.
    pub static FULL_ROOT_ADDRESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The high dword of a root descriptor's address as the title sees it: bits 63:48 stay clear
/// (the title ORs a stride into the high word to build a V# from the address, and RADV device
/// addresses are `0xffff8...`), and the shader sign-extends bit 47 where it uses the address.
fn root_high_word(address: u64) -> u32 {
    #[cfg(test)]
    if FULL_ROOT_ADDRESS.get() {
        return (address >> 32) as u32;
    }
    ((address >> 32) & 0xffff) as u32
}

/// The root block for `rows`, or why it cannot be built. `translate` maps a title address to a
/// device address (None: it is not memory we can import).
pub fn fill(
    rows: &[RootLayout],
    args: &RootArgs,
    view_table: u64,
    translate: &mut dyn FnMut(u64) -> Option<(u64, u64)>,
) -> Result<[u8; BLOCK], FillError> {
    let mut b = [0u8; BLOCK];
    // what each user dword was given: (root type, slot)
    let mut owner = [None; ALL_USER_DWORDS];
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let user = |b: &mut [u8; BLOCK], n: usize, v: u32| {
        let at = user_offset(n);
        b[at..at + 4].copy_from_slice(&v.to_le_bytes())
    };
    let mut tr = |a: u64, what: &str| -> Result<(u64, u64), FillError> {
        if a == 0 {
            return Ok((0, 0));
        }
        translate(a).ok_or_else(|| FillError::Memory(format!("{what} at {a:#x} is not GPU memory")))
    };
    for r in rows {
        let (n, count) = (usize::from(r.first_user_dword), r.user_sgprs as usize);
        let reach = if matches!(r.root_type, 3 | 5 | 6) {
            USER_DWORDS
        } else {
            ALL_USER_DWORDS
        };
        if n + count > reach {
            return Err(FillError::Layout(format!(
                "user SGPRs {n}..{} past the root block",
                n + count
            )));
        }
        let slot = u32::from(r.root_slot);
        if matches!(r.root_type, 0 | 1 | 3 | 5 | 6) {
            let mine = (r.root_type, slot);
            for (k, o) in owner.iter_mut().enumerate().skip(n).take(count.max(1)) {
                if o.is_some_and(|o| o != mine) {
                    return Err(FillError::Layout(format!(
                        "user SGPR {k} is root parameter {slot} (type {}) in one stage and \
                         something else in the other",
                        r.root_type
                    )));
                }
                *o = Some(mine);
            }
        }
        match r.root_type {
            0 => {
                let v = args.constants.get(&slot);
                for k in 0..count {
                    let x = v
                        .and_then(|v| v.get(r.table_offset as usize + k))
                        .copied()
                        .unwrap_or(0);
                    user(&mut b, n + k, x);
                }
            }
            1 => {
                let (a, reach) = tr(
                    args.views.get(&slot).copied().unwrap_or(0),
                    "a root descriptor",
                )?;
                let end = a.saturating_add(reach);
                if reach > 0 && !ranges.contains(&(a, end)) && ranges.len() < RANGE_COUNT {
                    ranges.push((a, end));
                }
                user(&mut b, n, a as u32);
                if count > 1 {
                    user(&mut b, n + 1, root_high_word(a));
                }
            }
            3 | 5 | 6 => {
                let (from, what) = match r.root_type {
                    3 => (
                        args.tables.get(&slot).copied().unwrap_or(0),
                        "a descriptor table",
                    ),
                    5 => (args.resource_heap, "the resource heap"),
                    _ => (args.sampler_heap, "the sampler heap"),
                };
                // a shader reads through the table: an unset one would be a read at address 0
                if from == 0 {
                    return Err(FillError::Memory(format!("{what} is not set")));
                }
                let (a, reach) = tr(from, what)?;
                user(&mut b, n, a as u32);
                b[TABLE_BASE + 8 * n..TABLE_BASE + 8 * n + 8].copy_from_slice(&a.to_le_bytes());
                let reach = u32::try_from(reach).unwrap_or(u32::MAX);
                b[TABLE_REACH + 4 * n..TABLE_REACH + 4 * n + 4]
                    .copy_from_slice(&reach.to_le_bytes());
            }
            _ => {}
        }
    }
    for (i, (lo, hi)) in ranges.iter().enumerate() {
        b[RANGES + 16 * i..RANGES + 16 * i + 8].copy_from_slice(&lo.to_le_bytes());
        b[RANGES + 16 * i + 8..RANGES + 16 * i + 16].copy_from_slice(&hi.to_le_bytes());
    }
    b[VIEW_TABLE..VIEW_TABLE + 8].copy_from_slice(&view_table.to_le_bytes());
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12::command::RootView;

    fn row(root_type: u32, table_offset: u32, count: u32, first: u8, slot: u8) -> RootLayout {
        RootLayout {
            root_type,
            table_offset,
            user_sgprs: count,
            base_register: 0,
            first_user_dword: first,
            root_slot: slot,
        }
    }

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    fn u64_at(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    #[test]
    fn a_root_descriptor_address_keeps_only_48_bits() {
        let mut args = RootArgs::default();
        assert!(args.apply(&Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Srv,
            address: 0x1_0000_1000,
        }));
        // RADV device addresses live in the upper half: 0xffff_8000_...
        let mut tr = |_| Some((0xffff_8123_4567_9000u64, 0x40));
        let b = fill(&[row(1, 0, 2, 8, 0)], &args, 0, &mut tr).unwrap();
        assert_eq!(u32_at(&b, 4 * 8), 0x4567_9000);
        // the title ORs a stride at bit 16 of the high word: it must read as 1, not 0x3fff
        let hi = u32_at(&b, 4 * 9);
        assert_eq!(hi, 0x8123);
        assert_eq!((hi | 0x10000) >> 16 & 0x3fff, 1);
    }

    #[test]
    fn constants_descriptors_and_tables_fill_their_dwords() {
        let mut args = RootArgs::default();
        let cmds = [
            Command::RootConstants {
                compute: false,
                slot: 1,
                offset: 2,
                values: vec![7, 8],
            },
            Command::RootConstants {
                compute: false,
                slot: 1,
                offset: 0,
                values: vec![5],
            },
            Command::RootView {
                compute: false,
                slot: 0,
                view: RootView::Srv,
                address: 0x1_0000_1000,
            },
            Command::RootTable {
                compute: false,
                slot: 2,
                handle: 0x2_0000_0040,
            },
            // compute arguments are another state
            Command::RootTable {
                compute: true,
                slot: 2,
                handle: 0x9,
            },
        ];
        for c in &cmds[..4] {
            assert!(args.apply(c));
        }
        assert!(!args.apply(&Command::Topology(4)));
        let rows = [
            row(1, 0, 2, 8, 0),
            row(0, 1, 3, 10, 1), // constants 1..4 (4 is unset)
            row(3, 0, 1, 14, 2),
            row(3, 8, 1, 14, 2), // another row of the same SGPR: same values
            row(4, 0, 0, 0, 3),
        ];
        // device = host + 0x100, 0x40 bytes imported from there on
        let mut tr = |a: u64| Some((a + 0x100, 0x40));
        let b = fill(&rows, &args, 0xabc0, &mut tr).unwrap();
        assert_eq!((u32_at(&b, 4 * 8), u32_at(&b, 4 * 9)), (0x1000 + 0x100, 1));
        assert_eq!(
            [10, 11, 12].map(|k| u32_at(&b, 4 * k)),
            [0, 7, 8],
            "constants 1, 2, 3: constant 1 was never set"
        );
        assert_eq!(u32_at(&b, 4 * 14), 0x40 + 0x100);
        assert_eq!(u64_at(&b, 128 + 8 * 14), 0x2_0000_0140);
        assert_eq!(u64_at(&b, 384), 0xabc0);
        assert_eq!(u32_at(&b, 392 + 4 * 14), 0x40);
        assert_eq!(u32_at(&b, 392 + 4 * 8), 0, "a root descriptor has no reach");
        assert_eq!((BLOCK, ALL_USER_DWORDS), (768, 62));
        // the root descriptor's imported extent, once (the two table rows add none)
        assert_eq!(
            (u64_at(&b, RANGES), u64_at(&b, RANGES + 8)),
            (0x1_0000_1100, 0x1_0000_1140)
        );
        assert_eq!(u64_at(&b, RANGES + 16), 0);
        const { assert!(STRIDE >= BLOCK && STRIDE.is_multiple_of(64)) };
        // a new root signature forgets the arguments
        args.apply(&Command::RootSignature {
            compute: false,
            signature: 1,
        });
        // (the descriptor and the constants read as 0, but a table that is not set fails)
        let Err(FillError::Memory(e)) = fill(&rows, &args, 0, &mut tr) else {
            panic!()
        };
        assert!(e.contains("not set"), "{e}");
        let b = fill(&rows[..2], &args, 0, &mut tr).unwrap();
        assert_eq!(u32_at(&b, 4 * 8), 0);
    }

    #[test]
    fn user_dwords_past_32_follow_the_reaches() {
        let mut args = RootArgs::compute();
        assert!(args.apply(&Command::RootConstants {
            compute: true,
            slot: 2,
            offset: 0,
            values: vec![1, 2, 3, 4],
        }));
        let b = fill(&[row(0, 0, 4, 30, 2)], &args, 0, &mut |_| None).unwrap();
        assert_eq!([u32_at(&b, 120), u32_at(&b, 124)], [1, 2]);
        assert_eq!([u32_at(&b, 520), u32_at(&b, 524)], [3, 4]);
        assert_eq!(user_offset(33), 524);
    }

    #[test]
    fn an_address_that_does_not_translate_fails_the_block() {
        let mut args = RootArgs::default();
        args.apply(&Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Cbv,
            address: 0x5000,
        });
        let Err(FillError::Memory(e)) = fill(&[row(1, 0, 2, 8, 0)], &args, 0, &mut |_| None) else {
            panic!()
        };
        assert!(e.contains("0x5000"), "{e}");
        let Err(FillError::Layout(e)) = fill(&[row(0, 0, 4, 60, 0)], &args, 0, &mut |_| None)
        else {
            panic!()
        };
        assert!(e.contains("past the root block"), "{e}");
        // constants reach user dword 62, tables only 32
        let b = fill(&[row(0, 0, 4, 30, 0)], &args, 0, &mut |_| None).unwrap();
        assert_eq!(u32_at(&b, 520 + 4), 0);
        let Err(FillError::Layout(e)) = fill(&[row(3, 0, 1, 32, 0)], &args, 0, &mut |_| None)
        else {
            panic!()
        };
        assert!(e.contains("past the root block"), "{e}");
        // two meanings for one user SGPR
        let both = [row(1, 0, 2, 8, 0), row(0, 0, 4, 8, 1)];
        let Err(FillError::Layout(e)) = fill(&both, &args, 0, &mut |a| Some((a, 1))) else {
            panic!()
        };
        assert!(e.contains("user SGPR 8"), "{e}");
    }
}
