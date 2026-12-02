//! Bit-exact tests of the numeric V# (a buffer descriptor read as numbers is rebuilt from its
//! view record) and of its joins. The module is run by a small interpreter of the SPIR-V
//! subset the stage emits, against a synthetic memory: the interpreter panics on a read of
//! memory the test did not map, so a wrong address fails instead of reading zero.
use super::*;
use std::collections::HashMap;

/// The tag the table entry carries in its first dword (`s_load` of a descriptor).
const TAG: u32 = 1_464_161_902;
const PUSH: u64 = 0x1_0000_0000;
const TABLE: u64 = 0x2_0000_0000;
const VIEWS: u64 = 0x3_0000_0000;

#[derive(Clone, Copy, Debug)]
enum Ptr {
    Cell(u32),
    Push,
    Root(u32, u32),
    Mem(u64),
    Out(u32),
    Input,
}

#[derive(Default)]
struct Vm {
    mem: HashMap<u64, u32>,
    /// `(member, index)` of the root block.
    root: HashMap<(u32, u32), u64>,
}

impl Vm {
    /// Runs the entry point; the four components exported to `gl_Position`.
    fn run(&self, words: &[u32]) -> [u32; 4] {
        let ins = insts(words);
        let mut width: HashMap<u32, u32> = HashMap::new();
        let mut val: HashMap<u32, u64> = HashMap::new();
        let mut ptr: HashMap<u32, Ptr> = HashMap::new();
        let mut storage: HashMap<u32, u32> = HashMap::new();
        let mut cells: HashMap<u32, u64> = HashMap::new();
        let mut body: Vec<&(u32, Vec<u32>)> = Vec::new();
        let mut in_fn = false;
        for i in &ins {
            let (op, o) = (i.0, &i.1);
            match op {
                20 => {
                    width.insert(o[0], 1);
                }
                21 => {
                    width.insert(o[0], o[1]);
                }
                22 => {
                    width.insert(o[0], o[1]);
                }
                41 => {
                    val.insert(o[1], 1);
                }
                42 => {
                    val.insert(o[1], 0);
                }
                43 => {
                    let lo = u64::from(o[2]);
                    let hi = if width[&o[0]] == 64 {
                        u64::from(o[3])
                    } else {
                        0
                    };
                    val.insert(o[1], lo | hi << 32);
                }
                54 => in_fn = true,
                56 => in_fn = false,
                59 => {
                    storage.insert(o[1], o[2]);
                    match o[2] {
                        6 | 7 => {
                            cells.insert(o[1], o.get(3).map_or(0, |c| val[c]));
                            ptr.insert(o[1], Ptr::Cell(o[1]));
                        }
                        9 => {
                            ptr.insert(o[1], Ptr::Push);
                        }
                        3 => {
                            ptr.insert(o[1], Ptr::Out(u32::MAX));
                        }
                        1 => {
                            ptr.insert(o[1], Ptr::Input);
                        }
                        c => panic!("storage class {c}"),
                    }
                }
                _ if in_fn => body.push(i),
                _ => {}
            }
        }
        let mut labels = HashMap::new();
        for (k, i) in body.iter().enumerate() {
            if i.0 == 248 {
                labels.insert(i.1[0], k);
            }
        }
        let mut out = [0u32; 4];
        let (mut pc, mut prev, mut here) = (0usize, 0u32, 0u32);
        let mut steps = 0;
        loop {
            steps += 1;
            assert!(steps < 100_000, "the program does not end");
            let (op, o) = (body[pc].0, &body[pc].1);
            pc += 1;
            let w = |t: u32| -> u64 {
                match width[&t] {
                    64 => u64::MAX,
                    n => (1u64 << n) - 1,
                }
            };
            let bin = |f: &dyn Fn(u64, u64) -> u64, val: &mut HashMap<u32, u64>| {
                let r = f(val[&o[2]], val[&o[3]]) & w(o[0]);
                val.insert(o[1], r);
            };
            match op {
                // OpFunction's block parameters and the debug-only ops carry no value
                248 => {
                    prev = here;
                    here = o[0];
                }
                247 | 246 => {}
                249 => {
                    pc = labels[&o[0]];
                }
                250 => {
                    pc = labels[&if val[&o[0]] != 0 { o[1] } else { o[2] }];
                }
                253 => return out,
                245 => {
                    let v = o[2..]
                        .chunks(2)
                        .find(|p| p[1] == prev)
                        .unwrap_or_else(|| panic!("a phi without its predecessor"))[0];
                    val.insert(o[1], val[&v]);
                }
                65 => {
                    let idx: Vec<u32> = o[3..].iter().map(|k| val[k] as u32).collect();
                    let p = match ptr[&o[2]] {
                        Ptr::Push => Ptr::Push,
                        Ptr::Out(_) => Ptr::Out(idx[0]),
                        Ptr::Mem(_) | Ptr::Root(..) => Ptr::Root(idx[0], *idx.get(1).unwrap_or(&0)),
                        p => panic!("access chain on {p:?}"),
                    };
                    ptr.insert(o[1], p);
                }
                120 => {
                    let a = val[&o[2]];
                    ptr.insert(
                        o[1],
                        if a == PUSH {
                            Ptr::Root(u32::MAX, 0)
                        } else {
                            Ptr::Mem(a)
                        },
                    );
                }
                61 => {
                    let v = match ptr[&o[2]] {
                        Ptr::Cell(c) => cells[&c],
                        Ptr::Push => PUSH,
                        Ptr::Input => 0,
                        Ptr::Root(m, k) => *self
                            .root
                            .get(&(m, k))
                            .unwrap_or_else(|| panic!("root member {m}[{k}] not set")),
                        Ptr::Mem(a) => u64::from(
                            *self
                                .mem
                                .get(&a)
                                .unwrap_or_else(|| panic!("read of unmapped memory {a:#x}")),
                        ),
                        p => panic!("load of {p:?}"),
                    };
                    val.insert(o[1], v & w(o[0]));
                }
                62 => match ptr[&o[0]] {
                    Ptr::Cell(c) => {
                        cells.insert(c, val[&o[1]]);
                    }
                    Ptr::Out(k) => out[k as usize] = val[&o[1]] as u32,
                    p => panic!("store to {p:?}"),
                },
                124 | 113 | 114 => {
                    let v = val[&o[2]] & w(o[0]);
                    val.insert(o[1], v);
                }
                128 => bin(&|a, b| a.wrapping_add(b), &mut val),
                130 => bin(&|a, b| a.wrapping_sub(b), &mut val),
                132 => bin(&|a, b| a.wrapping_mul(b), &mut val),
                134 => bin(&|a, b| a / b, &mut val),
                166 => bin(&|a, b| u64::from(a != 0 || b != 0), &mut val),
                167 => bin(&|a, b| u64::from(a != 0 && b != 0), &mut val),
                168 => {
                    let v = u64::from(val[&o[2]] == 0);
                    val.insert(o[1], v);
                }
                169 => {
                    let v = if val[&o[2]] != 0 {
                        val[&o[3]]
                    } else {
                        val[&o[4]]
                    };
                    val.insert(o[1], v);
                }
                170 => bin(&|a, b| u64::from(a == b), &mut val),
                171 => bin(&|a, b| u64::from(a != b), &mut val),
                172 => bin(&|a, b| u64::from(a > b), &mut val),
                174 => bin(&|a, b| u64::from(a >= b), &mut val),
                176 => bin(&|a, b| u64::from(a < b), &mut val),
                178 => bin(&|a, b| u64::from(a <= b), &mut val),
                194 => bin(&|a, b| a >> b, &mut val),
                195 => {
                    let n = width[&o[0]];
                    let sign_extended = ((val[&o[2]] << (64 - n)) as i64) >> (64 - n);
                    let v = (sign_extended >> val[&o[3]]) as u64 & w(o[0]);
                    val.insert(o[1], v);
                }
                196 => bin(&|a, b| a << b, &mut val),
                197 => bin(&|a, b| a | b, &mut val),
                198 => bin(&|a, b| a ^ b, &mut val),
                199 => bin(&|a, b| a & b, &mut val),
                200 => {
                    let v = !val[&o[2]] & w(o[0]);
                    val.insert(o[1], v);
                }
                op => panic!("the interpreter has no OpCode {op}"),
            }
        }
    }
}

/// A buffer view record (32 bytes at `VIEWS + index * 32`).
#[derive(Clone)]
struct Record {
    kind: u32,
    format: u32,
    lo: u32,
    hi: u32,
    size: u32,
    stride: u32,
    selectors: u32,
}

impl Record {
    fn buffer(lo: u32, hi: u32, size: u32, stride: u32) -> Record {
        Record {
            kind: 1,
            format: 0,
            lo,
            hi,
            size,
            stride,
            selectors: 0,
        }
    }
}

/// A machine whose table entry at slot offset `entry` holds registry index `index`.
fn machine(s8: u32, entries: &[(u64, u32)], records: &[(u32, Record)]) -> Vm {
    let mut vm = Vm::default();
    vm.root.insert((0, 8), u64::from(s8));
    vm.root.insert((1, 8), TABLE);
    vm.root.insert((2, 0), VIEWS);
    vm.root.insert((3, 8), 0x100);
    for &(at, index) in entries {
        vm.mem.insert(TABLE + at, TAG);
        vm.mem.insert(TABLE + at + 4, index);
    }
    for (index, r) in records {
        let at = VIEWS + u64::from(*index) * 32;
        for (o, v) in [
            (0, r.kind),
            (4, r.format),
            (8, r.lo),
            (12, r.hi),
            (16, r.size),
            (20, r.stride),
            (28, r.selectors),
        ] {
            vm.mem.insert(at + o, v);
        }
        // the dword a `s_buffer_load` at offset 0x10 of a buffer view reads
        // (from the record's address, or from the V# built from its words: 48 bits)
        // (a 48-bit base with bit 47 set is sign-extended, as RADV hands out such addresses)
        let built = u64::from(r.lo) | u64::from(r.hi & 0xffff) << 32;
        let extended = (((built << 16) as i64) >> 16) as u64;
        for base in [(u64::from(r.hi) << 32) | u64::from(r.lo), built, extended] {
            vm.mem.insert(base.wrapping_add(0x10), 0);
        }
    }
    vm
}

fn translate_words(lines: &[&str]) -> Vec<u32> {
    translate_full(&vs_with(lines, one_table), None).words
}

#[test]
fn the_numeric_v_sharp_words_are_the_console_words_of_the_record() {
    let words: Vec<Vec<u32>> = [
        "s_mov_b32 s10, s0",
        "s_mov_b32 s10, s1",
        "s_mov_b32 s10, s2",
        "s_mov_b32 s10, s3",
    ]
    .iter()
    .map(|read| {
        translate_words(&[
            "s_mov_b32 s9, 0",
            "s_load_dwordx4 s[0:3], s[8:9], 0x0",
            "s_buffer_load_dword s4, s[0:3], 0x10",
            read,
            "v_mov_b32 v4, s10",
            "exp pos0, v4, v4, v4, v4 done",
        ])
    })
    .collect();
    let mut records = vec![
        // raw view: stride 0, num_records is the byte size
        (
            3,
            Record {
                format: 0x0107_f000 | 0xfff,
                selectors: 0x0000_0a53,
                ..Record::buffer(0x1234_5678, 0x0000_00ab, 0x2000, 0)
            },
        ),
        // structured views: the size in elements of the stride, rounded up
        (4, Record::buffer(0x10, 0, 0x100, 16)),
        (5, Record::buffer(0x20, 0, 100, 12)),
        // the whole range of the buffer: unbounded
        (6, Record::buffer(0x30, 0, u32::MAX, 16)),
        // bits above the 16 of the base's high half and above the 14 of the stride are not the V#'s
        (
            7,
            Record {
                format: 0xffff_ffff,
                selectors: 0xffff_ffff,
                ..Record::buffer(0xffff_ffff, 0xabcd_1234, 0xffff, 0xc010)
            },
        ),
        // stride of the maximum 14 bits
        (8, Record::buffer(0, 0xffff, 0x7fff_ffff, 0x3fff)),
        // a view of another kind is a buffer of no bytes
        (
            9,
            Record {
                kind: 2,
                ..Record::buffer(0xdead_beef, 0xffff, 0x100, 16)
            },
        ),
    ];
    records.push((10, Record::buffer(0, 0, 0, 16)));
    let expect = |r: &Record| -> [u32; 4] {
        if r.kind != 1 {
            return [0; 4];
        }
        let rows = if r.stride == 0 {
            r.size
        } else if r.size == u32::MAX {
            u32::MAX
        } else {
            (u64::from(r.size).div_ceil(u64::from(r.stride))) as u32
        };
        [
            r.lo,
            (r.hi & 0xffff) | ((r.stride & 0x3fff) << 16),
            rows,
            (r.selectors & 0xfff) | (r.format & 0x0107_f000),
        ]
    };
    for (index, r) in &records {
        let vm = machine(0, &[(0, *index)], &records);
        let want = expect(r);
        for (word, w) in words.iter().enumerate() {
            assert_eq!(
                vm.run(w)[0],
                want[word],
                "view {index}, word {word}: {want:08x?}"
            );
        }
    }
}

#[test]
fn two_loads_joined_by_a_phi_switch_together_or_not_at_all() {
    // A (s[0:3]) is read as numbers; B (s[4:7]) never is, but replaces A under a branch, and
    // the join is read as a buffer. Both loads must give the same representation: whichever
    // path runs, the buffer read goes to the address of the descriptor that reached it, and
    // the number read before the join is A's word.
    let words = translate_words(&[
        "s_mov_b32 s9, 0",
        "s_load_dwordx4 s[0:3], s[8:9], 0x0",
        "s_load_dwordx4 s[4:7], s[8:9], 0x10",
        "s_mov_b32 s10, s1",
        "s_cmp_eq_u32 s8, s9",
        "s_cbranch_scc0 4",
        "s_mov_b32 s0, s4",
        "s_mov_b32 s1, s5",
        "s_mov_b32 s2, s6",
        "s_mov_b32 s3, s7",
        "s_buffer_load_dword s12, s[0:3], 0x10",
        "v_mov_b32 v4, s12",
        "v_mov_b32 v5, s10",
        "exp pos0, v4, v5, v4, v5 done",
    ]);
    let a = Record::buffer(0x1000, 0x0001, 0x400, 16);
    let b = Record::buffer(0x5000, 0x0002, 0x400, 16);
    for (s8, base, hi) in [(0u32, 0x5000u64, 2u64), (1, 0x1000, 1)] {
        let mut vm = machine(s8, &[(0, 1), (0x10, 2)], &[(1, a.clone()), (2, b.clone())]);
        let addr = (hi << 32) | base;
        vm.mem.insert(addr + 0x10, 0xfeed_0000 | s8);
        let out = vm.run(&words);
        assert_eq!(out[0], 0xfeed_0000 | s8, "s8 = {s8}: the buffer read");
        assert_eq!(
            out[1],
            0x0001 | (16 << 16),
            "s8 = {s8}: A's word 1 as a number"
        );
    }
}

#[test]
fn the_numeric_t_sharp_words_one_to_four_are_the_words_of_the_record() {
    // the bits of each word the view record rebuilds (`numeric_fields`)
    let masks = [0xc000_0000u32, 0x3fff_ffff, 0xf00f_f000, 0xffff_1fff];
    let words: Vec<Vec<u32>> = masks
        .iter()
        .enumerate()
        .map(|(k, mask)| {
            let read = format!("s_and_b32 s10, s{}, 0x{mask:x}", k + 1);
            translate_words(&[
                "s_mov_b32 s9, 0",
                "s_load_dwordx8 s[0:7], s[8:9], 0x0",
                &read,
                "v_mov_b32 v4, s10",
                "exp pos0, v4, v4, v4, v4 done",
            ])
        })
        .collect();
    let texture = |kind, w: [u32; 4]| Record {
        kind,
        format: 28,
        lo: w[0],
        hi: w[1],
        size: w[2],
        stride: w[3],
        selectors: 0,
    };
    let records = [
        (
            1,
            texture(2, [0xc000_0000, 0x1234_5678, 0x9abc_f000, 0x0003_0005]),
        ),
        (2, texture(3, [1, 2, 3, 0x0001_0000])),
        (3, texture(2, [0xffff_ffff; 4])),
        // a buffer record is no texture: zeros, not its stride
        (4, Record::buffer(0x10, 0, 0x100, 16)),
        // neither is a record of another kind
        (5, texture(0, [9, 9, 9, 9])),
    ];
    for (index, r) in &records {
        let vm = machine(0, &[(0, *index)], &records);
        let is_texture = r.kind == 2 || r.kind == 3;
        let rec = [r.lo, r.hi, r.size, r.stride];
        for (k, w) in words.iter().enumerate() {
            let want = if is_texture { rec[k] & masks[k] } else { 0 };
            assert_eq!(vm.run(w)[0], want, "view {index}, word {}", k + 1);
        }
    }
}
