//! Synthetic programs assembled with llvm-mc -mcpu=gfx1030; no captured shaders.
use super::*;
use crate::shader::spirv::Host;
use spirv::{Capability, Decoration, GlslStd450Op as GL, Op};

const OFFSET: [&str; 14] = [
    "v_mov_b32_dpp v4, v0 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf",
    "v_mov_b32_dpp v6, v0 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v6, v6, v4",
    "v_mov_b32_dpp v7, v0 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v7, v7, v4",
    "v_fma_f32 v6, v6, 0.25, v0",
    "v_fma_f32 v4, v7, -0.5, v6",
    "v_mov_b32_dpp v5, v1 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf",
    "v_mov_b32_dpp v6, v1 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v6, v6, v5",
    "v_mov_b32_dpp v7, v1 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v7, v7, v5",
    "v_fma_f32 v6, v6, 0.25, v1",
    "v_fma_f32 v5, v7, -0.5, v6",
];
const PAIR: [&str; 3] = [
    "v_interp_p1_f32 v2, v4, attr0.x",
    "v_interp_p2_f32 v2, v5, attr0.x",
    "exp mrt0, v2, v2, v2, v2 done",
];

#[derive(Clone, Copy, Debug)]
pub(crate) enum DrawPath {
    Offset,
    Manual,
    Centroid,
    Sample,
}

/// Synthetic PS for real-device draws: interpolate both varying channels so the
/// readback checks both coordinate axes, with a constant blue/alpha sentinel.
pub(crate) fn draw_ps(path: DrawPath) -> Vec<u8> {
    let spi = match path {
        DrawPath::Offset => 0x20,
        DrawPath::Manual => 0x2,
        DrawPath::Centroid => 0x4,
        DrawPath::Sample => 0x1,
    };
    let mut lines = vec!["s_mov_b32 m0, s8"];
    if matches!(path, DrawPath::Offset) {
        lines.extend(OFFSET);
    } else {
        lines.extend(["v_add_f32 v4, 0.25, v0", "v_mul_f32 v5, 0.5, v1"]);
    }
    lines.extend([
        "v_interp_p1_f32 v8, v4, attr0.x",
        "v_interp_p2_f32 v8, v5, attr0.x",
        "v_interp_p1_f32 v9, v4, attr0.y",
        "v_interp_p2_f32 v9, v5, attr0.y",
        "v_mov_b32 v10, 1.0",
        "exp mrt0, v8, v9, v10, v10 done",
    ]);
    let bytes = blob_bytes(
        false,
        &prog(&lines),
        sigs(),
        sig(&[("SV_Target", 0, 64, 0, 0xf)]),
        |p, e| {
            // This PS has no root arguments; do not inherit the fixture's SRV
            // layout, which would conflict with the VS root descriptor.
            put32(p, PS_AT + 0x38, 0);
            put32(p, PS_AT + 0x3c, 0);
            p[e + 0x24..e + 0x2c].copy_from_slice(&[6, 1, 0xf, 0, 0, 0, 1, 0]);
            put32(p, e + 0x124, 1);
            put32(p, e + 0x134, spi);
            put32(p, e + 0x14c, u32::MAX);
        },
    );
    // Keep the device tests tied to the intended translator path. A fallback to
    // ordinary interpolation must not make an otherwise plausible image pass.
    let ps = parse(&bytes).unwrap();
    let vs = parse(&draw_vs_pulling_with_outputs()).unwrap();
    let link = io::link(&vs, &ps);
    let w = on(&ps, Some(&link), true).unwrap();
    assert_eq!(
        ext(&w, GL::InterpolateAtOffset),
        if matches!(path, DrawPath::Offset) {
            2
        } else {
            0
        }
    );
    assert_eq!(
        count(&w, Decoration::PerVertexKHR as u32, &[]),
        usize::from(!matches!(path, DrawPath::Offset))
    );
    for (mode, wanted) in [
        (Decoration::Centroid, matches!(path, DrawPath::Centroid)),
        (Decoration::Sample, matches!(path, DrawPath::Sample)),
    ] {
        assert_eq!(count(&w, mode as u32, &[]), usize::from(wanted));
    }
    bytes
}

#[test]
fn bary_device_shaders_select_the_expected_translation_paths() {
    for path in [
        DrawPath::Offset,
        DrawPath::Manual,
        DrawPath::Centroid,
        DrawPath::Sample,
    ] {
        draw_ps(path);
    }
}

fn pixel(spi: u32, lines: &[&str]) -> ParsedShader {
    pixel_attr(spi, lines, 0, |_| {})
}

fn pixel_attr(spi: u32, lines: &[&str], flags: u8, tweak: impl FnOnce(&mut [u8])) -> ParsedShader {
    let mut setup = vec!["s_mov_b32 m0, s10"];
    setup.extend_from_slice(lines);
    ps_blob_attr0(spi, &setup, flags, tweak)
}

fn host(bary: bool) -> Host {
    Host {
        fragment_barycentric: bary,
        ..Host::default()
    }
}

fn on(ps: &ParsedShader, link: Option<&Link>, bary: bool) -> Result<Vec<u32>, io::StageError> {
    io::translate_stage_on(ps, &[], link, 64, host(bary)).map(|t| {
        validate(&t.words);
        t.words
    })
}

fn ext(w: &[u32], op: GL) -> usize {
    insts(w)
        .iter()
        .filter(|(o, args)| *o == Op::ExtInst as u32 && args[3] == op as u32)
        .count()
}

fn capability(w: &[u32], c: Capability) -> bool {
    insts(w)
        .iter()
        .any(|(op, args)| *op == Op::Capability as u32 && args == &[c as u32])
}

fn missing(ps: &ParsedShader) {
    let result = on(ps, None, false);
    assert!(
        matches!(&result, Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
        if u.op == "computed interpolation requires fragmentShaderBarycentric (VK_KHR_fragment_shader_barycentric)"),
        "{result:?}"
    );
}

fn ordinary(ps: &ParsedShader) -> Vec<u32> {
    let w = on(ps, None, false).unwrap();
    assert_eq!(w, on(ps, None, true).unwrap());
    assert!(!capability(&w, Capability::FragmentBarycentricKHR));
    assert!(!insts(&w).iter().any(|(op, args)| {
        *op == Op::Extension as u32
            && args
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
                .starts_with(b"SPV_KHR_fragment_shader_barycentric\0")
    }));
    for builtin in [
        spirv::BuiltIn::BaryCoordKHR,
        spirv::BuiltIn::BaryCoordNoPerspKHR,
    ] {
        assert_eq!(count(&w, Decoration::BuiltIn as u32, &[builtin as u32]), 0);
    }
    w
}

/// FNV-1a of the complete little-endian SPIR-V from main (76d5fdf).
fn main_fingerprint(w: &[u32]) -> u64 {
    w.iter()
        .flat_map(|x| x.to_le_bytes())
        .fold(0xcbf29ce484222325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}

#[test]
fn bary_entry_register_can_be_overwritten_after_ordinary_interpolation() {
    let ps = pixel(
        2,
        &[
            "v_interp_p1_f32 v2, v0, attr0.x",
            "v_interp_p2_f32 v2, v1, attr0.x",
            "v_mov_b32 v0, 1.0",
            "exp mrt0, v2, v0, v0, v0 done",
        ],
    );
    let w = ordinary(&ps);
    assert_eq!(main_fingerprint(&w), 0xc1c1d81f0feee19e);
    let out = execute_half_stage(&w, &[(0, vec![0.25f32.to_bits(); 4])].into_iter().collect());
    assert_eq!(out[&0], [0.25f32, 1.0, 1.0, 1.0].map(f32::to_bits));
}

#[test]
fn bary_exec_restores_and_wqm_allow_full_destination_overwrites() {
    for prefix in [
        &["[w64] s_wqm_b64 exec, exec"][..],
        &[
            "[w64] s_and_saveexec_b64 s[2:3], 0",
            "[w64] s_mov_b64 exec, s[2:3]",
        ][..],
    ] {
        let mut lines = prefix.to_vec();
        lines.extend([
            "v_interp_p1_f32 v2, v0, attr0.x",
            "v_interp_p2_f32 v2, v1, attr0.x",
            "v_mov_b32 v0, 1.0",
            "exp mrt0, v2, v0, v0, v0 done",
        ]);
        ordinary(&pixel(2, &lines));
    }
}

#[test]
fn bary_full_exec_half_write_requires_observable_entry_bits() {
    let ps = pixel(
        2,
        &[
            "v_mov_b32 v2, 0.5",
            "v_cvt_f16_f32 v0, v2",
            "exp mrt0, v2, v0, v0, v0 done",
        ],
    );
    missing(&ps);
    let w = on(&ps, None, true).unwrap();
    assert!(capability(&w, Capability::FragmentBarycentricKHR));
    assert_eq!(
        count(
            &w,
            Decoration::BuiltIn as u32,
            &[spirv::BuiltIn::BaryCoordKHR as u32]
        ),
        1
    );
}

#[test]
fn bary_full_exec_odd_d16_load_keeps_entry_upper_half() {
    for load in [
        "buffer_load_format_d16_x v0, off, s[12:15], 0",
        "buffer_load_format_d16_xyz v[0:1], off, s[12:15], 0",
        "tbuffer_load_format_d16_x v0, off, s[12:15], 0 format:[BUF_FMT_8_8_8_8_UINT]",
    ] {
        let ps = pixel(
            2,
            &[
                "s_mov_b32 s12, 0",
                "s_mov_b32 s13, 0",
                "s_mov_b32 s14, -1",
                "s_mov_b32 s15, 0",
                "v_mov_b32 v2, 0.5",
                load,
                "exp mrt0, v2, v0, v0, v0 done",
            ],
        );
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        assert!(capability(&w, Capability::FragmentBarycentricKHR));
    }
}

#[test]
fn bary_full_exec_sdwa_preserve_keeps_entry_bits() {
    let ps = pixel(
        2,
        &[
            "v_mov_b32 v3, 1",
            "v_mov_b32 v2, 0.5",
            "v_mov_b32_sdwa v0, v3 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:DWORD",
            "exp mrt0, v2, v0, v0, v0 done",
        ],
    );
    missing(&ps);
    let w = on(&ps, None, true).unwrap();
    assert!(capability(&w, Capability::FragmentBarycentricKHR));
}

#[test]
fn bary_full_exec_indexed_sources_keep_implicit_entry_weights() {
    let ps = pixel(
        0x22,
        &[
            "s_mov_b32 s2, 0",
            "s_add_u32 s2, s2, 1",
            "s_mov_b32 m0, s2",
            "v_movrels_b32 v6, v2",
            "exp mrt0, v6, v6, v6, v6 done",
        ],
    );
    missing(&ps);
    let w = on(&ps, None, true).unwrap();
    let inputs = [(
        0x8000_0000 | spirv::BuiltIn::BaryCoordNoPerspKHR as u32,
        vec![0.5f32.to_bits(), 0.125f32.to_bits(), 0.375f32.to_bits()],
    )]
    .into_iter()
    .collect();
    assert_eq!(
        execute_half_stage(&w, &inputs)[&0],
        vec![0.375f32.to_bits(); 4]
    );
}

#[test]
fn bary_offsets_recover_exact_literals_without_optional_features() {
    for form in 0..3 {
        let mut lines = OFFSET.to_vec();
        if form == 1 {
            // Same affine expression, separately rounded multiplies and adds.
            lines.splice(
                12..14,
                [
                    "v_mul_f32 v6, 0.25, v6",
                    "v_add_f32 v6, v6, v1",
                    "v_mul_f32 v7, -0.5, v7",
                    "v_add_f32 v5, v7, v6",
                ],
            );
            lines.splice(
                5..7,
                [
                    "v_mul_f32 v6, 0.25, v6",
                    "v_add_f32 v6, v6, v0",
                    "v_mul_f32 v7, -0.5, v7",
                    "v_add_f32 v4, v7, v6",
                ],
            );
        }
        if form == 2 {
            lines.splice(
                12..14,
                [
                    "v_mov_b32 v5, v1",
                    "v_fmac_f32 v5, 0.25, v6",
                    "v_fmac_f32 v5, -0.5, v7",
                ],
            );
            lines.splice(
                5..7,
                [
                    "v_mov_b32 v4, v0",
                    "v_fmac_f32 v4, 0.25, v6",
                    "v_fmac_f32 v4, -0.5, v7",
                ],
            );
        }
        lines.extend(PAIR);
        let ps = pixel(0x20, &lines);
        let w = on(&ps, None, false).unwrap();
        assert_eq!(ext(&w, GL::InterpolateAtOffset), 1);
        assert!(capability(&w, Capability::InterpolationFunction));
        assert!(!capability(&w, Capability::FragmentBarycentricKHR));
        assert_eq!(count(&w, NO_PERSPECTIVE, &[]), 1);
        assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 0);
        let all = insts(&w);
        let query = all
            .iter()
            .find(|(op, o)| *op == 12 && o[3] == GL::InterpolateAtOffset as u32)
            .unwrap();
        let xy = all
            .iter()
            .find(|(op, o)| *op == 80 && o[1] == query.1[5])
            .unwrap();
        let literal = |id| {
            all.iter()
                .find(|(op, o)| *op == 43 && o[1] == id)
                .unwrap()
                .1[2]
        };
        assert_eq!(
            [literal(xy.1[2]), literal(xy.1[3])],
            [0.25f32.to_bits(), (-0.5f32).to_bits()]
        );
    }
}

#[test]
fn bary_perspective_offsets_mismatches_and_out_of_range_use_vertex_math() {
    for (spi, replacement) in [
        (2, OFFSET[13]),
        (0x20, "v_fma_f32 v5, v7, 0.25, v6"),
        (0x20, "v_fma_f32 v5, v7, 1.0, v6"),
    ] {
        let mut lines = OFFSET.to_vec();
        lines[13] = replacement;
        lines.extend(PAIR);
        let ps = pixel(spi, &lines);
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        assert_eq!(ext(&w, GL::InterpolateAtOffset), 0);
        assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
        assert_eq!(ext(&w, GL::Fma), 6); // four coordinate FMAs, p1 and p2
    }
}

#[test]
fn bary_general_coordinates_execute_both_passes_in_order() {
    for (compute_i, compute_j) in [(true, false), (false, true), (true, true)] {
        let mut lines = Vec::new();
        if compute_i {
            lines.push("v_add_f32 v4, 0.25, v0");
        }
        if compute_j {
            lines.push("v_mul_f32 v5, 0.5, v1");
        }
        lines.extend([
            if compute_i { PAIR[0] } else { PS_CODE[1] },
            if compute_j { PAIR[1] } else { PS_CODE[2] },
            PAIR[2],
        ]);
        let ps = pixel(2, &lines);
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        assert_eq!(ext(&w, GL::Fma), 2);
        assert_eq!(count(&w, Decoration::NoContraction as u32, &[]), 2);
        let inputs = [
            (
                0,
                vec![2.0f32.to_bits(); 4]
                    .into_iter()
                    .chain(vec![8.0f32.to_bits(); 4])
                    .chain(vec![(-4.0f32).to_bits(); 4])
                    .collect(),
            ),
            (
                0x8000_0000 | spirv::BuiltIn::BaryCoordKHR as u32,
                vec![0.2f32.to_bits(), 0.3f32.to_bits(), 0.5f32.to_bits()],
            ),
        ]
        .into_iter()
        .collect();
        let result = execute_half_stage(&w, &inputs);
        let i = if compute_i { 0.3f32 + 0.25 } else { 0.3 };
        let j = if compute_j { 0.5f32 * 0.5 } else { 0.5 };
        let expected = (-6.0f32).mul_add(j, 6.0f32.mul_add(i, 2.0));
        assert_eq!(result[&0], vec![expected.to_bits(); 4]);
    }
}

#[test]
fn bary_mixed_entry_phis_keep_weights_on_lanes_that_skip_the_write() {
    for flow in 0..3 {
        let explicit_branch = flow != 0;
        for overwrite_j in [false, true] {
            let mut lines = Vec::new();
            if flow == 2 {
                lines.extend(["s_mov_b32 s2, 0", "s_add_u32 s2, s2, 1"]);
            }
            lines.extend([
                "v_cmp_ne_u32 vcc_lo, 0, v4",
                "s_and_saveexec_b32 s0, vcc_lo",
            ]);
            if explicit_branch {
                lines.push("s_cbranch_execz 1");
            }
            lines.extend([
                if overwrite_j {
                    "v_mov_b32 v3, 0.5"
                } else {
                    "v_mov_b32 v2, 0.5"
                },
                "s_or_b32 exec_lo, exec_lo, s0",
            ]);
            if flow == 2 {
                lines.extend(["s_cmp_lt_u32 s2, 2", "s_cbranch_scc1 -8"]);
            }
            lines.extend([
                "v_interp_p1_f32 v4, v2, attr0.x",
                "v_interp_p2_f32 v4, v3, attr0.x",
                "exp mrt0, v4, v4, v4, v4 done",
            ]);
            // Perspective center in v0/v1, linear center in v2/v3, front face in v4.
            let ps = pixel_attr(0x1022, &lines, 0, |p| put32(p, PS_AT + 0x14, 0x20));
            // In the loop, the old destination is itself a mixed phi: no instruction
            // operand alone identifies the entry weight on the zero-write lanes.
            missing(&ps);
            let w = on(&ps, None, true).unwrap();
            assert_eq!(ext(&w, GL::Fma), 2);
            if explicit_branch {
                assert!(insts(&w)
                    .iter()
                    .any(|(op, _)| *op == Op::BranchConditional as u32));
            }
            for lane in 0..4 {
                let writes = lane % 2 == 0;
                let i = 0.125 * (lane + 1) as f32;
                let j = 0.0625 * (lane + 1) as f32;
                let inputs = [
                    (
                        0,
                        [2.0f32, 8.0, -4.0]
                            .into_iter()
                            .flat_map(|x| [x.to_bits(); 4])
                            .collect(),
                    ),
                    (
                        0x8000_0000 | spirv::BuiltIn::BaryCoordNoPerspKHR as u32,
                        vec![(1.0 - i - j).to_bits(), i.to_bits(), j.to_bits()],
                    ),
                    (
                        0x8000_0000 | spirv::BuiltIn::FrontFacing as u32,
                        vec![u32::from(writes)],
                    ),
                ]
                .into_iter()
                .collect();
                let out = execute_half_stage(&w, &inputs);
                let i = if writes && !overwrite_j { 0.5 } else { i };
                let j = if writes && overwrite_j { 0.5 } else { j };
                let expected = (-6.0f32).mul_add(j, 6.0f32.mul_add(i, 2.0));
                assert_eq!(out[&0], vec![expected.to_bits(); 4], "lane {lane}");
            }
        }
    }
}

#[test]
fn bary_phi_with_an_undefined_entry_coordinate_is_refused() {
    let ps = pixel_attr(
        0x1022,
        &[
            "v_cmp_ne_u32 vcc_lo, 0, v4",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_cbranch_execz 1",
            "v_mov_b32 v5, 0.5",
            "s_or_b32 exec_lo, exec_lo, s0",
            "v_interp_p1_f32 v4, v5, attr0.x",
            "v_interp_p2_f32 v4, v3, attr0.x",
            "exp mrt0, v4, v4, v4, v4 done",
        ],
        0,
        |p| put32(p, PS_AT + 0x14, 0x20),
    );
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
        if u.op == "computed interpolation depends on an undefined SSA value")
    );
}

#[test]
fn bary_coordinate_with_an_undefined_old_destination_only_is_translated() {
    // v6 is written under a branch, so after the join it is `phi(undef, 1.0)`; the second masked
    // write of v6 keeps that old value for its skipped lanes but the coordinate reads only the
    // value it computes: the undefined entry is not a data dependency.
    let ps = pixel_attr(
        0x1022,
        &[
            "v_cmp_ne_u32 vcc_lo, 0, v4",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_cbranch_execz 1",
            "v_mov_b32 v6, 1.0",
            "s_or_b32 exec_lo, exec_lo, s0",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_cbranch_execz 4",
            "v_cvt_f32_i32 v6, v4",
            "v_add_f32 v5, v6, v6",
            "v_interp_p1_f32 v4, v5, attr0.x",
            "v_interp_p2_f32 v4, v3, attr0.x",
            "s_or_b32 exec_lo, exec_lo, s0",
            "exp mrt0, v4, v4, v4, v4 done",
        ],
        0,
        |p| put32(p, PS_AT + 0x14, 0x20),
    );
    assert!(on(&ps, None, true).is_ok());
}

#[test]
fn bary_coordinate_computed_from_an_undefined_value_through_a_preserved_register_is_refused() {
    // X = v_add(v6, v6) reads the undefined-or-1.0 v6 as data; the next masked write of v6
    // preserves X for its skipped lanes, and the coordinate reads those lanes: real data
    // computed from an undefined value, not just a preserved old destination.
    let ps = pixel_attr(
        0x1022,
        &[
            "v_cmp_ne_u32 vcc_lo, 0, v4",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_cbranch_execz 1",
            "v_mov_b32 v6, 1.0",
            "s_or_b32 exec_lo, exec_lo, s0",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_cbranch_execz 1",
            "v_add_f32 v6, v6, v6",
            "s_or_b32 exec_lo, exec_lo, s0",
            "v_cmp_eq_u32 vcc_lo, 0, v4",
            "s_and_saveexec_b32 s0, vcc_lo",
            "v_cvt_f32_i32 v6, v4",
            "s_or_b32 exec_lo, exec_lo, s0",
            "v_add_f32 v5, v6, v6",
            "v_interp_p1_f32 v4, v5, attr0.x",
            "v_interp_p2_f32 v4, v3, attr0.x",
            "exp mrt0, v4, v4, v4, v4 done",
        ],
        0,
        |p| put32(p, PS_AT + 0x14, 0x20),
    );
    let r = on(&ps, None, true);
    assert!(
        matches!(&r, Err(io::StageError::Spirv(SpirvError::Unsupported(_)))),
        "{:?}",
        r.as_ref().map(|_| ())
    );
}

#[test]
fn bary_preserved_entry_weights_can_be_exported_without_interpolation() {
    for flow in 0..3 {
        let mut lines = Vec::new();
        if flow == 2 {
            lines.extend(["s_mov_b32 s2, 0", "s_add_u32 s2, s2, 1"]);
        }
        lines.extend([
            "v_cmp_ne_u32 vcc_lo, 0, v4",
            "s_and_saveexec_b32 s0, vcc_lo",
        ]);
        if flow != 0 {
            lines.push("s_cbranch_execz 1");
        }
        lines.extend(["v_mov_b32 v2, 0.5", "s_or_b32 exec_lo, exec_lo, s0"]);
        if flow == 2 {
            lines.extend(["s_cmp_lt_u32 s2, 2", "s_cbranch_scc1 -8"]);
        }
        lines.push(PAIR[2]);
        let ps = pixel_attr(0x1022, &lines, 0, |p| put32(p, PS_AT + 0x14, 0x20));
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 0);
        for writes in [false, true] {
            let inputs = [
                (
                    0x8000_0000 | spirv::BuiltIn::FrontFacing as u32,
                    vec![u32::from(writes)],
                ),
                (
                    0x8000_0000 | spirv::BuiltIn::BaryCoordNoPerspKHR as u32,
                    vec![0.5f32.to_bits(), 0.125f32.to_bits(), 0.375f32.to_bits()],
                ),
            ]
            .into_iter()
            .collect();
            let out = execute_half_stage(&w, &inputs);
            let expected: f32 = if writes { 0.5 } else { 0.125 };
            assert_eq!(
                out[&0],
                vec![expected.to_bits(); 4],
                "flow {flow}, writes {writes}"
            );
        }
    }
}

#[test]
fn bary_entry_register_can_be_reused_in_a_loop_after_ordinary_interpolation() {
    let ps = pixel_attr(
        0x1022,
        &[
            "v_interp_p1_f32 v4, v2, attr0.x",
            "v_interp_p2_f32 v4, v3, attr0.x",
            "s_mov_b32 s2, 0",
            "v_add_f32 v2, 1.0, v4",
            "s_add_u32 s2, s2, 1",
            "s_cmp_lt_u32 s2, 2",
            "s_cbranch_scc1 -4",
            PAIR[2],
        ],
        0,
        |p| put32(p, PS_AT + 0x14, 0x20),
    );
    let w = ordinary(&ps);
    assert_eq!(main_fingerprint(&w), 0x43a3aea205c47702);
    assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 0);
    for front in [false, true] {
        let inputs = [
            (0, vec![0.25f32.to_bits(); 4]),
            (
                0x8000_0000 | spirv::BuiltIn::FrontFacing as u32,
                vec![u32::from(front)],
            ),
        ]
        .into_iter()
        .collect();
        let out = execute_half_stage(&w, &inputs);
        assert_eq!(out[&0], vec![1.25f32.to_bits(); 4]);
    }
}

#[test]
fn bary_accumulators_read_the_original_entry_weight() {
    let ps = pixel(
        2,
        &["v_fmac_f32 v0, 0.5, v1", PS_CODE[1], PS_CODE[2], PAIR[2]],
    );
    missing(&ps);
    let w = on(&ps, None, true).unwrap();
    let inputs = [
        (
            0,
            [2.0f32, 8.0, -4.0]
                .into_iter()
                .flat_map(|x| [x.to_bits(); 4])
                .collect(),
        ),
        (
            0x8000_0000 | spirv::BuiltIn::BaryCoordKHR as u32,
            vec![0.2f32.to_bits(), 0.3f32.to_bits(), 0.5f32.to_bits()],
        ),
    ]
    .into_iter()
    .collect();
    let out = execute_half_stage(&w, &inputs);
    let i = 0.5f32.mul_add(0.5, 0.3);
    assert_eq!(
        out[&0],
        vec![(-6.0f32).mul_add(0.5, 6.0f32.mul_add(i, 2.0)).to_bits(); 4]
    );

    let ps = pixel(
        2,
        &[
            "v_fmac_f32 v4, 0.5, v1",
            "v_mov_b32 v5, v1",
            PAIR[0],
            PAIR[1],
            PAIR[2],
        ],
    );
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "computed interpolation has an undefined accumulator")
    );
}

#[test]
fn bary_observable_offset_coordinates_keep_the_original_arithmetic() {
    let mut lines = OFFSET.to_vec();
    lines.extend([PAIR[0], PAIR[1], "exp mrt0, v2, v3, v4, v5 done"]);
    // v3 is defined separately; the offset coordinates themselves are observable too.
    lines.insert(0, "v_mov_b32 v3, 0.5");
    let ps = pixel(0x20, &lines);
    missing(&ps);
    let w = on(&ps, None, true).unwrap();
    assert_eq!(ext(&w, GL::InterpolateAtOffset), 0);
    assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
}

#[test]
fn bary_half_partial_sums_use_the_explicit_addend_and_keep_the_other_half() {
    use super::super::super::alu::f32_to_f16_rte;
    for lv in [false, true] {
        for destination_high in [false, true] {
            let (vs, _) = half_pair(false, true, false, false);
            let p1 = if lv {
                "v_interp_p1lv_f16 v3, v4, attr0.x, v2"
            } else {
                "v_interp_p1ll_f16 v3, v4, attr0.x"
            };
            let lines = [
                "v_add_f32 v4, 0.25, v0",
                "v_mul_f32 v5, 0.5, v1",
                "v_mov_b32 v2, 0.5",
                p1,
                "v_interp_p2_f16 v3, v5, attr0.x, v3",
                "exp mrt0, v3, v3, v3, v3 done",
            ];
            let p2_at = CODE_AT
                + gfx10::ENTRY
                + 4
                + lines[..4].iter().map(|l| encoding(l).len()).sum::<usize>();
            let ps = pixel_attr(2, &lines, 0x18, |p| {
                p[PS_AT + STAGE + 0x24 + 5] = 2;
                if destination_high {
                    // Same destination selector as the existing gfx1013 half fixture.
                    p[p2_at + 1] |= 0x40;
                }
            });
            let link = io::link(&vs, &ps);
            let w = on(&ps, Some(&link), true).unwrap();
            let inputs = [
                (
                    0,
                    [2.0f32, 8.0, -4.0]
                        .into_iter()
                        .flat_map(|x| [x.to_bits(); 4])
                        .collect(),
                ),
                (
                    0x8000_0000 | spirv::BuiltIn::BaryCoordKHR as u32,
                    vec![0.2f32.to_bits(), 0.3f32.to_bits(), 0.5f32.to_bits()],
                ),
            ]
            .into_iter()
            .collect();
            let out = execute_half_stage(&w, &inputs);
            // 0.5f32's low half is zero: p1lv must use that supplied P0, not vertex 0.
            let partial = 6.0f32.mul_add(0.3f32 + 0.25, if lv { 0.0 } else { 2.0 });
            let half = f32_to_f16_rte((-6.0f32).mul_add(0.25, partial).to_bits());
            let expected = if destination_high {
                partial.to_bits() & 0xffff | half << 16
            } else {
                partial.to_bits() & 0xffff_0000 | half
            };
            assert_eq!(out[&0], vec![expected; 4]);
        }
    }
}

#[test]
fn bary_modes_load_decorated_inputs() {
    for spi in [0x1u32, 0x2, 0x4, 0x10, 0x20, 0x40, 0x42, 0x21, 0x14] {
        let mut lines = if spi.count_ones() == 1 {
            vec!["v_add_f32 v4, 0.25, v0", "v_mul_f32 v5, 0.5, v1"]
        } else {
            vec![
                "v_cndmask_b32_e64 v4, v0, v2, s8",
                "v_cndmask_b32_e64 v5, v1, v3, s8",
            ]
        };
        lines.extend(PAIR);
        let ps = pixel(spi, &lines);
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        let decos = decorations(&w);
        for (mask, builtin) in [
            (7, spirv::BuiltIn::BaryCoordKHR),
            (0x70, spirv::BuiltIn::BaryCoordNoPerspKHR),
        ] {
            let vars: Vec<_> = decos
                .iter()
                .filter(|(_, d, args)| *d == BUILT_IN && args == &[builtin as u32])
                .map(|(id, _, _)| *id)
                .collect();
            assert_eq!(vars.len(), usize::from(spi & mask != 0));
            for var in vars {
                for (mode, bits) in [(Decoration::Centroid, 0x44), (Decoration::Sample, 0x11)] {
                    assert_eq!(
                        decos.iter().any(|(v, d, _)| *v == var && *d == mode as u32),
                        spi & mask & bits != 0
                    );
                }
                assert!(insts(&w).iter().any(|(op, o)| *op == Op::Variable as u32
                    && o[1] == var
                    && o[2] == spirv::StorageClass::Input as u32));
                assert_eq!(
                    insts(&w)
                        .iter()
                        .filter(|(op, o)| *op == Op::Load as u32 && o[2] == var)
                        .count(),
                    2
                );
            }
        }
        assert_eq!(ext(&w, GL::InterpolateAtCentroid), 0);
        assert_eq!(ext(&w, GL::InterpolateAtSample), 0);
        assert!(!capability(&w, Capability::InterpolationFunction));
        assert_eq!(
            capability(&w, Capability::SampleRateShading),
            spi & 0x11 != 0
        );
        assert_eq!(count(&w, BUILT_IN, &[spirv::BuiltIn::SampleId as u32]), 0);
    }
}

#[test]
fn bary_multiple_modes_of_the_same_builtin_are_refused() {
    for spi in [0x6u32, 0x3, 0x5, 0x7, 0x60, 0x30, 0x50, 0x70] {
        let mut lines = vec![
            "v_cndmask_b32_e64 v4, v0, v2, s8",
            "v_cndmask_b32_e64 v5, v1, v3, s8",
        ];
        if spi.count_ones() == 3 {
            lines = vec![
                "v_add_f32 v4, v4, v0",
                "v_add_f32 v5, v5, v1",
                "v_add_f32 v4, v4, v2",
                "v_add_f32 v5, v5, v3",
            ];
        }
        lines.extend(PAIR);
        let ps = pixel(spi, &lines);
        assert!(
            matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
            if u.op == "multiple barycentric evaluation modes for one built-in")
        );
    }
}

#[test]
fn bary_entry_and_computed_reads_share_the_linked_vertex_array() {
    let ps = pixel(
        2,
        &[
            "v_add_f32 v4, 0.25, v0",
            "v_mov_b32 v5, v1",
            PAIR[0],
            PAIR[1],
            "v_interp_p1_f32 v6, v0, attr0.x",
            "v_interp_p2_f32 v6, v1, attr0.x",
            "exp mrt0, v2, v6, v2, v6 done",
        ],
    );
    let link = io::link(&vs_blob(), &ps);
    let w = on(&ps, Some(&link), true).unwrap();
    assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
    assert_eq!(count(&w, LOCATION, &[0]), 2); // one input, one output
    assert_eq!(ext(&w, GL::Fma), 4);
}

#[test]
fn bary_half_computed_coordinates_preserve_packing_and_locations() {
    for offset in [false, true] {
        for packed in [false, true] {
            for high in [false, true] {
                if high && !packed {
                    continue;
                }
                let (vs, _) = half_pair(false, packed, false, false);
                let mut lines = if offset {
                    OFFSET.to_vec()
                } else {
                    vec!["v_add_f32 v4, 0.25, v0", "v_mul_f32 v5, 0.5, v1"]
                };
                lines.extend([
                    "v_interp_p1ll_f16 v3, v4, attr0.x",
                    "v_interp_p2_f16 v3, v5, attr0.x, v3",
                    "exp mrt0, v3, v3, v3, v3 done",
                ]);
                let start = CODE_AT
                    + gfx10::ENTRY
                    + 4
                    + lines[..lines.len() - 3]
                        .iter()
                        .map(|l| encoding(l).len())
                        .sum::<usize>();
                let ps = pixel_attr(
                    if offset { 0x20 } else { 2 },
                    &lines,
                    if packed { 0x18 } else { 8 },
                    |p| {
                        p[PS_AT + STAGE + 0x24 + 5] = if packed { 2 } else { 1 };
                        if high {
                            p[start + 5] |= 1;
                            p[start + 8 + 5] |= 1;
                        }
                    },
                );
                let link = io::link(&vs, &ps);
                assert!(
                    matches!(on(&ps, Some(&link), false), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op.contains("fragmentShaderBarycentric"))
                );
                let w = on(&ps, Some(&link), true).unwrap();
                assert_eq!(ext(&w, GL::InterpolateAtOffset), 0);
                assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
                assert!(insts(&w).iter().any(|(op, _)| *op == Op::FConvert as u32));
                let expected_loc = if high {
                    match link.halves[&0] {
                        io::HalfInput::Interpolated { high: Some(loc) } => loc,
                        _ => panic!(),
                    }
                } else {
                    0
                };
                assert!(decorations(&w)
                    .iter()
                    .any(|(_, d, args)| *d == LOCATION && args == &[expected_loc]));
            }
        }
    }
}

#[test]
fn bary_unproven_modifiers_and_pull_model_are_refused_precisely() {
    let ps = pixel(
        2,
        &[
            "v_cvt_f16_f32 v4, v0",
            "v_mov_b32 v5, v1",
            PAIR[0],
            PAIR[1],
            PAIR[2],
        ],
    );
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "computed interpolation has undefined preserved coordinate bits")
    );
    let ps = pixel(
        2,
        &[
            "v_add_f32 v4, 0.25, v0",
            "v_mov_b32 v5, v1",
            "v_interp_p1_f32_e64 v2, -v4, attr0.x",
            PAIR[1],
            PAIR[2],
        ],
    );
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "f32 interpolation with source, clamp or output modifiers")
    );
    let ps = pixel(8, &[PS_CODE[1], PS_CODE[2], PAIR[2]]);
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op.contains("pull model"))
    );
    let ps = pixel(
        3,
        &[
            "v_cndmask_b32_e64 v4, v0, v2, s8",
            "v_cndmask_b32_e64 v5, v1, v3, s8",
            PAIR[0],
            PAIR[1],
            PAIR[2],
        ],
    );
    let limited = Host {
        sample_rate_shading: false,
        ..Host::default()
    };
    assert!(
        matches!(io::translate_stage_on(&ps, &[], None, 64, limited), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "sample barycentric coordinates require sampleRateShading")
    );
    let mut lines = OFFSET.to_vec();
    lines.extend(PAIR);
    let ps = pixel_attr(0x20, &lines, 1, |_| {});
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "computed interpolation of a flat/raw-half attribute lacks proven parameter deltas")
    );
}
