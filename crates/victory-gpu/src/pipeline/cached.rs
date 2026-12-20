//! Ported from FiveStar (GPL-3.0-or-later): a pipeline-cache record's
//! fixed-function state metadata and 0x0C metadata, as the host's graphics
//! state (docs/pipeline-cache.md).

use std::ffi::CString;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::host::GraphicsState;

const TARGETS: usize = 8;
const VERSION_PLAIN: u32 = 0x4005_D800;
const VERSION_B: u32 = 0x4005_D808;
const VERSION_C: u32 = 0x4005_D810;
const VERTEX_KIND: u32 = 4;
const MESH_KIND: u32 = 6;
const MESH_SHIFT: usize = 0x54;
const VERTEX_SIZE: usize = 380;
const MESH_SIZE: usize = 464;

struct Registers {
    gs_out_prim_type: u32,
    col_format: u32,
    shader_mask: u32,
    clip_control: u32,
    mode_control: u32,
    poly_offset_clamp: f32,
    poly_offset_scale: f32,
    poly_offset_offset: f32,
    depth_control: u32,
    stencil_control: u32,
    stencil_ref_mask: u32,
    target_mask: u32,
    blend_control: [u32; TARGETS],
    downconvert: u32,
    eqaa: u32,
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn i32_at(bytes: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn parse_registers(state: &[u8]) -> Option<Registers> {
    if state.len() < VERTEX_SIZE {
        return None;
    }
    let version = u32_at(state, 0);
    let kind = u32_at(state, 4);
    let known = matches!(version, VERSION_PLAIN | VERSION_B | VERSION_C);
    let mesh = match kind {
        VERTEX_KIND => false,
        MESH_KIND => true,
        _ => return None,
    };
    if !known || (mesh && state.len() < MESH_SIZE) {
        return None;
    }
    let s = if mesh { MESH_SHIFT } else { 0 };
    let mut blend_control = [0u32; TARGETS];
    for (target, control) in blend_control.iter_mut().enumerate() {
        *control = u32_at(state, 0xD0 + s + target * 4);
    }
    Some(Registers {
        gs_out_prim_type: u32_at(state, 0x2C),
        col_format: u32_at(state, 0x70 + s),
        shader_mask: u32_at(state, 0x78 + s),
        clip_control: u32_at(state, 0x9C + s),
        mode_control: u32_at(state, 0xA0 + s),
        poly_offset_clamp: f32_at(state, 0xAC + s),
        poly_offset_scale: f32_at(state, 0xB0 + s),
        poly_offset_offset: f32_at(state, 0xB4 + s),
        depth_control: u32_at(state, 0xB8 + s),
        stencil_control: u32_at(state, 0xBC + s),
        stencil_ref_mask: u32_at(state, 0xC0 + s),
        target_mask: u32_at(state, 0xCC + s),
        blend_control,
        downconvert: u32_at(state, 0xF4 + s),
        eqaa: u32_at(state, 0x120 + s),
    })
}

#[derive(Clone, Copy)]
struct BlendTarget {
    enable: bool,
    src: i32,
    dest: i32,
    op: i32,
    src_alpha: i32,
    dest_alpha: i32,
    op_alpha: i32,
    write_mask: u8,
}

#[derive(Clone, Copy)]
struct Face {
    fail_op: i32,
    depth_fail_op: i32,
    pass_op: i32,
    func: i32,
}

struct DepthStencil {
    enable: bool,
    write: bool,
    func: i32,
    depth_bounds: bool,
    stencil_enable: bool,
    read_mask: u8,
    write_mask: u8,
    front: Face,
    back: Face,
}

impl DepthStencil {
    fn uses_depth_target(&self) -> bool {
        self.enable || self.stencil_enable || self.depth_bounds
    }
}

struct Rasterizer {
    fill: i32,
    cull: i32,
    front_ccw: bool,
    depth_bias: i32,
    clamp: f32,
    slope: f32,
    clip: bool,
}

struct RenderTarget {
    index: usize,
    format: i32,
}

struct Fixed {
    blend: [BlendTarget; TARGETS],
    targets: Vec<RenderTarget>,
    depth: DepthStencil,
    raster: Rasterizer,
    topology: i32,
    forced_sample_count: u32,
}

const BLEND_FACTORS: [i32; 21] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17, 18, 19, 20, 21,
];
const BLEND_OPS: [i32; 5] = [1, 2, 4, 5, 3];
const STENCIL_OPS: [i32; 10] = [1, 2, 0, 3, 0, 4, 5, 6, 7, 8];
const TOPOLOGIES: [i32; 3] = [1, 2, 3];
const SECOND_SOURCE: [u32; 4] = [0x0F, 0x10, 0x11, 0x12];

fn lookup(table: &[i32], index: u32) -> i32 {
    table.get(index as usize).copied().unwrap_or(0)
}

fn field(value: u32, shift: u32, mask: u32) -> u32 {
    (value >> shift) & mask
}

fn bit(value: u32, bit: u32) -> bool {
    (value >> bit) & 1 != 0
}

fn decode(r: &Registers) -> Fixed {
    let blend = std::array::from_fn(|target| blend_target(r, target));
    let dual_source = uses_second_source(r.blend_control[0]);
    let mut forced = 1u32 << ((r.eqaa >> 8) & 0x7);
    if forced == 1 {
        forced = 0;
    }
    Fixed {
        blend,
        targets: render_targets(r, dual_source),
        depth: depth_stencil(r),
        raster: rasterizer(r),
        topology: lookup(&TOPOLOGIES, r.gs_out_prim_type),
        forced_sample_count: forced,
    }
}

fn blend_target(r: &Registers, target: usize) -> BlendTarget {
    let control = r.blend_control[target];
    let color_src = field(control, 0, 0x1F);
    let color_dest = field(control, 8, 0x1F);
    let color_comb = field(control, 5, 0x7);
    let mut alpha_src = color_src;
    let mut alpha_dest = color_dest;
    let mut alpha_comb = color_comb;
    if bit(control, 29) {
        alpha_src = field(control, 16, 0x1F);
        alpha_dest = field(control, 24, 0x1F);
        alpha_comb = field(control, 21, 0x7);
    }
    BlendTarget {
        enable: bit(control, 30),
        src: lookup(&BLEND_FACTORS, color_src),
        dest: lookup(&BLEND_FACTORS, color_dest),
        op: lookup(&BLEND_OPS, color_comb),
        src_alpha: alpha_factor(alpha_src),
        dest_alpha: alpha_factor(alpha_dest),
        op_alpha: lookup(&BLEND_OPS, alpha_comb),
        write_mask: field(r.target_mask, target as u32 * 4, 0xF) as u8,
    }
}

fn alpha_factor(hardware: u32) -> i32 {
    let factor = lookup(&BLEND_FACTORS, hardware);
    match factor {
        3 => 5,
        4 => 6,
        9 => 7,
        10 => 8,
        16 => 18,
        17 => 19,
        other => other,
    }
}

fn uses_second_source(control: u32) -> bool {
    if !bit(control, 30) {
        return false;
    }
    [0u32, 8, 16, 24]
        .iter()
        .any(|&shift| SECOND_SOURCE.contains(&field(control, shift, 0x1F)))
}

fn render_targets(r: &Registers, dual_source: bool) -> Vec<RenderTarget> {
    let exports: Vec<u32> = (0..TARGETS)
        .map(|slot| field(r.col_format, slot as u32 * 4, 0xF))
        .filter(|&format| format != 0)
        .collect();
    let mut targets = Vec::new();
    if exports.is_empty() {
        return targets;
    }
    for slot in 0..TARGETS {
        if field(r.shader_mask, slot as u32 * 4, 0xF) == 0 {
            continue;
        }
        let export = exports.get(targets.len()).copied().unwrap_or(0) as i32;
        let downconvert = field(r.downconvert, slot as u32 * 4, 0xF) as i32;
        targets.push(RenderTarget {
            index: slot,
            format: guess_format(downconvert, export),
        });
    }
    if dual_source {
        targets.retain(|target| target.index == 0);
    }
    targets
}

fn depth_stencil(r: &Registers) -> DepthStencil {
    let depth = r.depth_control;
    let stencil = r.stencil_control;
    let front = face(stencil, field(depth, 8, 0x7));
    let back = if bit(depth, 7) {
        face(stencil >> 12, field(depth, 20, 0x7))
    } else {
        front
    };
    DepthStencil {
        enable: bit(depth, 1),
        write: bit(depth, 2),
        func: field(depth, 4, 0x7) as i32 + 1,
        depth_bounds: bit(depth, 3),
        stencil_enable: bit(depth, 0),
        read_mask: field(r.stencil_ref_mask, 8, 0xFF) as u8,
        write_mask: field(r.stencil_ref_mask, 16, 0xFF) as u8,
        front,
        back,
    }
}

fn face(control: u32, func: u32) -> Face {
    Face {
        fail_op: lookup(&STENCIL_OPS, field(control, 0, 0xF)),
        depth_fail_op: lookup(&STENCIL_OPS, field(control, 8, 0xF)),
        pass_op: lookup(&STENCIL_OPS, field(control, 4, 0xF)),
        func: func as i32 + 1,
    }
}

fn rasterizer(r: &Registers) -> Rasterizer {
    let mode = r.mode_control;
    let fill = if field(mode, 3, 0x3) != 0 {
        if field(mode, 5, 0x7) == 1 { 2 } else { 0 }
    } else {
        3
    };
    Rasterizer {
        fill,
        cull: cull(bit(mode, 0), bit(mode, 1)),
        front_ccw: !bit(mode, 2),
        depth_bias: r.poly_offset_offset as i32,
        clamp: r.poly_offset_clamp,
        slope: r.poly_offset_scale / 16.0,
        clip: (r.clip_control & 0x0C00_0000) == 0,
    }
}

fn cull(front: bool, back: bool) -> i32 {
    if front && back {
        0
    } else if front {
        2
    } else if back {
        3
    } else {
        1
    }
}

/// The desktop format of a target guessed from its SX_PS_DOWNCONVERT class
/// and SPI_SHADER_COL_FORMAT export format.
fn guess_format(downconvert: i32, export: i32) -> i32 {
    match downconvert {
        0 => match export {
            4 => 10,
            5 => 11,
            6 => 13,
            7 => 12,
            8 => 14,
            9 => 2,
            2 => 16,
            1 => 41,
            _ => 0,
        },
        1 => 41,
        3 => 26,
        4 => 24,
        5 => {
            if export == 7 {
                30
            } else {
                28
            }
        }
        6 => 85,
        7 => 86,
        8 => 115,
        9 => {
            if export == 5 {
                35
            } else {
                34
            }
        }
        10 => match export {
            5 => 56,
            6 => 59,
            7 => 57,
            _ => 54,
        },
        11 => 67,
        _ => 0,
    }
}

struct Targets {
    formats: Vec<i32>,
    depth: i32,
    topology: u8,
    sample_count: u8,
    sample_mask: u32,
}

fn parse_targets(meta: &[u8]) -> Result<Targets, String> {
    if meta.len() <= 0x28 {
        return Err("input layout metadata is shorter than its header".to_owned());
    }
    let count = meta[0x25] as usize;
    if count > 8 {
        return Err(format!("render-target count {count} is out of range"));
    }
    Ok(Targets {
        formats: (0..count)
            .map(|target| meta[0x10 + target] as i32)
            .collect(),
        depth: meta[0x24] as i32,
        topology: meta[0x26],
        sample_count: meta[0x28],
        sample_mask: u32_at(meta, 0x1C),
    })
}

struct Element {
    name: String,
    semantic_index: i32,
    format: i32,
    input_slot: i32,
    offset: i32,
    classification: i32,
    step_rate: i32,
}

fn parse_elements(meta: &[u8]) -> Result<Vec<Element>, String> {
    if meta.len() < 0x50 {
        return Err("input layout metadata is shorter than its header".to_owned());
    }
    let count = i32_at(meta, 0x4C);
    if !(0..=64).contains(&count) {
        return Err(format!(
            "input layout element count {count} is out of range"
        ));
    }
    let bad = || "input layout element runs past its metadata".to_owned();
    let mut elements = Vec::with_capacity(count as usize);
    let mut position = 0x50usize;
    for _ in 0..count {
        if position + 4 > meta.len() {
            return Err(bad());
        }
        let name_length = i32_at(meta, position);
        if name_length < 1 {
            return Err(bad());
        }
        let name_start = position + 4;
        let fields = name_start
            .checked_add(name_length as usize)
            .ok_or_else(bad)?;
        if fields + 24 > meta.len() {
            return Err(bad());
        }
        let name =
            String::from_utf8_lossy(&meta[name_start..name_start + name_length as usize - 1])
                .into_owned();
        let value = |index: usize| i32_at(meta, fields + index * 4);
        elements.push(Element {
            name,
            semantic_index: value(0),
            format: value(1),
            input_slot: value(2),
            offset: value(3),
            classification: value(4),
            step_rate: value(5),
        });
        position = fields + 24;
    }
    Ok(elements)
}

fn or(value: i32, fallback: i32) -> i32 {
    if value == 0 { fallback } else { value }
}

fn topology_desktop(topology: i32) -> i32 {
    match topology {
        1..=4 | 19 | 32 => topology,
        _ => 3,
    }
}

fn depth_format(depth: &DepthStencil) -> i32 {
    if !depth.uses_depth_target() {
        0
    } else if depth.stencil_enable {
        20
    } else {
        40
    }
}

fn face_desc(face: &Face) -> D3D12_DEPTH_STENCILOP_DESC {
    D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(or(face.fail_op, 1)),
        StencilDepthFailOp: D3D12_STENCIL_OP(or(face.depth_fail_op, 1)),
        StencilPassOp: D3D12_STENCIL_OP(or(face.pass_op, 1)),
        StencilFunc: D3D12_COMPARISON_FUNC(or(face.func, 8)),
    }
}

/// A render target format as the host holds it.
fn host_target_format(format: u32) -> u32 {
    crate::resource::target_format(crate::resource::pc_format(format))
}

/// Fills `state` from a graphics pipeline-cache record's state metadata and
/// its 0x0C metadata (formats and input layout; empty when absent).
pub(crate) fn graphics(
    state_meta: &[u8],
    layout_meta: &[u8],
    state: &mut GraphicsState,
) -> Result<(), String> {
    let registers = parse_registers(state_meta).ok_or_else(|| {
        format!(
            "pipeline-cache state of 0x{:x} bytes has an unknown layout",
            state_meta.len()
        )
    })?;
    let fixed = decode(&registers);
    let targets = if layout_meta.is_empty() {
        None
    } else {
        Some(parse_targets(layout_meta)?)
    };
    let elements = if layout_meta.is_empty() {
        Vec::new()
    } else {
        parse_elements(layout_meta)?
    };

    state.blend.IndependentBlendEnable = true.into();
    for (slot, target) in state.blend.RenderTarget.iter_mut().enumerate() {
        let decoded = &fixed.blend[slot];
        target.BlendEnable = decoded.enable.into();
        if decoded.enable {
            target.SrcBlend = D3D12_BLEND(decoded.src);
            target.DestBlend = D3D12_BLEND(decoded.dest);
            target.BlendOp = D3D12_BLEND_OP(decoded.op);
            target.SrcBlendAlpha = D3D12_BLEND(decoded.src_alpha);
            target.DestBlendAlpha = D3D12_BLEND(decoded.dest_alpha);
            target.BlendOpAlpha = D3D12_BLEND_OP(decoded.op_alpha);
        } else {
            target.SrcBlend = D3D12_BLEND_ONE;
            target.DestBlend = D3D12_BLEND_ZERO;
            target.BlendOp = D3D12_BLEND_OP_ADD;
            target.SrcBlendAlpha = D3D12_BLEND_ONE;
            target.DestBlendAlpha = D3D12_BLEND_ZERO;
            target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        }
        target.LogicOp = D3D12_LOGIC_OP_NOOP;
        target.RenderTargetWriteMask = decoded.write_mask;
    }

    let raster = &fixed.raster;
    state.rasterizer.FillMode = D3D12_FILL_MODE(or(raster.fill, 3));
    state.rasterizer.CullMode = D3D12_CULL_MODE(or(raster.cull, 1));
    state.rasterizer.FrontCounterClockwise = raster.front_ccw.into();
    state.rasterizer.DepthBias = raster.depth_bias;
    state.rasterizer.DepthBiasClamp = raster.clamp;
    state.rasterizer.SlopeScaledDepthBias = raster.slope;
    state.rasterizer.DepthClipEnable = raster.clip.into();
    state.rasterizer.ForcedSampleCount = fixed.forced_sample_count;

    let depth = &fixed.depth;
    state.depth.DepthEnable = depth.enable.into();
    state.depth.DepthWriteMask = if depth.write {
        D3D12_DEPTH_WRITE_MASK_ALL
    } else {
        D3D12_DEPTH_WRITE_MASK_ZERO
    };
    state.depth.DepthFunc = D3D12_COMPARISON_FUNC(or(depth.func, 8));
    state.depth.StencilEnable = depth.stencil_enable.into();
    state.depth.StencilReadMask = depth.read_mask;
    state.depth.StencilWriteMask = depth.write_mask;
    state.depth.FrontFace = face_desc(&depth.front);
    state.depth.BackFace = face_desc(&depth.back);
    state.depth_bounds = false;

    let topology = targets
        .as_ref()
        .map_or(fixed.topology, |targets| i32::from(targets.topology));
    state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology_desktop(topology));

    let (formats, depth_format, sample_count, sample_mask) = match &targets {
        Some(targets) => (
            targets
                .formats
                .iter()
                .map(|&f| host_target_format(f as u32))
                .collect::<Vec<u32>>(),
            crate::resource::pc_format(targets.depth as u32),
            or(i32::from(targets.sample_count), 1) as u32,
            targets.sample_mask,
        ),
        None => {
            let count = fixed
                .targets
                .iter()
                .map(|target| target.index + 1)
                .max()
                .unwrap_or(0);
            let mut formats = vec![0u32; count];
            for target in &fixed.targets {
                formats[target.index] = host_target_format(target.format as u32);
            }
            (
                formats,
                crate::resource::pc_format(depth_format(depth) as u32),
                1,
                u32::MAX,
            )
        }
    };
    state.sample_mask = sample_mask;
    state.samples = DXGI_SAMPLE_DESC {
        Count: sample_count,
        Quality: 0,
    };
    let mut rtv = [DXGI_FORMAT_UNKNOWN; 8];
    for (slot, format) in formats.iter().enumerate() {
        rtv[slot] = DXGI_FORMAT(*format as i32);
    }
    state.targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: rtv,
        NumRenderTargets: formats.len() as u32,
    };
    state.depth_format = DXGI_FORMAT(depth_format as i32);

    state.names = elements
        .iter()
        .map(|element| CString::new(element.name.as_str()).unwrap_or_default())
        .collect();
    state.inputs = elements
        .iter()
        .zip(&state.names)
        .map(|(element, name)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: element.semantic_index as u32,
            Format: DXGI_FORMAT(crate::resource::pc_format(element.format as u32) as i32),
            InputSlot: element.input_slot as u32,
            AlignedByteOffset: element.offset as u32,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(element.classification),
            InstanceDataStepRate: element.step_rate as u32,
        })
        .collect();
    Ok(())
}
