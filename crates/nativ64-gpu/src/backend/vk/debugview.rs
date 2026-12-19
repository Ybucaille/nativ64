//! `NATIV64_DEBUG_VIEW=<selectors>`: a diagnostic view. Chosen render targets and pass outputs
//! are copied right after the pass that writes them and shown as a grid in place of the title's
//! final image, to find the pass at which a picture is lost (`docs/gpu.md`, "Debug view").
//!
//! Unset, nothing here allocates or records anything. Set, it only adds copies out of images
//! the replay already holds (between passes, with barriers) and changes what is shown: every
//! pass, shader and resource of the title runs as without it.
//!
//! Passes are numbered as in the `NATIV64_PASS_MAP` file of the same frame: a run of draws on
//! the same attachments, or one dispatch, indirect execution, clear or copy.

use super::log_once;
use super::passmap::{half, is_draw, is_work, small_float, Operand, Place};
use super::present::{write_png, Window};
use super::replay::{global_barrier, mip_size, Img, VkBackend};
use crate::d3d12::command::Command;
use ash::{vk, Device};

/// Most images one frame's grid shows.
const MAX_TILES: usize = 16;
/// Fewest colour attachments (beside a depth target) that make a run of draws a G-buffer pass.
const GBUFFER_TARGETS: usize = 3;
/// Frames between two reports of what the tiles hold.
const REPORT_EVERY: u64 = 60;
/// Size of the grid when there is no window to take it from.
const CANVAS: (u32, u32) = (1920, 1080);

/// One thing to show.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Selector {
    /// `gbuffer` (all of it), `gbuffer:<n>` (colour attachment n).
    GBuffer(Option<usize>),
    /// The depth target of the G-buffer pass.
    Depth,
    /// `pass:<k>[:<o>]`: the image outputs of pass k, or its output o alone.
    Pass(u32, Option<usize>),
    /// `pipe:<text>[:<o>]`: the same for the last pass using a pipeline whose pass map name
    /// (serial and stage hashes) contains `text`.
    Pipe(String, Option<usize>),
}

/// The selectors of a comma-separated list; the items not understood are returned apart.
fn parse(text: &str) -> (Vec<Selector>, Vec<String>) {
    let (mut good, mut bad) = (Vec::new(), Vec::new());
    for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let mut p = item.split(':');
        let (head, a, b) = (p.next().unwrap_or(""), p.next(), p.next());
        let output = b.map(str::parse::<usize>).transpose().ok();
        let s = match (head, a, output) {
            _ if p.next().is_some() => None,
            ("gbuffer", None, _) => Some(Selector::GBuffer(None)),
            ("gbuffer", Some(n), _) if b.is_none() => {
                n.parse().ok().map(|n| Selector::GBuffer(Some(n)))
            }
            ("depth", None, _) => Some(Selector::Depth),
            ("pass", Some(k), Some(o)) => k.parse().ok().map(|k| Selector::Pass(k, o)),
            ("pipe", Some(t), Some(o)) if !t.is_empty() => Some(Selector::Pipe(t.into(), o)),
            _ => None,
        };
        match s {
            Some(s) => good.push(s),
            None => bad.push(item.to_string()),
        }
    }
    (good, bad)
}

/// The run of draws in progress.
struct Run {
    number: u32,
    /// Its attachments: draws on others start another pass.
    key: Vec<u64>,
    outputs: Vec<Operand>,
    /// The `pipe:` selectors (by index) one of its draws matched.
    pipes: Vec<usize>,
}

/// Consecutive draws and graphics indirect executions on the same attachments (passes of their
/// own in the map): what a G-buffer pass is looked for in.
struct Span {
    key: Vec<u64>,
    outputs: Vec<Operand>,
}

/// A host-visible buffer holding the copy of one image.
struct Copy {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

/// One image of the grid, as last copied in the frame.
struct Tile {
    /// Which selector asked for it and which of its images it is.
    id: (usize, usize),
    label: String,
    format: vk::Format,
    width: u32,
    height: u32,
    bytes: u32,
    copy: Copy,
}

pub(super) struct DebugView {
    /// The variable's value: a list of selectors, or `@<file>` holding one.
    source: String,
    selectors: Vec<Selector>,
    /// The number of the next pass of the frame.
    next: u32,
    run: Option<Run>,
    span: Option<Span>,
    /// Rank (colour attachments, texels) of the G-buffer pass copied this frame.
    gbuffer: (usize, u64),
    tiles: Vec<Tile>,
    /// Buffers of past frames, reused, and those outgrown while a submission was recorded.
    spare: Vec<Copy>,
    /// The tile list last reported.
    listed: String,
}

/// The rank of a run of draws as a G-buffer pass: None when it is not one.
fn gbuffer_rank(colours: usize, depth: bool, texels: u64) -> Option<(usize, u64)> {
    (depth && colours >= GBUFFER_TARGETS).then_some((colours, texels))
}

impl DebugView {
    pub(super) fn new(source: String) -> Self {
        let mut v = DebugView {
            source,
            selectors: Vec::new(),
            next: 0,
            run: None,
            span: None,
            gbuffer: (0, 0),
            tiles: Vec::new(),
            spare: Vec::new(),
            listed: String::new(),
        };
        v.reload();
        v
    }

    /// The pass a draw on the attachments `key` opens: None while it continues the run.
    fn starts_run(&mut self, key: &[u64]) -> Option<u32> {
        if self.run.as_ref().is_some_and(|r| r.key == key) {
            return None;
        }
        Some(self.take())
    }

    /// The number of a pass of its own.
    fn take(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    /// The view `NATIV64_DEBUG_VIEW` asks for, if any.
    pub(super) fn from_env() -> Option<Box<Self>> {
        let v = std::env::var("NATIV64_DEBUG_VIEW").ok()?;
        (!v.trim().is_empty()).then(|| Box::new(Self::new(v)))
    }

    /// Reads the selectors again (an `@<file>` may have changed).
    fn reload(&mut self) {
        let text = match self.source.strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path)
                .unwrap_or_default()
                .replace('\n', ","),
            None => self.source.clone(),
        };
        let (selectors, bad) = parse(&text);
        if !bad.is_empty() {
            log_once(format!("debug view: not understood: {}", bad.join(", ")));
        }
        self.selectors = selectors;
    }

    pub(super) fn destroy(&mut self, d: &Device) {
        let copies = self.tiles.drain(..).map(|t| t.copy);
        for c in copies.chain(self.spare.drain(..)) {
            // SAFETY: the caller waited for the device to be idle.
            unsafe {
                d.destroy_buffer(c.buffer, None);
                d.free_memory(c.memory, None);
            }
        }
    }
}

impl VkBackend<'_> {
    /// Before `c` is recorded: ends the run of draws and the span it does not belong to, and
    /// notes the draw.
    pub(super) fn view_before(&mut self, d: &Device, cb: vk::CommandBuffer, c: &Command) {
        if self.view.is_none() || !is_work(c) {
            return;
        }
        let graphics = is_draw(c)
            || (matches!(c, Command::ExecuteIndirect { .. })
                && self.bound_pipeline().is_some_and(|p| p.graphics.is_some()));
        let key: Vec<u64> = self
            .draw
            .list
            .targets()
            .iter()
            .copied()
            .chain([self.draw.list.depth()])
            .map(|t| t.map_or(0, |t| t.resource as u64))
            .collect();
        if !graphics
            || self
                .view
                .as_ref()
                .is_some_and(|v| v.span.as_ref().is_some_and(|s| s.key != key))
        {
            self.view_end_span(d, cb);
        }
        if graphics && self.view.as_ref().is_some_and(|v| v.span.is_none()) {
            let outputs = self.attachments();
            if let Some(view) = self.view.as_mut() {
                view.span = Some(Span {
                    key: key.clone(),
                    outputs,
                });
            }
        }
        if !is_draw(c) {
            self.view_end_run(d, cb);
            return;
        }
        let ends = self
            .view
            .as_ref()
            .is_some_and(|v| v.run.as_ref().is_none_or(|r| r.key != key));
        if ends {
            self.view_end_run(d, cb);
            let outputs = self.attachments();
            if let Some(view) = self.view.as_mut() {
                if let Some(number) = view.starts_run(&key) {
                    view.run = Some(Run {
                        number,
                        key,
                        outputs,
                        pipes: Vec::new(),
                    });
                }
            }
        }
        let matched = self.view_pipes();
        if let Some(run) = self.view.as_mut().and_then(|v| v.run.as_mut()) {
            for m in matched {
                if !run.pipes.contains(&m) {
                    run.pipes.push(m);
                }
            }
        }
    }

    /// At the end of a command list: ends the run of draws and the span in progress.
    pub(super) fn view_flush(&mut self, d: &Device, cb: vk::CommandBuffer) {
        self.view_end_span(d, cb);
        self.view_end_run(d, cb);
    }

    /// The `pipe:` selectors the bound pipeline matches.
    fn view_pipes(&self) -> Vec<usize> {
        let Some(view) = self.view.as_ref() else {
            return Vec::new();
        };
        if !view
            .selectors
            .iter()
            .any(|s| matches!(s, Selector::Pipe(..)))
        {
            return Vec::new();
        }
        let name = self.describe_bound_pipeline();
        view.selectors
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s, Selector::Pipe(t, _) if name.contains(t.as_str())))
            .map(|(i, _)| i)
            .collect()
    }

    /// Ends the run of draws in progress, copying what the selectors want of it.
    fn view_end_run(&mut self, d: &Device, cb: vk::CommandBuffer) {
        let Some(run) = self.view.as_mut().and_then(|v| v.run.take()) else {
            return;
        };
        self.view_pass(d, cb, run.number, &run.outputs, &run.pipes);
    }

    /// Ends the span in progress: copies it if it ranks as the frame's G-buffer pass so far.
    fn view_end_span(&mut self, d: &Device, cb: vk::CommandBuffer) {
        let Some(span) = self.view.as_mut().and_then(|v| v.span.take()) else {
            return;
        };
        let (colour, depth): (Vec<&Operand>, Vec<&Operand>) =
            span.outputs.iter().partition(|o| o.slot != "depth");
        let texels = colour
            .first()
            .and_then(|o| self.view_image(o.place))
            .map_or(0, |(i, mip, _)| {
                u64::from(mip_size(i.width, mip)) * u64::from(mip_size(i.height, mip))
            });
        let Some(rank) = gbuffer_rank(colour.len(), !depth.is_empty(), texels) else {
            return;
        };
        let Some(view) = self.view.as_mut() else {
            return;
        };
        if rank < view.gbuffer {
            return;
        }
        view.gbuffer = rank;
        // the number of the span's last pass
        let last = view.next.saturating_sub(1);
        let selectors = view.selectors.clone();
        for (i, s) in selectors.iter().enumerate() {
            let wanted: Vec<(usize, &Operand)> = match s {
                Selector::GBuffer(None) => span.outputs.iter().enumerate().collect(),
                Selector::GBuffer(Some(n)) => colour
                    .iter()
                    .filter(|o| o.slot == format!("rt{n}"))
                    .map(|o| (0, *o))
                    .collect(),
                Selector::Depth => depth.iter().map(|o| (0, *o)).collect(),
                _ => continue,
            };
            for (k, o) in wanted {
                let what = format!("gbuffer (to pass {last}) {}", o.slot);
                self.view_copy(d, cb, (i, k), what, o.place);
            }
        }
    }

    /// Copies the outputs of pass `number` that a `pass:` or matched `pipe:` selector wants.
    fn view_pass(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        number: u32,
        outputs: &[Operand],
        pipes: &[usize],
    ) {
        let Some(view) = self.view.as_ref() else {
            return;
        };
        let wanted: Vec<(usize, Option<usize>)> = view
            .selectors
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                Selector::Pass(k, o) if *k == number => Some((i, *o)),
                Selector::Pipe(_, o) if pipes.contains(&i) => Some((i, *o)),
                _ => None,
            })
            .collect();
        let images: Vec<&Operand> = outputs
            .iter()
            .filter(|o| matches!(o.place, Place::Image { .. }))
            .collect();
        for (i, only) in wanted {
            for (k, o) in images.iter().enumerate() {
                if only.is_none_or(|n| n == k) {
                    let what = format!("pass {number} output {k} ({})", o.slot);
                    self.view_copy(d, cb, (i, k), what, o.place);
                }
            }
        }
    }

    /// After `c` is recorded: a pass of its own (not a draw) is over.
    pub(super) fn view_after(&mut self, d: &Device, cb: vk::CommandBuffer, c: &Command) {
        if self.view.is_none() || !is_work(c) || is_draw(c) {
            return;
        }
        let Some(number) = self.view.as_mut().map(|v| v.take()) else {
            return;
        };
        let pipes = match c {
            Command::Dispatch { .. } | Command::ExecuteIndirect { .. } => self.view_pipes(),
            _ => Vec::new(),
        };
        let asked = self.view.as_ref().is_some_and(|v| {
            !pipes.is_empty()
                || v.selectors
                    .iter()
                    .any(|s| matches!(s, Selector::Pass(k, _) if *k == number))
        });
        if !asked {
            return;
        }
        let outputs: Vec<Operand> = self.written_by(c).into_iter().filter(|o| o.out).collect();
        self.view_pass(d, cb, number, &outputs, &pipes);
    }

    /// The image a place names, with the mip and layer (inside the image's).
    fn view_image(&self, place: Place) -> Option<(Img, u32, u32)> {
        let Place::Image { key, mip, layer } = place else {
            return None;
        };
        let img = self.title_image(key)?.img();
        Some((img, mip.min(img.mips - 1), layer.min(img.layers - 1)))
    }

    /// Records the copy of one image into the tile `id`.
    fn view_copy(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        id: (usize, usize),
        what: String,
        place: Place,
    ) {
        let Some((img, mip, layer)) = self.view_image(place) else {
            log_once(format!("debug view: {what} has no image"));
            return;
        };
        if img.info.compressed {
            log_once(format!("debug view: {what} is block compressed, not shown"));
            return;
        }
        let depth = img.info.aspect.contains(vk::ImageAspectFlags::DEPTH);
        let bytes = match img.info.format {
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 2,
            _ if depth => 4,
            _ => img.info.bytes,
        };
        let (width, height) = (mip_size(img.width, mip), mip_size(img.height, mip));
        let size = u64::from(width) * u64::from(height) * u64::from(bytes);
        let Some(view) = self.view.as_mut() else {
            return;
        };
        let at = view.tiles.iter().position(|t| t.id == id);
        if at.is_none() && view.tiles.len() >= MAX_TILES {
            log_once(format!("debug view: more than {MAX_TILES} images, cut"));
            return;
        }
        // The tile's own buffer is written again (the last copy of the frame wins).
        let old = at.map(|i| view.tiles.remove(i).copy);
        let copy = match old {
            Some(c) if c.size >= size => Some(c),
            old => {
                // an outgrown buffer may still be named by this recording: kept
                view.spare.extend(old);
                let fits = view.spare.iter().position(|c| c.size == size);
                match fits {
                    Some(i) => Some(view.spare.swap_remove(i)),
                    None => self.view_buffer(size),
                }
            }
        };
        let Some(copy) = copy else {
            log_once(format!("debug view: no host buffer for {what}"));
            return;
        };
        let region = [vk::BufferImageCopy {
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: if depth {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::COLOR
                },
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            },
            // a volume is looked at in its middle slice
            image_offset: vk::Offset3D {
                x: 0,
                y: 0,
                z: (mip_size(img.depth, mip) / 2) as i32,
            },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            ..Default::default()
        }];
        self.end_rendering(d, cb);
        global_barrier(d, cb);
        // SAFETY: `cb` is recording outside rendering; the image is in GENERAL and the buffer
        // holds `size` bytes, destroyed with the backend.
        unsafe {
            d.cmd_copy_image_to_buffer(
                cb,
                img.image,
                vk::ImageLayout::GENERAL,
                copy.buffer,
                &region,
            )
        };
        global_barrier(d, cb);
        let label = format!("{what} {width}x{height} {:?}", img.info.format);
        if let Some(view) = self.view.as_mut() {
            view.tiles.push(Tile {
                id,
                label,
                format: img.info.format,
                width,
                height,
                bytes,
                copy,
            });
            view.tiles.sort_by_key(|t| t.id);
        }
    }

    fn view_buffer(&self, size: u64) -> Option<Copy> {
        let g = self.gpu;
        let d = &g.device;
        // SAFETY: created, bound and returned whole; destroyed on every failure.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
                .ok()?;
            let req = d.get_buffer_memory_requirements(buffer);
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // the CPU reads every texel shown: cached memory when there is some
            let memory = g
                .memory_type(
                    req.memory_type_bits,
                    host | vk::MemoryPropertyFlags::HOST_CACHED,
                )
                .or_else(|| g.memory_type(req.memory_type_bits, host))
                .and_then(|ty| {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .ok()
                });
            let Some(memory) = memory else {
                d.destroy_buffer(buffer, None);
                return None;
            };
            if d.bind_buffer_memory(buffer, memory, 0).is_err() {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return None;
            }
            Some(Copy {
                buffer,
                memory,
                size,
            })
        }
    }

    /// At a present, after the frame's submissions completed: the grid of what was copied
    /// (width, height, RGBA8), when `needed` and the frame had anything to show. Reports what
    /// the images hold, and starts the next frame.
    fn view_frame(&mut self, window: Option<Window>, dumping: bool) -> Option<(u32, u32, Vec<u8>)> {
        let d = self.gpu.device.clone();
        let frame = self.frames;
        let view = self.view.as_mut()?;
        let listed: Vec<String> = view
            .tiles
            .iter()
            .enumerate()
            .map(|(i, t)| format!("tile {i}: {}", t.label))
            .collect();
        let listed = listed.join("; ");
        let report = listed != view.listed || frame.is_multiple_of(REPORT_EVERY) || dumping;
        let draw = window.is_some() || dumping;
        let (w, h) = window.map_or(CANVAS, |w| (w.size.0.max(1), w.size.1.max(1)));
        let mut canvas = None;
        if !view.tiles.is_empty() && (draw || report) {
            // host work on the GPU thread: a stall only while a title thread waits for it
            let _busy = nativ64::stall::busy();
            let mut out = [0u8, 0, 0, 255].repeat(w as usize * h as usize);
            let cells = grid(view.tiles.len(), w, h);
            for (i, (t, cell)) in view.tiles.iter().zip(cells).enumerate() {
                let size = u64::from(t.width) * u64::from(t.height) * u64::from(t.bytes);
                // SAFETY: the submissions completed; the memory is host visible and holds
                // `size` bytes; unmapped before anything else maps it.
                unsafe {
                    let Ok(p) = d.map_memory(t.copy.memory, 0, size, vk::MemoryMapFlags::empty())
                    else {
                        continue;
                    };
                    let data = std::slice::from_raw_parts(p.cast::<u8>(), size as usize);
                    let stats = paint(
                        t.format,
                        t.bytes,
                        (t.width, t.height),
                        data,
                        &mut out,
                        w,
                        cell,
                    );
                    d.unmap_memory(t.copy.memory);
                    if report {
                        eprintln!("debug view: frame {frame} tile {i}: {}: {stats}", t.label);
                    }
                }
            }
            canvas = Some((w, h, out));
        }
        if view.tiles.is_empty() && frame.is_multiple_of(REPORT_EVERY) {
            eprintln!("debug view: frame {frame}: no pass matched, the title's image is shown");
        }
        view.listed = listed;
        view.spare.extend(view.tiles.drain(..).map(|t| t.copy));
        view.next = 0;
        view.run = None;
        view.span = None;
        view.gbuffer = (0, 0);
        view.reload();
        canvas
    }

    /// The debug view's part of a present: dumps its grid (`frame_N_view.png`) and shows it in
    /// the window. True when the title's own image must not be shown.
    pub(super) fn view_present(
        &mut self,
        window: Option<Window>,
        dump: Option<&std::path::Path>,
    ) -> bool {
        let Some((w, h, rgba)) = self.view_frame(window, dump.is_some()) else {
            return false;
        };
        if let Some(dir) = dump {
            let path = dir.join(format!("frame_{:05}_view.png", self.frames));
            if let Err(e) = write_png(&path, w, h, &rgba) {
                log_once(format!("cannot write {}: {e}", path.display()));
            }
        }
        let Some(win) = window else { return false };
        let Some(sc) = self.window_swapchain(win, vk::Format::R8G8B8A8_UNORM) else {
            return true;
        };
        if let Err(e) = sc.present_rgba(w, h, &rgba) {
            log_once(format!("debug view: present failed: {e}"));
        }
        true
    }
}

/// The rectangle (x, y, width, height) of each of `n` tiles in a `w` x `h` grid, row by row.
fn grid(n: usize, w: u32, h: u32) -> Vec<[u32; 4]> {
    if n == 0 {
        return Vec::new();
    }
    let cols = (1..).find(|c| c * c >= n).unwrap_or(1);
    let rows = n.div_ceil(cols);
    let (cw, ch) = (w / cols as u32, h / rows as u32);
    (0..n)
        .map(|i| [(i % cols) as u32 * cw, (i / cols) as u32 * ch, cw, ch])
        .collect()
}

/// The first three channels of a texel as numbers (a single channel fills all three), and
/// whether they are unbounded (floats and depth, shown scaled).
fn texel(format: vk::Format, t: &[u8]) -> ([f32; 3], bool) {
    use vk::Format as F;
    let u16_at = |i: usize| u16::from_le_bytes([t[i], t[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([t[i], t[i + 1], t[i + 2], t[i + 3]]);
    let h = |i: usize| match u16_at(i) {
        // `half` saturates infinities and NaN, which must be seen here
        v if v & 0x7c00 == 0x7c00 => f32::NAN,
        v => half(v),
    };
    let f = |i: usize| f32::from_bits(u32_at(i));
    let b = |i: usize| f32::from(t[i]) / 255.0;
    let n = |i: usize| f32::from(u16_at(i)) / 65535.0;
    let grey = |x: f32| [x; 3];
    match format {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::R8G8B8A8_UINT | F::R8G8B8A8_SNORM => {
            ([b(0), b(1), b(2)], false)
        }
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => ([b(2), b(1), b(0)], false),
        F::R8G8_UNORM => ([b(0), b(1), 0.0], false),
        F::R8_UNORM | F::R8_UINT => (grey(b(0)), false),
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => {
            let v = u32_at(0);
            let c = |s: u32| (v >> s & 0x3ff) as f32 / 1023.0;
            if format == F::A2B10G10R10_UNORM_PACK32 {
                ([c(0), c(10), c(20)], false)
            } else {
                ([c(20), c(10), c(0)], false)
            }
        }
        F::B10G11R11_UFLOAT_PACK32 => {
            let v = u32_at(0);
            let c = |x: u32, bits: u32| {
                // exponent all ones: infinity or NaN
                if x >> (bits - 5) == 31 {
                    f32::NAN
                } else {
                    small_float(x, bits)
                }
            };
            (
                [c(v & 0x7ff, 11), c(v >> 11 & 0x7ff, 11), c(v >> 22, 10)],
                true,
            )
        }
        F::E5B9G9R9_UFLOAT_PACK32 => {
            let v = u32_at(0);
            let scale = 2f32.powi((v >> 27) as i32 - 24);
            let c = |s: u32| (v >> s & 0x1ff) as f32 * scale;
            ([c(0), c(9), c(18)], true)
        }
        F::R16G16B16A16_SFLOAT => ([h(0), h(2), h(4)], true),
        F::R16G16_SFLOAT => ([h(0), h(2), 0.0], true),
        F::R16_SFLOAT => (grey(h(0)), true),
        F::R16G16B16A16_UNORM => ([n(0), n(2), n(4)], false),
        F::R16G16_UNORM => ([n(0), n(2), 0.0], false),
        F::R16_UNORM => (grey(n(0)), true),
        F::R32G32B32A32_SFLOAT => ([f(0), f(4), f(8)], true),
        F::R32G32_SFLOAT => ([f(0), f(4), 0.0], true),
        F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => (grey(f(0)), true),
        F::D16_UNORM | F::D16_UNORM_S8_UINT => (grey(n(0)), true),
        F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => {
            (grey((u32_at(0) & 0xff_ffff) as f32 / 16_777_215.0), true)
        }
        // anything else: its largest byte, to tell written from zero
        _ => (
            grey(f32::from(t.iter().copied().max().unwrap_or(0)) / 255.0),
            false,
        ),
    }
}

/// Draws the image `data` into `cell` of the canvas `out` (`stride` pixels wide), its shape
/// kept, one texel per pixel (nearest). Floats and depth are stretched from their smallest to
/// their largest value (with a 1/2.2 curve); a texel that is not finite shows magenta. Returns
/// what the texels sampled held.
fn paint(
    format: vk::Format,
    bytes: u32,
    (w, h): (u32, u32),
    data: &[u8],
    out: &mut [u8],
    stride: u32,
    [x0, y0, cw, ch]: [u32; 4],
) -> String {
    // the largest rectangle of the image's shape inside the cell
    let (dw, dh) = if u64::from(w) * u64::from(ch) > u64::from(h) * u64::from(cw) {
        (
            cw,
            (u64::from(h) * u64::from(cw) / u64::from(w.max(1))) as u32,
        )
    } else {
        (
            (u64::from(w) * u64::from(ch) / u64::from(h.max(1))) as u32,
            ch,
        )
    };
    let at = |x: u32, y: u32| {
        let sx = (u64::from(x) * u64::from(w) / u64::from(dw)) as usize;
        let sy = (u64::from(y) * u64::from(h) / u64::from(dh)) as usize;
        let i = (sy * w as usize + sx) * bytes as usize;
        texel(format, &data[i..i + bytes as usize])
    };
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut zero, mut bad, mut scaled) = (0u64, 0u64, false);
    for y in 0..dh {
        for x in 0..dw {
            let (c, unbounded) = at(x, y);
            scaled = unbounded;
            if c.iter().any(|v| !v.is_finite()) {
                bad += 1;
                continue;
            }
            zero += u64::from(c == [0.0; 3]);
            for v in c {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    let span = if hi > lo { hi - lo } else { 0.0 };
    for y in 0..dh {
        for x in 0..dw {
            let (c, _) = at(x, y);
            let rgb = if c.iter().any(|v| !v.is_finite()) {
                [255, 0, 255]
            } else {
                c.map(|v| {
                    let v = if !scaled {
                        v
                    } else if span > 0.0 {
                        ((v - lo) / span).powf(1.0 / 2.2)
                    } else {
                        // one value everywhere: black when zero, grey otherwise
                        if v == 0.0 {
                            0.0
                        } else {
                            0.5
                        }
                    };
                    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                })
            };
            let i = ((y0 + y) as usize * stride as usize + (x0 + x) as usize) * 4;
            out[i..i + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }
    }
    let total = u64::from(dw) * u64::from(dh);
    if total == bad {
        return format!("{total} texels sampled, all not finite");
    }
    format!("{total} texels sampled, {zero} zero, {bad} not finite, values {lo:e} to {hi:e}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectors_parse() {
        let (good, bad) = parse("gbuffer, gbuffer:1,depth,pass:812,pass:7:0,pipe:00ab:1");
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(
            good,
            [
                Selector::GBuffer(None),
                Selector::GBuffer(Some(1)),
                Selector::Depth,
                Selector::Pass(812, None),
                Selector::Pass(7, Some(0)),
                Selector::Pipe("00ab".into(), Some(1)),
            ]
        );
        let (good, bad) = parse("albedo,pass,pass:x,pass:1:y,pipe:,depth:1,pass:1:2:3,");
        assert!(good.is_empty(), "{good:?}");
        assert_eq!(bad.len(), 7);
    }

    #[test]
    fn passes_number_as_the_map_does() {
        let mut v = DebugView::new("depth".into());
        let run = |v: &mut DebugView, key: &[u64]| {
            if let Some(number) = v.starts_run(key) {
                v.run = Some(Run {
                    number,
                    key: key.to_vec(),
                    outputs: Vec::new(),
                    pipes: Vec::new(),
                });
            }
            v.run.as_ref().map(|r| r.number)
        };
        assert_eq!(run(&mut v, &[1, 2]), Some(0));
        assert_eq!(run(&mut v, &[1, 2]), Some(0));
        assert_eq!(run(&mut v, &[3]), Some(1));
        // A dispatch ends the run: the same attachments then start a new pass.
        v.run = None;
        assert_eq!(v.take(), 2);
        assert_eq!(run(&mut v, &[3]), Some(3));
    }

    #[test]
    fn a_gbuffer_needs_depth_and_several_targets() {
        assert_eq!(gbuffer_rank(4, false, 100), None);
        assert_eq!(gbuffer_rank(2, true, 100), None);
        assert!(gbuffer_rank(4, true, 100) > gbuffer_rank(3, true, 1000));
        assert!(gbuffer_rank(3, true, 1000) > gbuffer_rank(3, true, 100));
    }

    #[test]
    fn tiles_fill_a_grid() {
        assert_eq!(grid(1, 100, 60), [[0, 0, 100, 60]]);
        assert_eq!(
            grid(3, 100, 60),
            [[0, 0, 50, 30], [50, 0, 50, 30], [0, 30, 50, 30]]
        );
        assert_eq!(grid(2, 100, 60), [[0, 0, 50, 60], [50, 0, 50, 60]]);
        assert!(grid(0, 1, 1).is_empty());
    }

    #[test]
    fn floats_are_stretched_and_nan_is_magenta() {
        let data: Vec<u8> = [0.0f32, 0.5, 1000.0, f32::NAN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut out = vec![0u8; 16];
        let stats = paint(
            vk::Format::R32_SFLOAT,
            4,
            (4, 1),
            &data,
            &mut out,
            4,
            [0, 0, 4, 1],
        );
        assert_eq!(&out[0..3], [0, 0, 0]);
        assert_eq!(&out[8..11], [255, 255, 255]);
        assert_eq!(&out[12..15], [255, 0, 255]);
        assert!(stats.contains("1 zero, 1 not finite"), "{stats}");
    }

    #[test]
    fn packed_formats_decode() {
        let v = 0x3ffu32 | 0x200 << 10;
        let (c, unbounded) = texel(vk::Format::A2B10G10R10_UNORM_PACK32, &v.to_le_bytes());
        assert!(!unbounded && c[0] == 1.0 && c[2] == 0.0);
        let one = 0x3c0u32 | 0x3c0 << 11 | 0x1e0 << 22;
        let (c, _) = texel(vk::Format::B10G11R11_UFLOAT_PACK32, &one.to_le_bytes());
        assert_eq!(c, [1.0; 3]);
        let nan = 0x7e00u16.to_le_bytes();
        assert!(texel(vk::Format::R16_SFLOAT, &nan).0[0].is_nan());
    }

    #[test]
    fn a_chosen_pass_is_shown() {
        use super::super::replay::tests::{rtv, texture};
        use super::super::tests::gpu_or_skip;
        let Some(gpu) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&gpu);
        let tex = texture(8, 4, 28, 1);
        let handle = rtv(tex);
        b.view = Some(Box::new(DebugView::new("pass:0".into())));
        let clear = |color| Command::ClearRenderTarget {
            handle,
            view: crate::d3d12::descriptor::render_target_view(handle),
            color,
            rects: Vec::new(),
        };
        // Pass 0 is red, pass 1 clears it again: the view keeps what pass 0 left.
        b.execute(&[vec![clear([1.0, 0.0, 0.0, 0.0]), clear([0.0; 4])]]);
        let (w, h, rgba) = b.view_frame(None, true).expect("a grid");
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        assert_eq!(&rgba[0..4], [255, 0, 0, 255]);
        // The next frame starts over: nothing copied, the title's image is shown.
        assert!(b.view_frame(None, true).is_none());
    }
}
