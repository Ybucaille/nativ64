//! Swapchain on a host window (`RawSurface`): FIFO, two frames in flight, recreated on resize,
//! `OUT_OF_DATE` and `SUBOPTIMAL`. G2.2 only clears and presents; replaying real frames comes
//! with G3. A `Swapchain` borrows its `Gpu` and must be dropped before the window is destroyed.

use super::refusals::{Refusals, Step, Why};
use super::{vk_try, Gpu, Result, VkError};
use ash::{khr, vk};
use nativ64::windowing::{self, RawSurface, SurfaceState};
use std::time::Instant;

const FRAMES: usize = 2;

/// How long an acquire waits for an image, and how long once several in a row gave none: a
/// frozen window must not slow the title down.
const ACQUIRE_NS: u64 = 100_000_000;
const ACQUIRE_FROZEN_NS: u64 = 5_000_000;

fn acquire_timeout(refused_in_a_row: u64) -> u64 {
    if refused_in_a_row < 3 {
        ACQUIRE_NS
    } else {
        ACQUIRE_FROZEN_NS
    }
}

struct Frame {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    acquire: vk::Semaphore,
}

pub struct Swapchain<'g> {
    gpu: &'g Gpu,
    wl_fn: khr::wayland_surface::Instance,
    surf_fn: khr::surface::Instance,
    sc_fn: khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    /// One per swapchain image: signalled by the submit, waited by the present.
    render_done: Vec<vk::Semaphore>,
    frames: Vec<Frame>,
    cur: usize,
    /// The size the window wants (used when the surface does not dictate one).
    want: (u32, u32),
    stale: bool,
    /// The next rebuild must not inherit the old swapchain's images.
    fresh: bool,
    /// The next `follow_window` replaces the host window and its surface.
    renew: bool,
    /// The host said the window is on a screen.
    visible: bool,
    refusals: Refusals,
    source_srgb: bool,
    /// One host-visible upload buffer per frame in flight (`present_rgba`).
    stages: Vec<Option<Stage>>,
}

/// A mapped transfer-source buffer.
struct Stage {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    cap: usize,
}

/// Keep the blit's transfer functions balanced: UNORM to UNORM, sRGB to sRGB.
/// The display receives the title's encoded values in the sRGB nonlinear colour space.
/// The opposite encoding is only a fallback of `pick_format_or_opposite`, which warns.
fn pick_format(
    offered: &[vk::SurfaceFormatKHR],
    source_srgb: bool,
) -> Option<vk::SurfaceFormatKHR> {
    let order = if source_srgb {
        [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB]
    } else {
        [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM]
    };
    order.iter().find_map(|f| {
        offered
            .iter()
            .find(|o| o.format == *f && o.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .copied()
    })
}

/// `pick_format`, else the opposite encoding when the surface offers nothing else of 8 bits
/// (the brightness is then off, which is better than no picture at all; logged once).
fn pick_format_or_opposite(
    offered: &[vk::SurfaceFormatKHR],
    source_srgb: bool,
) -> Option<vk::SurfaceFormatKHR> {
    pick_format(offered, source_srgb).or_else(|| {
        let f = pick_format(offered, !source_srgb)?;
        super::log_once(format!(
            "the surface offers no {} 8-bit format: presenting through {:?}, brightness will differ",
            if source_srgb { "sRGB" } else { "UNORM" },
            f.format
        ));
        Some(f)
    })
}

/// The extent to use: the surface's own when it has one, else the requested size clamped to
/// what the surface allows.
fn pick_extent(caps: &vk::SurfaceCapabilitiesKHR, want: (u32, u32)) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX {
        return caps.current_extent;
    }
    vk::Extent2D {
        width: want
            .0
            .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: want
            .1
            .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    }
}

impl Gpu {
    /// A swapchain on the window behind `surface`, `size` being the client size to use while
    /// the compositor leaves the choice to us. Fails when the instance or device lacks the
    /// window-system extensions or the queue cannot present to this surface.
    pub fn create_swapchain(&self, surface: RawSurface, size: (u32, u32)) -> Result<Swapchain<'_>> {
        self.create_swapchain_for_format(surface, size, vk::Format::R8G8B8A8_UNORM)
    }

    pub(super) fn create_swapchain_for_format(
        &self,
        surface: RawSurface,
        size: (u32, u32),
        source: vk::Format,
    ) -> Result<Swapchain<'_>> {
        if !self.wsi_instance || !self.wsi_device {
            return Err(VkError::NoDevice(
                "no VK_KHR_surface/wayland_surface/swapchain on this Vulkan setup".into(),
            ));
        }
        let wl_fn = khr::wayland_surface::Instance::new(&self.entry, &self.instance);
        let surf_fn = khr::surface::Instance::new(&self.entry, &self.instance);
        let sc_fn = khr::swapchain::Device::new(&self.instance, &self.device);
        let surface = create_surface(&wl_fn, surface)?;
        let mut sc = Swapchain {
            gpu: self,
            wl_fn,
            surf_fn,
            sc_fn,
            surface,
            swapchain: vk::SwapchainKHR::null(),
            format: vk::SurfaceFormatKHR::default(),
            extent: vk::Extent2D::default(),
            images: Vec::new(),
            render_done: Vec::new(),
            frames: Vec::new(),
            cur: 0,
            want: size,
            stale: true,
            fresh: false,
            renew: false,
            visible: false,
            refusals: Refusals::default(),
            source_srgb: super::format::is_srgb(source),
            stages: (0..FRAMES).map(|_| None).collect(),
        };
        // From here `Drop` cleans up whatever exists.
        sc.check_support()?;
        sc.create_frames()?;
        sc.rebuild()?;
        Ok(sc)
    }
}

fn create_surface(
    wl_fn: &khr::wayland_surface::Instance,
    raw: RawSurface,
) -> Result<vk::SurfaceKHR> {
    let RawSurface::Wayland { display, surface } = raw;
    let info = vk::WaylandSurfaceCreateInfoKHR::default()
        .display(display.cast())
        .surface(surface.cast());
    // SAFETY: the pointers come from a live `RawSurface` (contract of `surface()`).
    vk_try("vkCreateWaylandSurfaceKHR", unsafe {
        wl_fn.create_wayland_surface(&info, None)
    })
}

/// A failed present as a refusal reason.
fn why(e: &VkError) -> Why {
    match *e {
        VkError::Vk(_, vk::Result::ERROR_SURFACE_LOST_KHR) => Why::SurfaceLost,
        VkError::Vk(call, r) => Why::Failed(call, r),
        _ => Why::Other,
    }
}

impl Swapchain<'_> {
    fn check_support(&self) -> Result<()> {
        let g = self.gpu;
        // SAFETY: valid handles.
        let ok = unsafe {
            self.surf_fn
                .get_physical_device_surface_support(g.phys, g.queue_family, self.surface)
        };
        if !vk_try("vkGetPhysicalDeviceSurfaceSupportKHR", ok)? {
            return Err(VkError::NoDevice(
                "the queue family cannot present to this window".into(),
            ));
        }
        Ok(())
    }

    /// Follow the host window `hwnd` this swapchain presents to; call it before each present.
    /// Replaces the window when the refused presents asked for it. False when it cannot take a
    /// picture now (hidden by the title, or not configured yet): skip the present.
    pub fn follow_window(&mut self, hwnd: usize) -> bool {
        if std::mem::take(&mut self.renew) {
            // The Vulkan objects go before the host surface they stand on.
            self.drop_surface();
            if !windowing::renew_window_surface(hwnd) {
                eprintln!("nativ64-gpu: the host window cannot be replaced: same surface again");
            }
        }
        self.visible = match windowing::window_surface_state(hwnd) {
            SurfaceState::Hidden => return false,
            SurfaceState::Waiting => {
                // At the start this is the normal order of things: no line, no count.
                if self.refusals.in_a_row() > 0 {
                    self.refused(Why::NotConfigured);
                }
                return false;
            }
            SurfaceState::Ready { visible } => visible,
        };
        if self.surface == vk::SurfaceKHR::null() {
            let Some(raw) = windowing::window_surface(hwnd) else {
                return false;
            };
            match create_surface(&self.wl_fn, raw) {
                Ok(s) => self.surface = s,
                Err(e) => {
                    self.refused(why(&e));
                    return false;
                }
            }
            if let Err(e) = self.check_support() {
                self.refused(why(&e));
                self.drop_surface();
                return false;
            }
        }
        true
    }

    /// Destroy the swapchain and its Vulkan surface; `follow_window` makes the next ones.
    fn drop_surface(&mut self) {
        // SAFETY: the device is idle; both handles are this swapchain's (null is ignored).
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            self.sc_fn.destroy_swapchain(self.swapchain, None);
            self.surf_fn.destroy_surface(self.surface, None);
        }
        self.swapchain = vk::SwapchainKHR::null();
        self.surface = vk::SurfaceKHR::null();
        self.images.clear();
        self.stale = true;
    }

    /// Count a refused present, log it (rate limited) and plan what cures it.
    fn refused(&mut self, why: Why) {
        let (line, step) = self.refusals.refused(why, Instant::now(), self.visible);
        if let Some(line) = line {
            let memory = self
                .gpu
                .local_memory()
                .map_or(String::new(), |(used, all)| {
                    format!("; device memory {} of {} MiB", used >> 20, all >> 20)
                });
            eprintln!(
                "nativ64-gpu: {line} (window {}x{}, {} images, visible: {}{memory})",
                self.extent.width,
                self.extent.height,
                self.images.len(),
                self.visible
            );
        }
        match step {
            Step::Nothing => {}
            Step::NewSwapchain => (self.stale, self.fresh) = (true, true),
            Step::NewSurface => self.renew = true,
        }
    }

    fn create_frames(&mut self) -> Result<()> {
        let d = &self.gpu.device;
        for _ in 0..FRAMES {
            // SAFETY: plain creations on a valid device; `Drop` destroys what was pushed.
            unsafe {
                let pool = vk_try(
                    "vkCreateCommandPool",
                    d.create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                            .queue_family_index(self.gpu.queue_family),
                        None,
                    ),
                )?;
                let mut f = Frame {
                    pool,
                    cb: vk::CommandBuffer::null(),
                    fence: vk::Fence::null(),
                    acquire: vk::Semaphore::null(),
                };
                let r = (|| {
                    f.cb = vk_try(
                        "vkAllocateCommandBuffers",
                        d.allocate_command_buffers(
                            &vk::CommandBufferAllocateInfo::default()
                                .command_pool(pool)
                                .command_buffer_count(1),
                        ),
                    )?[0];
                    f.fence = vk_try(
                        "vkCreateFence",
                        d.create_fence(
                            &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                            None,
                        ),
                    )?;
                    f.acquire = vk_try(
                        "vkCreateSemaphore",
                        d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None),
                    )?;
                    Ok(())
                })();
                self.frames.push(f);
                r?;
            }
        }
        Ok(())
    }

    /// (Re)create the swapchain for the current surface state. `false` when the surface has
    /// no area at the moment (nothing to render to).
    fn rebuild(&mut self) -> Result<bool> {
        let g = self.gpu;
        // SAFETY: queries and creations on valid handles; the old swapchain is retired through
        // `old_swapchain` and destroyed once the device is idle.
        unsafe {
            let caps = vk_try(
                "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
                self.surf_fn
                    .get_physical_device_surface_capabilities(g.phys, self.surface),
            )?;
            let extent = pick_extent(&caps, self.want);
            if extent.width == 0 || extent.height == 0 {
                return Ok(false);
            }
            let formats = vk_try(
                "vkGetPhysicalDeviceSurfaceFormatsKHR",
                self.surf_fn
                    .get_physical_device_surface_formats(g.phys, self.surface),
            )?;
            let format = pick_format_or_opposite(&formats, self.source_srgb).ok_or_else(|| {
                VkError::NoDevice(
                    "the surface offers no 8-bit RGBA/BGRA format with matching transfer function"
                        .into(),
                )
            })?;
            let mut count = caps.min_image_count + 1;
            if caps.max_image_count != 0 {
                count = count.min(caps.max_image_count);
            }
            let alpha = if caps
                .supported_composite_alpha
                .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
            {
                vk::CompositeAlphaFlagsKHR::OPAQUE
            } else {
                // The lowest bit that is set.
                vk::CompositeAlphaFlagsKHR::from_raw(
                    1 << caps.supported_composite_alpha.as_raw().trailing_zeros(),
                )
            };
            let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
            if !caps.supported_usage_flags.contains(usage) {
                return Err(VkError::NoDevice(
                    "the surface cannot be a transfer/colour target".into(),
                ));
            }
            if std::mem::take(&mut self.fresh) {
                let _ = g.device.device_wait_idle();
                self.sc_fn.destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
            let old = self.swapchain;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(usage)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(vk::PresentModeKHR::FIFO)
                .clipped(true)
                .old_swapchain(old);
            let _ = g.device.device_wait_idle();
            let new = vk_try(
                "vkCreateSwapchainKHR",
                self.sc_fn.create_swapchain(&info, None),
            );
            if old != vk::SwapchainKHR::null() {
                self.sc_fn.destroy_swapchain(old, None);
            }
            self.swapchain = vk::SwapchainKHR::null();
            self.swapchain = new?;
            self.format = format;
            self.extent = extent;
            self.images = vk_try(
                "vkGetSwapchainImagesKHR",
                self.sc_fn.get_swapchain_images(self.swapchain),
            )?;
            for s in self.render_done.drain(..) {
                g.device.destroy_semaphore(s, None);
            }
            for _ in 0..self.images.len() {
                let s = vk_try(
                    "vkCreateSemaphore",
                    g.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None),
                )?;
                self.render_done.push(s);
            }
        }
        self.stale = false;
        self.refusals.rebuilt();
        Ok(true)
    }

    /// After a failed submission: a fence nothing will signal and a semaphore nothing waited for.
    /// The next present in this slot would wait for ever on the first.
    fn renew_frame(&mut self, fi: usize) -> Result<()> {
        let d = &self.gpu.device;
        // SAFETY: the device is idle, so nothing uses the slot's old objects.
        unsafe {
            let _ = d.device_wait_idle();
            let signaled = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let fence = vk_try("vkCreateFence", d.create_fence(&signaled, None))?;
            d.destroy_fence(std::mem::replace(&mut self.frames[fi].fence, fence), None);
            let acquire = vk_try(
                "vkCreateSemaphore",
                d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None),
            )?;
            d.destroy_semaphore(
                std::mem::replace(&mut self.frames[fi].acquire, acquire),
                None,
            );
        }
        Ok(())
    }

    /// Rebuild when the presented resource changes its transfer function.
    pub(super) fn set_source_format(&mut self, source: vk::Format) {
        let srgb = super::format::is_srgb(source);
        if self.source_srgb != srgb {
            self.source_srgb = srgb;
            self.stale = true;
        }
    }

    /// Tell the swapchain the window's client size (used when the surface leaves it to us).
    pub fn resize(&mut self, w: u32, h: u32) {
        if self.want != (w, h) {
            self.want = (w, h);
            self.stale = true;
        }
    }

    /// Current image size.
    pub fn extent(&self) -> (u32, u32) {
        (self.extent.width, self.extent.height)
    }

    /// Format of the swapchain images.
    pub fn format(&self) -> vk::Format {
        self.format.format
    }

    /// Acquire an image and show `rgba` (`w` x `h`, 4 bytes a pixel, R first, tightly packed)
    /// in its top-left corner, black elsewhere. `Ok(false)` as for `present_clear`.
    pub fn present_rgba(&mut self, w: u32, h: u32, rgba: &[u8]) -> Result<bool> {
        let need = (w as usize) * (h as usize) * 4;
        if w == 0 || h == 0 || rgba.len() < need {
            return Ok(false);
        }
        let g = self.gpu;
        let fi = self.cur;
        let d = &g.device;
        // SAFETY: the frame's fence guards the buffer: nothing reads it once it is signalled.
        unsafe {
            vk_try(
                "vkWaitForFences",
                super::device::wait_fence(d, self.frames[fi].fence, "a frame"),
            )?;
            if self.stages[fi].as_ref().is_none_or(|s| s.cap < need) {
                if let Some(old) = self.stages[fi].take() {
                    d.destroy_buffer(old.buffer, None);
                    d.free_memory(old.memory, None);
                }
                let buffer = vk_try(
                    "vkCreateBuffer",
                    d.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(need as u64)
                            .usage(vk::BufferUsageFlags::TRANSFER_SRC),
                        None,
                    ),
                )?;
                let req = d.get_buffer_memory_requirements(buffer);
                let flags =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let Some(ty) = g.memory_type(req.memory_type_bits, flags) else {
                    d.destroy_buffer(buffer, None);
                    return Err(VkError::NoMemoryType);
                };
                let memory = match d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        d.destroy_buffer(buffer, None);
                        return Err(VkError::Vk("vkAllocateMemory", e));
                    }
                };
                let mapped = d.bind_buffer_memory(buffer, memory, 0).and_then(|_| {
                    d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                });
                match mapped {
                    Ok(p) => {
                        self.stages[fi] = Some(Stage {
                            buffer,
                            memory,
                            ptr: p.cast(),
                            cap: need,
                        })
                    }
                    Err(e) => {
                        d.destroy_buffer(buffer, None);
                        d.free_memory(memory, None);
                        return Err(VkError::Vk("staging", e));
                    }
                }
            }
        }
        let st = self.stages[fi].as_ref().expect("stage");
        let bgra = matches!(
            self.format.format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        );
        // SAFETY: the mapping holds at least `need` bytes and is not in use (fence waited).
        let dst = unsafe { std::slice::from_raw_parts_mut(st.ptr, need) };
        if bgra {
            for k in (0..need).step_by(4) {
                dst[k..k + 4].copy_from_slice(&[rgba[k + 2], rgba[k + 1], rgba[k], rgba[k + 3]]);
            }
        } else {
            dst.copy_from_slice(&rgba[..need]);
        }
        let buffer = st.buffer;
        self.present_with(|d, cb, image, range, extent| {
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: w.min(extent.width),
                    height: h.min(extent.height),
                    depth: 1,
                })
                .buffer_row_length(w);
            // SAFETY: `cb` is recording; `image` is in TRANSFER_DST_OPTIMAL.
            unsafe {
                d.cmd_clear_color_image(
                    cb,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: [0.0; 4] },
                    &[range],
                );
                let _ = &range;
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                d.cmd_copy_buffer_to_image(
                    cb,
                    buffer,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
        })
    }

    /// Acquire an image and scale `src` (`w` x `h`, its first mip and layer, in `GENERAL` layout,
    /// written by earlier submissions on the queue) over all of it. `Ok(false)` as for
    /// `present_clear`. The swapchain follows the encoding of `format`, the source's (sRGB to
    /// sRGB, UNORM to UNORM), so the blit keeps the bytes. Submissions after it may write
    /// `src` again: they wait for the blit's read.
    pub fn present_image(
        &mut self,
        src: vk::Image,
        format: vk::Format,
        w: u32,
        h: u32,
    ) -> Result<bool> {
        if w == 0 || h == 0 {
            return Ok(false);
        }
        self.set_source_format(format);
        self.present_with(|d, cb, image, _range, extent| {
            let layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1);
            let corner = |x: u32, y: u32| vk::Offset3D {
                x: x as i32,
                y: y as i32,
                z: 1,
            };
            let region = vk::ImageBlit::default()
                .src_subresource(layers)
                .src_offsets([vk::Offset3D::default(), corner(w, h)])
                .dst_subresource(layers)
                .dst_offsets([vk::Offset3D::default(), corner(extent.width, extent.height)]);
            let filter = if (w, h) == (extent.width, extent.height) {
                vk::Filter::NEAREST
            } else {
                vk::Filter::LINEAR
            };
            // SAFETY: `cb` is recording; `image` is in TRANSFER_DST_OPTIMAL; `src` stays alive
            // until the frame's fence (the caller's renderer retires images at its own waits).
            unsafe {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                d.cmd_blit_image(
                    cb,
                    src,
                    vk::ImageLayout::GENERAL,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                    filter,
                );
                // The renderer's next batch rewrites `src`: its commands wait for this read.
                let after = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[after],
                    &[],
                    &[],
                );
            }
        })
    }

    /// Acquire an image, clear it to `rgba` (each 0..1), present it. `Ok(false)` when nothing
    /// was presented (zero-sized window, or no image became available in time because the
    /// compositor is not consuming frames); such refusals are counted, logged and, when they go
    /// on, answered by a new swapchain, then a new window (`refusals.rs`).
    pub fn present_clear(&mut self, rgba: [f32; 4]) -> Result<bool> {
        self.present_with(|d, cb, image, range, _| {
            // SAFETY: `cb` is recording and `image` is in TRANSFER_DST_OPTIMAL.
            unsafe {
                d.cmd_clear_color_image(
                    cb,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: rgba },
                    &[range],
                )
            }
        })
    }

    /// Acquire an image, let `record` write it (it arrives in `TRANSFER_DST_OPTIMAL`, with its
    /// subresource range, its extent and the command buffer recording), present it. `Ok(false)` as for
    /// `present_clear`.
    pub fn present_with<F>(&mut self, record: F) -> Result<bool>
    where
        F: FnOnce(
            &ash::Device,
            vk::CommandBuffer,
            vk::Image,
            vk::ImageSubresourceRange,
            vk::Extent2D,
        ),
    {
        let r = self.try_present(record);
        match &r {
            Ok(None) => {
                if let Some(line) = self.refusals.accepted(self.images.len(), Instant::now()) {
                    eprintln!("nativ64-gpu: {line}");
                }
            }
            Ok(Some(w)) => self.refused(*w),
            Err(e) => {
                // An image may be acquired and lost: only a new swapchain has it again.
                self.stale = true;
                self.refused(why(e));
            }
        }
        r.map(|refused| refused.is_none())
    }

    /// `present_with` without the bookkeeping: why nothing was presented, or None.
    fn try_present<F>(&mut self, record: F) -> Result<Option<Why>>
    where
        F: FnOnce(
            &ash::Device,
            vk::CommandBuffer,
            vk::Image,
            vk::ImageSubresourceRange,
            vk::Extent2D,
        ),
    {
        let g = self.gpu;
        let d = &g.device;
        let fi = self.cur;
        // SAFETY: handles belong to this swapchain/device; the queue is used under its mutex;
        // the frame's fence guards reuse of its command buffer and acquire semaphore.
        unsafe {
            let t = std::time::Instant::now();
            vk_try(
                "vkWaitForFences",
                super::device::wait_fence(d, self.frames[fi].fence, "a frame"),
            )?;
            super::profile::present_step(super::profile::PresentStep::Fence, t);
            let t = std::time::Instant::now();
            let mut tries = 0;
            let index = loop {
                if self.stale && !self.rebuild()? {
                    return Ok(Some(Why::NoArea));
                }
                let r = self.sc_fn.acquire_next_image(
                    self.swapchain,
                    acquire_timeout(self.refusals.in_a_row()),
                    self.frames[fi].acquire,
                    vk::Fence::null(),
                );
                match r {
                    Ok((i, suboptimal)) => {
                        // Use this image, then rebuild for the next frame.
                        self.stale |= suboptimal;
                        break i;
                    }
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR) if tries < 3 => {
                        tries += 1;
                        self.stale = true;
                    }
                    Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                        return Ok(Some(Why::NoImage))
                    }
                    Err(e) => return Err(VkError::Vk("vkAcquireNextImageKHR", e)),
                }
            };
            super::profile::present_step(super::profile::PresentStep::Acquire, t);
            let image = self.images[index as usize];
            let f = &self.frames[fi];
            vk_try(
                "vkResetCommandBuffer",
                d.reset_command_buffer(f.cb, vk::CommandBufferResetFlags::empty()),
            )?;
            vk_try(
                "vkBeginCommandBuffer",
                d.begin_command_buffer(
                    f.cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ),
            )?;
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let barrier = |old, new, src, dst| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(old)
                    .new_layout(new)
                    .src_access_mask(src)
                    .dst_access_mask(dst)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)
            };
            d.cmd_pipeline_barrier(
                f.cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
            );
            record(d, f.cb, image, range, self.extent);
            d.cmd_pipeline_barrier(
                f.cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                )],
            );
            vk_try("vkEndCommandBuffer", d.end_command_buffer(f.cb))?;
            let waits = [f.acquire];
            let stages = [vk::PipelineStageFlags::TRANSFER];
            let cbs = [f.cb];
            let signals = [self.render_done[index as usize]];
            let sub = [vk::SubmitInfo::default()
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&cbs)
                .signal_semaphores(&signals)];
            // the kernel checks every userptr import of the device at each submission: no remap
            // of the title's pages across this one (taken before the queue lock, as `execute`)
            let remaps = crate::xmem::gpu_submission();
            let q = g.queue.lock().unwrap();
            vk_try("vkResetFences", d.reset_fences(&[f.fence]))?;
            if let Err(e) = d.queue_submit(*q, &sub, f.fence) {
                drop(q);
                self.renew_frame(fi)?;
                return Err(VkError::Vk("vkQueueSubmit", e));
            }
            drop(remaps);
            let chains = [self.swapchain];
            let indices = [index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&signals)
                .swapchains(&chains)
                .image_indices(&indices);
            let t = std::time::Instant::now();
            let r = self.sc_fn.queue_present(*q, &present);
            super::profile::present_step(super::profile::PresentStep::Queue, t);
            match r {
                Ok(suboptimal) => self.stale |= suboptimal,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.stale = true,
                Err(e) => return vk_try("vkQueuePresentKHR", Err(e)),
            }
        }
        self.cur = (fi + 1) % FRAMES;
        Ok(None)
    }
}

impl Drop for Swapchain<'_> {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        // SAFETY: the device is idle first; every handle was created by this swapchain.
        unsafe {
            let _ = d.device_wait_idle();
            for s in self.render_done.drain(..) {
                d.destroy_semaphore(s, None);
            }
            for s in self.stages.drain(..).flatten() {
                d.destroy_buffer(s.buffer, None);
                d.free_memory(s.memory, None);
            }
            for f in self.frames.drain(..) {
                if f.acquire != vk::Semaphore::null() {
                    d.destroy_semaphore(f.acquire, None);
                }
                if f.fence != vk::Fence::null() {
                    d.destroy_fence(f.fence, None);
                }
                d.destroy_command_pool(f.pool, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.sc_fn.destroy_swapchain(self.swapchain, None);
            }
            self.surf_fn.destroy_surface(self.surface, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(f: vk::Format) -> vk::SurfaceFormatKHR {
        vk::SurfaceFormatKHR {
            format: f,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }
    }

    #[test]
    fn format_preference() {
        let offered = [
            fmt(vk::Format::R8G8B8A8_SRGB),
            fmt(vk::Format::R8G8B8A8_UNORM),
            fmt(vk::Format::R16G16B16A16_SFLOAT),
        ];
        assert_eq!(
            pick_format(&offered, false).unwrap().format,
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            pick_format(&offered[..1], true).unwrap().format,
            vk::Format::R8G8B8A8_SRGB
        );
        assert!(pick_format(&offered[2..], false).is_none());
        assert!(pick_format(&offered[..1], false).is_none());
        assert!(pick_format(&offered[1..2], true).is_none());
        assert_eq!(
            pick_format_or_opposite(&offered[..1], false)
                .unwrap()
                .format,
            vk::Format::R8G8B8A8_SRGB
        );
        assert_eq!(
            pick_format_or_opposite(&offered[1..2], true)
                .unwrap()
                .format,
            vk::Format::R8G8B8A8_UNORM
        );
        assert!(pick_format_or_opposite(&offered[2..], true).is_none());
        let mut wrong_space = fmt(vk::Format::B8G8R8A8_UNORM);
        wrong_space.color_space = vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
        assert!(pick_format(&[wrong_space], false).is_none());
    }

    #[test]
    fn a_frozen_window_costs_the_title_little() {
        assert_eq!(acquire_timeout(0), ACQUIRE_NS);
        // 100 refusals: under a second of waiting in all
        assert!((0..100).map(acquire_timeout).sum::<u64>() < 1_000_000_000);
    }

    #[test]
    fn a_lost_surface_is_told_from_other_failures() {
        let e = |r| why(&VkError::Vk("vkAcquireNextImageKHR", r));
        assert_eq!(e(vk::Result::ERROR_SURFACE_LOST_KHR), Why::SurfaceLost);
        assert_eq!(
            e(vk::Result::ERROR_OUT_OF_DATE_KHR),
            Why::Failed("vkAcquireNextImageKHR", vk::Result::ERROR_OUT_OF_DATE_KHR)
        );
        assert_eq!(why(&VkError::NoMemoryType), Why::Other);
    }

    #[test]
    fn extent_choice() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            min_image_extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            max_image_extent: vk::Extent2D {
                width: 4096,
                height: 4096,
            },
            ..Default::default()
        };
        let e = pick_extent(&caps, (640, 99999));
        assert_eq!((e.width, e.height), (640, 4096));
        caps.current_extent = vk::Extent2D {
            width: 800,
            height: 600,
        };
        let e = pick_extent(&caps, (640, 480));
        assert_eq!((e.width, e.height), (800, 600));
    }
}
