//! What an offline replay (`crate::capture::replay`) needs of the backend: a mode that dumps
//! every frame and makes the whole-heap textures at once, the GPU-owned images put back, and
//! the hashes of the presented planes.

use super::capture::{depth_bytes, sub_len};
use super::log_once;
use super::replay::{global_barrier, mip_size, VkBackend};
use crate::capture::file::ImageCapture;
use crate::d3d12::command::Rect;
use ash::vk;
use std::sync::atomic::{AtomicBool, Ordering};

static REPLAY: AtomicBool = AtomicBool::new(false);

/// Switches this process to replay mode (there is no way back): every presented frame is
/// dumped when a dump directory is set, and the textures only a whole-heap shader could read
/// are all made in the first round, not 32 MiB a frame, so the first replayed frame has them.
pub fn enter_replay_mode() {
    REPLAY.store(true, Ordering::Relaxed);
}

pub fn replay_mode() -> bool {
    REPLAY.load(Ordering::Relaxed)
}

/// A presented plane as the live capture and the replay both hash it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneHash {
    pub format: String,
    pub width: u32,
    pub height: u32,
    /// The hash of the raw colour bytes (the one the `dump frame ... hash` lines print).
    pub hash: u64,
}

impl VkBackend<'_> {
    /// Replays only these passes, keeping all state commands. Numbering starts at zero
    /// for each call (one captured frame); there is no automatic dependency selection.
    pub fn select_replay_passes(&mut self, passes: &super::ReplayPasses) {
        self.replay_selection = Some(super::replay_select::ReplaySelection::new(passes.clone()));
        self.draw.pipelines.synchronous();
    }

    /// Pipeline variants attempted (including refusals) and successfully compiled.
    pub fn replay_pipeline_counts(&self) -> (usize, usize) {
        (self.draw.pipelines.len(), self.draw.pipelines.built())
    }

    /// Sets the presented-frame count, so that the replayed frame carries the number it had
    /// live (dump names, `NATIV64_DUMP_DRAWS`).
    pub fn set_frames(&mut self, frames: u64) {
        self.frames = frames;
        if let Some(t) = self.times.as_mut() {
            t.set_frames(frames);
        }
    }

    /// Maps the next presented frame pass by pass (`NATIV64_PASS_MAP`, which must be set):
    /// `text` is what an arm file holds (pass numbers or `all`).
    pub fn arm_pass_map(&mut self, text: &str) {
        self.pass_map_arm_now(text);
    }

    /// The hash of each plane's colour image, None for a plane with none.
    pub fn plane_hashes(&mut self, planes: &[(usize, Option<Rect>)]) -> Vec<Option<PlaneHash>> {
        planes
            .iter()
            .map(|&(res, _)| {
                self.read_back(res).map(|rb| PlaneHash {
                    format: format!("{:?}", rb.format),
                    width: rb.width,
                    height: rb.height,
                    hash: super::present::hash64(&rb.bytes),
                })
            })
            .collect()
    }

    /// Puts a captured GPU-owned image back: the image of the resource is made as a draw
    /// would make it (or kept when it is there with the same description), every captured
    /// subresource is copied in, and the image is marked as the GPU's.
    pub fn restore_image(&mut self, cap: &ImageCapture) -> Result<(), String> {
        let h = &cap.header;
        let total: u64 = cap
            .subs
            .iter()
            .map(|s| (s.data.len() as u64).next_multiple_of(16))
            .sum();
        if total == 0 {
            return Err(format!("image {:#x} has no data", h.obj));
        }
        let g = self.gpu;
        let d = &g.device;
        // SAFETY: the buffer and its memory are destroyed before returning; the copy has
        // completed when `submit_once` returns.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(total)
                        .usage(vk::BufferUsageFlags::TRANSFER_SRC),
                    None,
                )
                .map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = g.memory_type(req.memory_type_bits, flags).and_then(|ty| {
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
                return Err("no host-visible memory for the image upload".into());
            };
            let result = match d.bind_buffer_memory(buffer, memory, 0) {
                Ok(()) => self.restore_image_with(cap, buffer, memory, total),
                Err(e) => Err(format!("vkBindBufferMemory: {e}")),
            };
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            result
        }
    }

    /// # Safety
    /// `buffer` is a `TRANSFER_SRC` buffer of `total` bytes bound to the host-visible,
    /// coherent `memory`.
    unsafe fn restore_image_with(
        &mut self,
        cap: &ImageCapture,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        total: u64,
    ) -> Result<(), String> {
        let h = &cap.header;
        let g = self.gpu;
        let d = &g.device;
        let p = d
            .map_memory(memory, 0, total, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("vkMapMemory: {e}"))?;
        let mut offsets = Vec::with_capacity(cap.subs.len());
        let mut at = 0usize;
        for s in &cap.subs {
            std::ptr::copy_nonoverlapping(s.data.as_ptr(), p.cast::<u8>().add(at), s.data.len());
            offsets.push(at);
            at += s.data.len().next_multiple_of(16);
        }
        d.unmap_memory(memory);

        let res = h.obj;
        let reuse = matches!(self.images.get(&res), Some(Some(t)) if t.desc == h.desc);
        let mut failure = None;
        let done = g.submit_once(|d, cb| {
            if !reuse {
                if let Some(Some(old)) = self.images.remove(&res) {
                    self.draw.forget_image(res);
                    self.tex.rewrite_res(res);
                    self.destroy(old);
                }
                let made = self.make_image(d, cb, h.desc, h.address);
                self.images.insert(res, made);
            }
            let Some(Some(t)) = self.images.get_mut(&res) else {
                failure = Some(format!("no image could be made for {res:#x}"));
                return;
            };
            if t.info.format.as_raw() != h.format {
                log_once(format!(
                    "replay: image {res:#x} is {:?}, the capture has format {}",
                    t.info.format, h.format
                ));
            }
            let img = t.img();
            let mut copies = Vec::new();
            for (s, &off) in cap.subs.iter().zip(&offsets) {
                let aspect = vk::ImageAspectFlags::from_raw(s.aspect);
                if s.mip >= img.mips || s.layer >= img.layers {
                    failure = Some(format!("image {res:#x}: subresource out of range"));
                    return;
                }
                let (w, hh, dd) = (
                    mip_size(img.width, s.mip),
                    mip_size(img.height, s.mip),
                    mip_size(img.depth, s.mip),
                );
                let bytes = match aspect {
                    vk::ImageAspectFlags::DEPTH => depth_bytes(img.info.format),
                    vk::ImageAspectFlags::STENCIL => 1,
                    _ => img.info.bytes,
                };
                let want = sub_len(img.info.compressed, w, hh, dd, bytes);
                if want != s.data.len() as u64 {
                    failure = Some(format!(
                        "image {res:#x}: a subresource has {} bytes, the image wants {want}",
                        s.data.len()
                    ));
                    return;
                }
                copies.push(vk::BufferImageCopy {
                    buffer_offset: off as u64,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: s.mip,
                        base_array_layer: s.layer,
                        layer_count: 1,
                    },
                    image_extent: vk::Extent3D {
                        width: w,
                        height: hh,
                        depth: dd,
                    },
                    ..Default::default()
                });
            }
            // SAFETY: `cb` is recording; the image is in GENERAL and outlives the submission.
            d.cmd_copy_buffer_to_image(cb, buffer, img.image, vk::ImageLayout::GENERAL, &copies);
            global_barrier(d, cb);
            t.gpu_owned = true;
            t.uploaded = None;
        });
        if failure.is_none() && done.is_ok() {
            // the depth plane now holds the newest data, whatever its colour twin held
            self.set_behind(res, super::twin::Behind::Colour);
            // the capture holds what the GPU wrote: a placed view at this address reads it too
            self.own(res);
        }
        if let Some(f) = failure {
            return Err(f);
        }
        done.map_err(|e| format!("image upload: {e}"))
    }
}
