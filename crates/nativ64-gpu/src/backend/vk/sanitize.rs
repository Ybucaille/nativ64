//! GPU-only copy and sanitization before an indirect call. Scratch is an arena of device
//! local buffers, never mapped, grown on demand and reused after the submission fence.
//! Live allocations, including Vulkan padding, are capped at 64 MiB and share the image budget.

use super::indirect::{Indirect, Kind};
use super::{Gpu, VkError};
use crate::shader::spirv::indirect::{indirect_sanitize_cs, Shape, GROUP, PUSH_BYTES};
use ash::vk;

const SCRATCH_BLOCK: u64 = 1 << 20;
const SCRATCH_CAP: u64 = 64 << 20;

struct Block<'g> {
    gpu: &'g Gpu,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
    size: u64,
    allocated: u64,
    used: u64,
}

/// The refusal that means no memory left for scratch; only it stops the batch scans of a run.
pub(super) const MEMORY_EXHAUSTED: &str = "indirect scratch cap or device budget exhausted";

pub(super) struct Sanitizer<'g> {
    gpu: &'g Gpu,
    layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; 4],
    limits: vk::PhysicalDeviceLimits,
    blocks: Vec<Block<'g>>,
    /// Total scratch allowance after subtracting live images from the device budget.
    pub(super) budget: u64,
}

impl<'g> Sanitizer<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Self, String> {
        let d = &gpu.device;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_BYTES)];
        // SAFETY: device-owned objects; the partially constructed owner cleans up errors.
        unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let mut s = Self {
                gpu,
                layout,
                pipelines: [vk::Pipeline::null(); 4],
                limits: gpu.instance.get_physical_device_properties(gpu.phys).limits,
                blocks: Vec::new(),
                budget: gpu.device_budget(),
            };
            for (i, shape) in [Shape::Draw, Shape::Indexed, Shape::Groups, Shape::Mesh]
                .into_iter()
                .enumerate()
            {
                let words = indirect_sanitize_cs(shape);
                let module = d
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                    .map_err(|e| e.to_string())?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let result = d.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                );
                d.destroy_shader_module(module, None);
                s.pipelines[i] = match result {
                    Ok(p) => p[0],
                    Err((partial, e)) => {
                        for p in partial {
                            d.destroy_pipeline(p, None);
                        }
                        return Err(e.to_string());
                    }
                };
            }
            Ok(s)
        }
    }

    pub fn bytes(&self) -> u64 {
        self.blocks.iter().map(|b| b.allocated).sum()
    }

    /// Called only after the submission wait: no two outstanding executions share bytes.
    pub fn reset(&mut self) {
        for b in &mut self.blocks {
            b.used = 0;
        }
    }

    /// Whether an already allocated scratch block still has room: `reserve` serves from it
    /// even when the budget is empty.
    pub fn has_free(&self) -> bool {
        self.blocks.iter().any(|b| b.used < b.size)
    }

    fn reserve(&mut self, size: u64) -> Result<(vk::Buffer, u64, u64), String> {
        let available = self.blocks.iter().position(|b| size <= b.size - b.used);
        let index = match available {
            Some(i) => i,
            None => {
                let size = size.max(SCRATCH_BLOCK);
                let remaining = SCRATCH_CAP.min(self.budget).saturating_sub(self.bytes());
                if size > remaining {
                    return Err(MEMORY_EXHAUSTED.into());
                }
                let block = Block::new(self.gpu, size, remaining).map_err(|e| e.to_string())?;
                self.blocks.push(block);
                self.blocks.len() - 1
            }
        };
        let b = &mut self.blocks[index];
        let offset = b.used;
        b.used += size;
        Ok((b.buffer, offset, b.address + offset))
    }

    /// Records exactly two barriers, outside rendering. The caller must rebind the title
    /// pipeline and push constants afterwards (the ordinary draw/dispatch paths do so).
    ///
    /// `chained`: the commands since the previous call were draws and state only, so nothing
    /// can have written these arguments. The first barrier then only orders the graphics work
    /// (attachment and fragment writes against the next instance) and the pass itself runs
    /// beside the draws still in flight, instead of after everything before it.
    pub fn record(
        &mut self,
        cb: vk::CommandBuffer,
        i: Indirect,
        elements: u32,
        task: bool,
        chained: bool,
    ) -> Result<Indirect, String> {
        let (plan, sanitized) = self.plan(i, elements, task)?;
        self.begin(cb, chained);
        self.run(cb, &plan);
        self.end(cb);
        Ok(sanitized)
    }

    /// Several calls behind the same two barriers: the passes write disjoint scratch and read
    /// only arguments that nothing in the batch writes, so they need no barrier between them.
    /// One entry per call, `None` for one that could not be planned. Only a lack of memory
    /// (`MEMORY_EXHAUSTED`, reported by the second value) stops the run; any other refusal
    /// (count over `maxDrawIndirectCount`, work group limit, no mesh support) skips just its
    /// own call and the following ones are planned again. Same contract as [`Self::record`]
    /// for `chained` and the caller's rebinding.
    pub fn record_batch(
        &mut self,
        cb: vk::CommandBuffer,
        calls: &[(Indirect, u32, bool)],
        chained: bool,
    ) -> (Vec<Option<Indirect>>, bool) {
        let mut plans = Vec::new();
        let mut done: Vec<Option<Indirect>> = Vec::with_capacity(calls.len());
        let mut out_of_memory = false;
        for &(i, elements, task) in calls {
            match self.plan(i, elements, task) {
                Ok((plan, sanitized)) => {
                    plans.push(plan);
                    done.push(Some(sanitized));
                }
                Err(e) => {
                    done.push(None);
                    if e == MEMORY_EXHAUSTED {
                        out_of_memory = true;
                        break;
                    }
                }
            }
        }
        if !plans.is_empty() {
            self.begin(cb, chained);
            for plan in &plans {
                self.run(cb, plan);
            }
            self.end(cb);
        }
        (done, out_of_memory)
    }

    /// Reserves the scratch of a call and builds its pass; the second value is the call as
    /// the draw must make it, reading the sanitized copy.
    fn plan(&mut self, i: Indirect, elements: u32, task: bool) -> Result<(Plan, Indirect), String> {
        if i.kind != Kind::Dispatch
            && (self.gpu.caps.multi_draw_indirect || i.count.is_some())
            && i.max > self.limits.max_draw_indirect_count
        {
            return Err("indirect max count exceeds maxDrawIndirectCount".into());
        }
        let groups = i.max.div_ceil(GROUP);
        if groups > self.limits.max_compute_work_group_count[0] {
            return Err("indirect sanitizer dispatch exceeds device limit".into());
        }
        let width = i.kind.bytes();
        let (limits, total) = if i.kind == Kind::Mesh {
            let Some((_, mesh)) = &self.gpu.mesh else {
                return Err("no mesh support".into());
            };
            if task {
                (mesh.task_count, mesh.task_total)
            } else {
                (mesh.mesh_count, mesh.mesh_total)
            }
        } else {
            // Vulkan exposes no total compute group limit. A 32-bit product ceiling also
            // guards garbage that would otherwise be legal per axis but launch huge work.
            (self.limits.max_compute_work_group_count, u32::MAX)
        };
        let size = 4 + u64::from(i.max) * u64::from(width);
        let (buffer, offset, dst) = self.reserve(size)?;
        let mut push = Vec::with_capacity(PUSH_BYTES as usize);
        for v in [i.device_address, dst, i.count_address] {
            push.extend(v.to_le_bytes());
        }
        for v in [
            i.max,
            i.stride,
            elements,
            limits[0],
            limits[1],
            limits[2],
            total,
            u32::from(i.count.is_some()),
        ] {
            push.extend(v.to_le_bytes());
        }
        let pipeline = self.pipelines[match i.kind {
            Kind::Draw => 0,
            Kind::DrawIndexed => 1,
            Kind::Dispatch => 2,
            Kind::Mesh => 3,
        }];
        Ok((
            Plan {
                pipeline,
                push,
                groups,
            },
            Indirect {
                buffer,
                offset: offset + 4,
                stride: width,
                count: i.count.map(|_| (buffer, offset)),
                device_address: dst + 4,
                count_address: dst,
                ..i
            },
        ))
    }

    /// The barrier before the passes: everything the arguments may have come from.
    fn begin(&self, cb: vk::CommandBuffer, chained: bool) {
        let d = &self.gpu.device;
        // SAFETY: `cb` is recording outside rendering.
        unsafe {
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            let (src_stage, dst_stage) = if chained {
                (
                    vk::PipelineStageFlags::ALL_GRAPHICS,
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )
            } else {
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                )
            };
            d.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
        }
    }

    fn run(&self, cb: vk::CommandBuffer, plan: &Plan) {
        let d = &self.gpu.device;
        // SAFETY: the destination is a unique arena slice kept through the submission wait,
        // all source ranges were translated, and the shader guards the active count.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, plan.pipeline);
            d.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &plan.push,
            );
            d.cmd_dispatch(cb, plan.groups, 1, 1);
        }
    }

    /// The barrier after the passes: their output is read as draw arguments.
    fn end(&self, cb: vk::CommandBuffer) {
        let d = &self.gpu.device;
        // SAFETY: `cb` is recording outside rendering.
        unsafe {
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
        }
    }
}

/// One sanitizer pass, ready to record.
struct Plan {
    pipeline: vk::Pipeline,
    push: Vec<u8>,
    groups: u32,
}

impl<'g> Block<'g> {
    fn new(gpu: &'g Gpu, size: u64, remaining: u64) -> Result<Self, VkError> {
        let d = &gpu.device;
        // SAFETY: objects of this device, cleaned up on every error and in the owner's Drop.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::INDIRECT_BUFFER
                            | if cfg!(test) {
                                vk::BufferUsageFlags::TRANSFER_SRC
                            } else {
                                vk::BufferUsageFlags::empty()
                            },
                    ),
                    None,
                )
                .map_err(|e| VkError::Vk("vkCreateBuffer", e))?;
            let req = d.get_buffer_memory_requirements(buffer);
            if req.size > remaining {
                d.destroy_buffer(buffer, None);
                return Err(VkError::Vk(
                    "indirect scratch allocation exceeds budget",
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                ));
            }
            let ty = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let Some(ty) = ty else {
                d.destroy_buffer(buffer, None);
                return Err(VkError::NoMemoryType);
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = match d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty)
                    .push_next(&mut flags),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(VkError::Vk("vkAllocateMemory", e));
                }
            };
            if let Err(e) = d.bind_buffer_memory(buffer, memory, 0) {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return Err(VkError::Vk("vkBindBufferMemory", e));
            }
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            super::va_log(true, "indirect-scratch", address, req.size as usize, "");
            Ok(Self {
                gpu,
                buffer,
                memory,
                address,
                size,
                allocated: req.size,
                used: 0,
            })
        }
    }
}

impl Drop for Block<'_> {
    fn drop(&mut self) {
        // SAFETY: scratch blocks are retired only after the submission/device wait.
        unsafe {
            super::va_log(
                false,
                "indirect-scratch",
                self.address,
                self.allocated as usize,
                "",
            );
            self.gpu.device.destroy_buffer(self.buffer, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

impl Drop for Sanitizer<'_> {
    fn drop(&mut self) {
        // SAFETY: the owner drops only after the backend's submission/device wait.
        unsafe {
            let d = &self.gpu.device;
            for p in self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::memory::AlignedBuf;
    use super::super::tests::gpu_or_skip;
    use super::*;
    use crate::shader::spirv::indirect::tests::reference;

    /// Only device tests read scratch back. Replay never maps it or reads records.
    /// GPU transfer writes model a producer earlier in the very same command buffer.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn gpu_written_records_and_counts_match_the_arithmetic() {
        let Some(g) = gpu_or_skip() else { return };
        let mut s = Sanitizer::new(&g).unwrap();
        s.limits.max_compute_work_group_count = [8, 4, 2];
        let src_mem = AlignedBuf::new(65536, g.import_alignment());
        let out_mem = AlignedBuf::new(65536, g.import_alignment());
        let src = g.import_host(src_mem.as_ptr(), src_mem.len()).unwrap();
        let out = g.import_host(out_mem.as_ptr(), out_mem.len()).unwrap();
        // Mesh records run with the device's mesh limits, when it has mesh shaders.
        let mesh = g.mesh.as_ref().map(|(_, m)| (m.mesh_count, m.mesh_total));
        let mut kinds = vec![
            Kind::Dispatch,
            Kind::Draw,
            Kind::DrawIndexed,
            Kind::Draw,
            Kind::Draw,
        ];
        let mut records = vec![
            vec![
                [9, 3, 2, 0, 0],
                [u32::MAX, 2, 1, 0, 0],
                [65536, 65536, 1, 0, 0],
            ],
            vec![
                [3, 2, 7, 4, 0],
                [2000, 10000, 1 << 25, 70000, 0],
                [3, 70000, 0, 0, 0],
                [u32::MAX, 1, 0, 0, 0],
                [1, 1, u32::MAX, 0, 0],
            ],
            vec![
                [3, 1, 7, u32::MAX, 0],
                [3, 70000, 7, u32::MAX, 70000],
                [4, 1, 7, 0, 0],
                [2, 1, u32::MAX, 0, 0],
            ],
            vec![[6, 1, 0, 0, 0]],
            vec![[6, 1, 0, 0, 0]],
        ];
        let mut counts = vec![None, Some(u32::MAX), Some(u32::MAX), Some(2), Some(0)];
        if mesh.is_some() {
            kinds.push(Kind::Mesh);
            records.push(vec![
                [5, 0, 0, 0, 0],
                [0, 3, 4, 0, 0],
                [7, 9, 9, 0, 0],
                [u32::MAX, 0, 0, 0, 0],
            ]);
            counts.push(None);
        }
        // 66 records exercises workgroup tails, nonzero offsets and padded source strides.
        let max = 66;
        let mut expected = Vec::new();
        g.submit_once(|d, cb| {
            for (job, &kind) in kinds.iter().enumerate() {
                let base = job as u64 * 8192;
                let offset = base + 32;
                let stride = kind.bytes() + 12;
                let mut words = Vec::new();
                let mut want = vec![counts[job].unwrap_or(max).min(max)];
                for k in 0..max as usize {
                    let r = records[job][k % records[job].len()];
                    words.extend_from_slice(&r[..kind.bytes() as usize / 4]);
                    words.extend([0xfeed_baad; 3]);
                    let shape = match kind {
                        Kind::Draw => Shape::Draw,
                        Kind::DrawIndexed => Shape::Indexed,
                        Kind::Mesh => Shape::Mesh,
                        Kind::Dispatch => Shape::Groups,
                    };
                    let (limits, total) = match (kind, mesh) {
                        (Kind::Mesh, Some(m)) => m,
                        _ => ([8, 4, 2], u32::MAX),
                    };
                    if k < want[0] as usize {
                        let r = reference(shape, r, limits, total, 10);
                        want.extend_from_slice(&r[..kind.bytes() as usize / 4]);
                    }
                }
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                // SAFETY: all transfers and translated ranges lie inside these imports;
                // both imports and scratch live until submit_once's fence wait completes.
                unsafe {
                    d.cmd_update_buffer(cb, src.buffer, offset, &bytes);
                    if let Some(n) = counts[job] {
                        d.cmd_update_buffer(cb, src.buffer, base + 4, &n.to_le_bytes());
                    }
                    let i = Indirect {
                        kind,
                        address: 0,
                        device_address: src.address + offset,
                        count_address: counts[job].map_or(0, |_| src.address + base + 4),
                        buffer: src.buffer,
                        offset,
                        stride,
                        max,
                        count: counts[job].map(|_| (src.buffer, base + 4)),
                    };
                    let clean = s.record(cb, i, 10, false, false).unwrap();
                    // Copy solely for this test; the replay consumer is DRAW_INDIRECT.
                    super::super::replay::global_barrier(d, cb);
                    let copy = [vk::BufferCopy::default()
                        .src_offset(clean.offset - 4)
                        .dst_offset(base)
                        .size(want.len() as u64 * 4)];
                    d.cmd_copy_buffer(cb, clean.buffer, out.buffer, &copy);
                }
                expected.push(want);
            }
            super::super::replay::host_barrier(d, cb);
        })
        .unwrap();
        let bytes = out_mem.read(65536);
        for (job, want) in expected.iter().enumerate() {
            let actual: Vec<u32> = bytes[job * 8192..job * 8192 + want.len() * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            assert_eq!(&actual, want, "job {job}");
        }
        assert!(s.bytes() >= SCRATCH_BLOCK);
        let bytes = s.bytes();
        let buffer = s.blocks[0].buffer;
        s.reset();
        assert_eq!(s.bytes(), bytes, "scratch survives the submission wait");
        let reused = s.reserve(64).unwrap();
        assert_eq!((reused.0, reused.1), (buffer, 0));
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn scratch_grows_past_16_mib_for_large_maxima_and_later_calls() {
        let Some(g) = gpu_or_skip() else { return };
        let mut s = Sanitizer::new(&g).unwrap();
        let max = (1 << 20) + 1;
        let src_mem = AlignedBuf::new(16 + max as usize * 16, g.import_alignment());
        let out_mem = AlignedBuf::new(65536, g.import_alignment());
        let src = g.import_host(src_mem.as_ptr(), src_mem.len()).unwrap();
        let out = g.import_host(out_mem.as_ptr(), out_mem.len()).unwrap();
        let record = [3u32, 1, 1 << 25, 70000];
        let bytes: Vec<u8> = record.iter().flat_map(|w| w.to_le_bytes()).collect();
        g.submit_once(|d, cb| {
            // SAFETY: all copies lie within live imports. The GPU count activates only
            // the first record even though the reserved scratch must fit the CPU maximum.
            unsafe {
                d.cmd_update_buffer(cb, src.buffer, 0, &1u32.to_le_bytes());
                d.cmd_update_buffer(cb, src.buffer, 16, &bytes);
                for (job, max) in [max, 1].into_iter().enumerate() {
                    let clean = s
                        .record(
                            cb,
                            Indirect {
                                kind: Kind::Draw,
                                address: 0,
                                device_address: src.address + 16,
                                count_address: src.address,
                                buffer: src.buffer,
                                offset: 16,
                                stride: 16,
                                max,
                                count: Some((src.buffer, 0)),
                            },
                            0,
                            false,
                            false,
                        )
                        .unwrap();
                    super::super::replay::global_barrier(d, cb);
                    d.cmd_copy_buffer(
                        cb,
                        clean.buffer,
                        out.buffer,
                        &[vk::BufferCopy::default()
                            .src_offset(clean.offset - 4)
                            .dst_offset(job as u64 * 20)
                            .size(20)],
                    );
                }
            }
            super::super::replay::host_barrier(d, cb);
        })
        .unwrap();
        let actual: Vec<u32> = out_mem
            .read(40)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert_eq!(actual, [1, 3, 1, 1 << 25, 70000].repeat(2));
        assert!(s.bytes() > 16 << 20);
        assert_eq!(s.blocks.len(), 2);
        let bytes = s.bytes();
        s.reset();
        assert_eq!(s.bytes(), bytes);
    }

    #[test]
    fn scratch_pool_reuses_fenced_blocks_and_stops_at_64_mib() {
        let Some(g) = gpu_or_skip() else { return };
        let mut s = Sanitizer::new(&g).unwrap();
        let mut slices = Vec::new();
        g.submit_once(|_, _| {
            slices.push(s.reserve(SCRATCH_BLOCK).unwrap());
            slices.push(s.reserve(SCRATCH_CAP - SCRATCH_BLOCK).unwrap());
            assert_eq!(s.bytes(), SCRATCH_CAP);
            assert!(s.reserve(4).is_err());
            assert!(s.reserve(SCRATCH_CAP + 4).is_err());
        })
        .unwrap();
        let allocations: Vec<_> = s.blocks.iter().map(|b| b.memory).collect();
        s.reset();
        g.submit_once(|_, _| {
            assert_eq!(s.reserve(SCRATCH_BLOCK).unwrap(), slices[0]);
            assert_eq!(s.reserve(SCRATCH_CAP - SCRATCH_BLOCK).unwrap(), slices[1]);
        })
        .unwrap();
        assert_eq!(s.bytes(), SCRATCH_CAP);
        assert_eq!(
            s.blocks.iter().map(|b| b.memory).collect::<Vec<_>>(),
            allocations
        );
    }

    #[test]
    fn scratch_and_images_share_the_budget_in_both_allocation_orders() {
        use super::super::replay::{tests::texture, VkBackend};

        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let mut s = Sanitizer::new(&g).unwrap();
        s.reserve(SCRATCH_BLOCK + 4).unwrap();
        let bytes = s.bytes();
        // Check the allocation's actual requirement, including any buffer padding.
        // SAFETY: this live buffer belongs to the device and is not modified by the query.
        let req = unsafe { g.device.get_buffer_memory_requirements(s.blocks[0].buffer) };
        assert_eq!(bytes, req.size);
        assert!(Block::new(&g, SCRATCH_BLOCK + 4, req.size - 1).is_err());
        b.sanitizer = Some(Ok(s));
        b.budget = Some(bytes);
        g.submit_once(|d, cb| {
            assert!(b.image(d, cb, texture(16, 8, 28, 1)).is_none());
            assert_eq!(b.image_live, 0, "scratch leaves no room for an image");
            b.budget = Some(bytes + SCRATCH_BLOCK);
            b.tex.submission += 1;
            assert!(b.image(d, cb, texture(16, 8, 28, 1)).is_some());
            b.budget = Some(bytes + b.image_live);
            assert!(b.image(d, cb, texture(16, 8, 28, 1)).is_none());
        })
        .unwrap();
        assert_eq!(b.scratch_budget(), bytes);
        let s = b.sanitizer.as_mut().unwrap().as_mut().unwrap();
        s.budget = bytes;
        assert!(
            s.reserve(4).is_err(),
            "images leave no room for another block"
        );
        s.reset();
        assert_eq!(s.bytes(), bytes, "idle blocks remain charged to the budget");
        assert_eq!(s.reserve(SCRATCH_BLOCK + 4).unwrap().1, 0);
    }

    #[test]
    fn sanitizer_refusals_replay_raw_draws_and_later_calls() {
        use super::super::draw::tests::*;
        use super::super::indirect::tests::{arguments, signature};
        use super::super::replay::tests::{rtv, texture};
        use super::super::replay::VkBackend;
        use crate::d3d12::command::{Command, RootView};
        use crate::shader::spirv::tests::stage;

        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        for refusal in ["scratch cap", "device budget", "unsupported", "setup"] {
            let mut b = VkBackend::new(&g);
            b.sanitizer = Some(if refusal == "setup" {
                Err("injected sanitizer setup failure".into())
            } else {
                let mut s = Sanitizer::new(&g).unwrap();
                if refusal == "scratch cap" {
                    s.reserve(SCRATCH_CAP).unwrap();
                } else if refusal == "unsupported" {
                    s.limits.max_compute_work_group_count[0] = 0;
                }
                Ok(s)
            });
            let target = texture(16, 8, 28, 1);
            let handle = rtv(target);
            if refusal == "device budget" {
                b.execute(&[clear(handle, [0.0, 0.0, 1.0, 1.0])]);
                b.budget = Some(b.image_live);
            }
            let pipe = pipeline(
                stage::draw_vs_pulling_from_a_root_buffer(),
                stage::draw_ps_writing_root_constants(),
                None,
            );
            let args = arguments(&[3, 1, 0, 0]);
            let signature = signature(&[[0, 0, 0, 0]], 16);
            let mut list = clear(handle, [0.0, 0.0, 1.0, 1.0]);
            list.extend(state(pipe, handle));
            list.extend([
                Command::RootView {
                    compute: false,
                    slot: 0,
                    view: RootView::Srv,
                    address: title_memory(&floats(&TRIANGLE)),
                },
                constants(1, [1.0, 0.0, 0.0, 1.0]),
                // Open rendering so refusal must preserve attachment dependencies too.
                draw(3),
                constants(1, [0.0, 1.0, 0.0, 1.0]),
            ]);
            for rect in [[0, 0, 8, 8], [8, 0, 16, 8]] {
                list.extend([
                    Command::Scissors(vec![rect]),
                    Command::ExecuteIndirect {
                        signature,
                        max: 1,
                        arguments: args,
                        offset: 0,
                        count: 0,
                        count_offset: 0,
                    },
                ]);
            }
            b.execute(&[list]);
            assert_eq!(b.stats.drawn, 3, "{refusal}: {:?}", b.stats);
            assert_eq!(b.stats.draw_skips.state, 0, "{refusal}");
            assert_eq!(b.stats.indirect_sanitized, 0, "{refusal}");
            let image = b.read_back(target).unwrap();
            for (x, y) in [(2, 1), (12, 6)] {
                assert_eq!(pixel(&image, x, y), [0, 255, 0, 255], "{refusal}");
            }
            if let Some(Ok(s)) = &b.sanitizer {
                assert_eq!(
                    s.bytes(),
                    if refusal == "scratch cap" {
                        SCRATCH_CAP
                    } else {
                        0
                    }
                );
            }
        }
    }

    #[test]
    fn draws_advance_records_without_mdi_and_on_raw_limit_fallback() {
        use super::super::draw::tests::*;
        use super::super::indirect::tests::{arguments, signature};
        use super::super::replay::tests::{rtv, texture};
        use super::super::replay::VkBackend;
        use crate::d3d12::command::{Command, RootView};
        use crate::shader::spirv::tests::stage;

        let _changes = super::super::tests::gpu_changes_lock();
        let Some(mut g) = gpu_or_skip() else { return };
        for multi in [false, true] {
            g.caps.multi_draw_indirect = multi;
            g.caps.max_draw_indirect_count = 1;
            let mut b = VkBackend::new(&g);
            let mut s = Sanitizer::new(&g).unwrap();
            s.limits.max_draw_indirect_count = 1;
            b.sanitizer = Some(Ok(s));
            let target = texture(16, 8, 28, 1);
            let handle = rtv(target);
            let pipe = pipeline(
                stage::draw_vs_pulling_from_a_root_buffer(),
                stage::draw_ps_writing_root_constants(),
                None,
            );
            let mut list = clear(handle, [0.0, 0.0, 1.0, 1.0]);
            list.extend(state(pipe, handle));
            list.extend([
                Command::RootView {
                    compute: false,
                    slot: 0,
                    view: RootView::Srv,
                    address: title_memory(&floats(&TRIANGLE)),
                },
                constants(1, [0.0, 1.0, 0.0, 1.0]),
                Command::ExecuteIndirect {
                    signature: signature(&[[0, 0, 0, 0]], 16),
                    max: 2,
                    // Only the second record draws, so the loop must advance its offset.
                    arguments: arguments(&[0, 1, 0, 0, 3, 1, 0, 0]),
                    offset: 0,
                    count: 0,
                    count_offset: 0,
                },
            ]);
            b.execute(std::slice::from_ref(&list));
            assert_eq!(b.stats.indirect_sanitized, if multi { 0 } else { 2 });
            assert_eq!(b.stats.drawn, 1, "{:?}", b.stats);
            let image = b.read_back(target).unwrap();
            assert_eq!(pixel(&image, 8, 4), [0, 255, 0, 255]);
            let allocations: Vec<_> = b
                .sanitizer
                .as_ref()
                .unwrap()
                .as_ref()
                .unwrap()
                .blocks
                .iter()
                .map(|b| b.memory)
                .collect();
            b.execute(&[list]);
            assert_eq!(b.stats.indirect_sanitized, if multi { 0 } else { 4 });
            assert_eq!(b.stats.drawn, 2);
            assert_eq!(
                b.sanitizer
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .blocks
                    .iter()
                    .map(|b| b.memory)
                    .collect::<Vec<_>>(),
                allocations
            );
            let image = b.read_back(target).unwrap();
            assert_eq!(pixel(&image, 8, 4), [0, 255, 0, 255]);
        }
    }

    /// Back-to-back indirect draws sanitize without waiting for the draws before them; a
    /// command that is not a draw (here a barrier) brings the full wait back. The picture is
    /// the same either way.
    #[test]
    fn consecutive_indirect_draws_chain_their_sanitizer_until_another_command() {
        use super::super::draw::tests::*;
        use super::super::indirect::tests::{arguments, signature};
        use super::super::replay::tests::{rtv, texture};
        use super::super::replay::VkBackend;
        use crate::d3d12::command::{Command, RootView};
        use crate::shader::spirv::tests::stage;

        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        for barrier in [false, true] {
            let mut b = VkBackend::new(&g);
            let target = texture(16, 8, 28, 1);
            let handle = rtv(target);
            let pipe = pipeline(
                stage::draw_vs_pulling_from_a_root_buffer(),
                stage::draw_ps_writing_root_constants(),
                None,
            );
            let args = arguments(&[3, 1, 0, 0]);
            let signature = signature(&[[0, 0, 0, 0]], 16);
            let mut list = clear(handle, [0.0, 0.0, 1.0, 1.0]);
            list.extend(state(pipe, handle));
            list.extend([
                Command::RootView {
                    compute: false,
                    slot: 0,
                    view: RootView::Srv,
                    address: title_memory(&floats(&TRIANGLE)),
                },
                constants(1, [0.0, 1.0, 0.0, 1.0]),
                draw(3),
            ]);
            for (n, rect) in [[0, 0, 8, 8], [8, 0, 16, 8], [0, 0, 16, 8]]
                .into_iter()
                .enumerate()
            {
                if barrier && n == 2 {
                    list.push(Command::Barriers(vec![]));
                }
                list.extend([
                    Command::Scissors(vec![rect]),
                    Command::ExecuteIndirect {
                        signature,
                        max: 1,
                        arguments: args,
                        offset: 0,
                        count: 0,
                        count_offset: 0,
                    },
                ]);
            }
            // one call at a time: the batches have their own test
            std::env::set_var("NATIV64_INDIRECT_NOBATCH", "1");
            b.execute(&[list]);
            std::env::remove_var("NATIV64_INDIRECT_NOBATCH");
            assert_eq!(b.stats.drawn, 4, "{:?}", b.stats);
            assert_eq!(b.stats.indirect_sanitized, 3);
            // the first call follows a clear; the second only draws; the third follows a
            // barrier when there is one
            assert_eq!(b.stats.indirect_chained, if barrier { 1 } else { 2 });
            let image = b.read_back(target).unwrap();
            for (x, y) in [(2, 1), (12, 6)] {
                assert_eq!(pixel(&image, x, y), [0, 255, 0, 255], "barrier {barrier}");
            }
        }
    }

    /// A target of 16x8 cleared blue and a pipeline drawing one triangle in green (or red when
    /// `store`: its pixel program stores a draw's arguments to root parameter 1), with the
    /// vertex buffer bound; the scissor halves are the callers'.
    fn batch_scene(store: bool) -> (usize, Vec<crate::d3d12::command::Command>) {
        use super::super::draw::tests::*;
        use super::super::replay::tests::{rtv, texture};
        use crate::d3d12::command::{Command, RootView};
        use crate::shader::spirv::tests::stage;

        let target = texture(16, 8, 28, 1);
        let handle = rtv(target);
        let pipe = pipeline(
            stage::draw_vs_pulling_from_a_root_buffer(),
            if store {
                stage::draw_ps_storing_to_a_root_buffer()
            } else {
                stage::draw_ps_writing_root_constants()
            },
            None,
        );
        let mut list = clear(handle, [0.0, 0.0, 1.0, 1.0]);
        list.extend(state(pipe, handle));
        list.push(Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Srv,
            address: title_memory(&floats(&TRIANGLE)),
        });
        if !store {
            list.push(constants(1, [0.0, 1.0, 0.0, 1.0]));
        }
        (target, list)
    }

    fn indirect_draw(
        scissor: [i32; 4],
        arguments: usize,
        count: Option<usize>,
        max: u32,
    ) -> [crate::d3d12::command::Command; 2] {
        use super::super::indirect::tests::signature;
        use crate::d3d12::command::Command;
        [
            Command::Scissors(vec![scissor]),
            Command::ExecuteIndirect {
                signature: signature(&[[0, 0, 0, 0]], 16),
                max,
                arguments,
                offset: 0,
                count: count.unwrap_or(0),
                count_offset: 0,
            },
        ]
    }

    /// Indirect draws of a list sanitize in one batch up to a command that is not a draw or
    /// state; a predicate and a count buffer ride along; the picture is the unbatched one.
    #[test]
    fn indirect_draws_between_two_other_commands_sanitize_in_one_batch() {
        use super::super::draw::tests::*;
        use super::super::indirect::tests::arguments;
        use super::super::replay::VkBackend;
        use crate::d3d12::command::Command;

        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        for (name, nobatch) in [("batched", false), ("alone", true)] {
            let mut b = VkBackend::new(&g);
            let (target, mut list) = batch_scene(false);
            let args = arguments(&[3, 1, 0, 0, 3, 1, 0, 0]);
            let one = arguments(&[3, 1, 0, 0]);
            let predicate = arguments(&[1]);
            let counted = arguments(&[1]);
            list.extend([draw(3)]);
            // four draws in one batch: plain, counted (its count of 1), after a predicate,
            // and one of two records; then a barrier ends it and one more starts another
            list.extend(indirect_draw([0, 0, 8, 4], one, None, 1));
            list.extend(indirect_draw([8, 0, 16, 4], args, Some(counted), 2));
            list.push(Command::Predication {
                buffer: predicate,
                offset: 0,
                op: 0,
            });
            list.extend(indirect_draw([0, 4, 8, 8], one, None, 1));
            list.extend(indirect_draw([8, 4, 16, 8], args, None, 2));
            list.push(Command::Barriers(vec![]));
            list.extend(indirect_draw([0, 0, 16, 8], one, None, 1));
            list.extend(indirect_draw([0, 0, 16, 8], one, None, 1));
            list.extend([Command::Barriers(vec![])]);
            list.extend(indirect_draw([0, 0, 16, 8], one, None, 1));
            if nobatch {
                // the environment is read per call: this half runs without batching
                std::env::set_var("NATIV64_INDIRECT_NOBATCH", "1");
            }
            b.execute(&[list]);
            if nobatch {
                std::env::remove_var("NATIV64_INDIRECT_NOBATCH");
            }
            assert_eq!(
                b.stats.indirect_sanitized,
                1 + 2 + 1 + 2 + 1 + 1 + 1,
                "{name}"
            );
            assert_eq!(
                b.stats.indirect_batched,
                if nobatch { 0 } else { 4 + 2 },
                "{name}: {:?}",
                b.stats
            );
            let image = b.read_back(target).unwrap();
            for (x, y) in [(2, 1), (12, 1), (2, 6), (12, 6)] {
                assert_eq!(pixel(&image, x, y), [0, 255, 0, 255], "{name} {x},{y}");
            }
        }
    }

    /// Two lists in one call: a batch never reaches into the next list, which has its own
    /// pipeline and state.
    #[test]
    fn a_batch_stays_inside_its_list() {
        use super::super::draw::tests::*;
        use super::super::indirect::tests::arguments;
        use super::super::replay::VkBackend;

        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (target, mut first) = batch_scene(false);
        let (target2, mut second) = batch_scene(false);
        let one = arguments(&[3, 1, 0, 0]);
        let zero = arguments(&[0, 0, 0, 0]);
        // the first list ends with a call that would draw nothing; the second starts with
        // one that draws, so a batch leaking across would sanitize the wrong state
        first.extend(indirect_draw([0, 0, 8, 8], one, None, 1));
        first.extend(indirect_draw([8, 0, 16, 8], one, None, 1));
        second.extend(indirect_draw([0, 0, 8, 8], zero, None, 1));
        second.extend(indirect_draw([8, 0, 16, 8], one, None, 1));
        b.execute(&[first, second]);
        assert_eq!(b.stats.indirect_batched, 4, "{:?}", b.stats);
        let image = b.read_back(target).unwrap();
        assert_eq!(pixel(&image, 2, 1), [0, 255, 0, 255]);
        assert_eq!(pixel(&image, 12, 6), [0, 255, 0, 255]);
        let image = b.read_back(target2).unwrap();
        assert_eq!(pixel(&image, 2, 1), [0, 0, 255, 255]);
        assert_eq!(pixel(&image, 12, 6), [0, 255, 0, 255]);
    }

    /// A draw whose pixel program stores the next call's arguments ends the batch after its
    /// own call: the next call must read what the draw wrote, not what was there before.
    #[test]
    fn a_draw_that_writes_the_next_arguments_ends_the_batch() {
        use super::super::draw::tests::*;
        use super::super::indirect::tests::arguments;
        use super::super::replay::VkBackend;
        use crate::d3d12::command::{Command, RootView};

        let _changes = super::super::tests::gpu_changes_lock();
        let Some(g) = gpu_or_skip() else { return };
        let mut b = VkBackend::new(&g);
        let (target, mut list) = batch_scene(true);
        let words = [0u32; 4].map(u32::to_le_bytes).concat();
        let at = super::super::draw::tests::title_memory(&words);
        // SAFETY: title memory of at least 16 bytes, made above.
        let next = super::super::replay::tests::buffer(unsafe {
            std::slice::from_raw_parts_mut(at as *mut u8, 16)
        });
        let one = arguments(&[3, 1, 0, 0]);
        list.push(Command::RootView {
            compute: false,
            slot: 1,
            view: RootView::Uav,
            address: at,
        });
        // the first call draws and stores (3, 1, 0, 0) over the second one's records (all
        // zero before: nothing to draw); the second reads them only if it follows the first
        list.extend(indirect_draw([0, 0, 8, 8], one, None, 1));
        list.extend(indirect_draw([8, 0, 16, 8], next, None, 1));
        b.execute(&[list]);
        assert_eq!(b.stats.indirect_sanitized, 2, "{:?}", b.stats);
        assert_eq!(b.stats.indirect_batched, 0, "{:?}", b.stats);
        let image = b.read_back(target).unwrap();
        assert_eq!(pixel(&image, 2, 1), [255, 0, 0, 255]);
        assert_eq!(pixel(&image, 12, 6), [255, 0, 0, 255]);
    }

    /// What `may_store` rests on: an instruction that stores or does an atomic to memory in
    /// any stage marks the program, a plain program is not marked, and bytes that are not a
    /// program are marked.
    #[test]
    fn programs_that_store_are_told_from_programs_that_do_not() {
        use super::super::indirect::stage_stores;
        use crate::shader::spirv::tests::stage;

        assert!(!stage_stores(
            "vertex",
            &stage::draw_vs_pulling_from_a_root_buffer()
        ));
        assert!(!stage_stores(
            "pixel",
            &stage::draw_ps_writing_root_constants()
        ));
        assert!(stage_stores(
            "pixel",
            &stage::draw_ps_storing_to_a_root_buffer()
        ));
        assert!(stage_stores("pixel", b"not a program"));
        // a blob of another stage than the one asked for is not read as that one
        assert!(stage_stores(
            "vertex",
            &stage::draw_ps_writing_root_constants()
        ));
    }
}
