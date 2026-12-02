//! Device memory the xmem physical pool lives in, for drivers that refuse to import the shared
//! pages of the memfd pool (`VK_EXT_external_memory_host` over a `MAP_SHARED` mapping: RADV pins
//! anonymous memory only).
//!
//! A chunk is one `VkDeviceMemory` of a host-visible, cached type (system memory, never VRAM: the
//! guest CPU reads it all the time), bound to a buffer with a device address, mapped once for the
//! host side (`ptr`) and exported as a dma-buf (`fd`). The guest views of its 64 KiB slots are
//! `mmap(MAP_SHARED | MAP_FIXED)` of that fd at the slot's offset, so a write through any view,
//! the host mapping or the GPU shows in all of them. The GPU reaches a slot at
//! `address + slot offset`: no host import is made for the pool.

use super::{vk_try, Gpu, Result, VkError};
use ash::vk;
#[cfg(test)]
use ash::vk::Handle;
#[cfg(test)]
use std::ffi::c_void;

/// Whether the device extensions of a dma-buf export are in `have`.
pub(super) fn dma_buf_offered(have: &[vk::ExtensionProperties]) -> bool {
    let has = |n: &std::ffi::CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
    has(ash::khr::external_memory_fd::NAME) && has(ash::ext::external_memory_dma_buf::NAME)
}

/// One device allocation holding consecutive 64 KiB slots of the pool.
pub struct PoolChunk {
    pub buffer: vk::Buffer,
    /// Device address of byte 0.
    pub address: vk::DeviceAddress,
    /// The dma-buf (owned: never closed, the chunk lives as long as the process).
    pub fd: libc::c_int,
    /// Host mapping of the whole chunk (for zeroing and reads by the pool itself).
    pub ptr: *mut u8,
    pub size: usize,
    /// Sparse buffers bind ranges of it.
    pub memory: vk::DeviceMemory,
}

/// A range of a sparse buffer backed by consecutive bytes of a chunk's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolPiece {
    /// Offset in the sparse buffer.
    pub offset: u64,
    pub len: u64,
    pub memory: vk::DeviceMemory,
    /// Offset in the chunk's memory.
    pub memory_offset: u64,
}

/// A buffer with a device address of its own whose pages are bound to pool slots wherever they
/// are (`Gpu::sparse_pool_buffer`): the pool pages of a range that are not consecutive slots of
/// one chunk still read as one device range. Pages with no piece are not resident (they read as
/// zeros and drop writes).
pub struct SparseBuffer<'g> {
    gpu: &'g Gpu,
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub len: usize,
}

impl Drop for SparseBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: the owner drops it with the queue idle (imports are dropped at `sync`).
        unsafe { self.gpu.device.destroy_buffer(self.buffer, None) };
    }
}

// SAFETY: plain handles and a mapping that is never unmapped; access is by the pool's lock.
unsafe impl Send for PoolChunk {}
unsafe impl Sync for PoolChunk {}

impl PoolChunk {
    /// A chunk with no device behind it, for tests of the pool's bookkeeping.
    #[cfg(test)]
    pub fn fake(index: usize) -> PoolChunk {
        PoolChunk {
            buffer: vk::Buffer::null(),
            address: 0x1000_0000_0000 + (index as u64) * (256 << 20),
            fd: -1,
            ptr: std::ptr::null_mut(),
            size: 256 << 20,
            memory: vk::DeviceMemory::from_raw(index as u64 + 1),
        }
    }
}

impl Gpu {
    /// Whether the driver imports the pages of a shared file mapping (what the guest pool is
    /// made of with a memfd): NVIDIA and lavapipe do, RADV does not.
    pub fn imports_shared_memory(&self) -> bool {
        let len = self.import_align.max(4096).next_multiple_of(1 << 16);
        // SAFETY: a memfd of `len` bytes, mapped shared, imported and released before return.
        unsafe {
            let fd = libc::memfd_create(c"nativ64-probe".as_ptr(), libc::MFD_CLOEXEC);
            if fd < 0 {
                return false;
            }
            let mut ok = false;
            if libc::ftruncate(fd, len as libc::off_t) == 0 {
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                );
                if p != libc::MAP_FAILED {
                    (p as *mut u8).write_volatile(1);
                    ok = self.import_host(p as *mut u8, len).is_ok();
                    libc::munmap(p, len);
                }
            }
            libc::close(fd);
            ok
        }
    }

    /// Whether `pool_chunk` can work: the extensions are on and the driver exports buffers of
    /// the buffer usage as dma-bufs.
    pub fn can_export_pool(&self) -> bool {
        self.dma_buf.is_some() && self.chunk_type(1 << 16).is_some()
    }

    fn chunk_usage() -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
    }

    /// The memory type chunks use, None when the driver cannot export one: host visible,
    /// coherent and cached, not device local. The buffer of `size` bytes tells which types it
    /// binds to.
    fn chunk_type(&self, size: u64) -> Option<u32> {
        let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let usage = Self::chunk_usage();
        let mut props = vk::ExternalBufferProperties::default();
        // SAFETY: a query on this device's physical device.
        unsafe {
            self.instance
                .get_physical_device_external_buffer_properties(
                    self.phys,
                    &vk::PhysicalDeviceExternalBufferInfo::default()
                        .usage(usage)
                        .handle_type(handle),
                    &mut props,
                );
        }
        if !props
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        {
            return None;
        }
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        // SAFETY: a throwaway buffer, destroyed below.
        let bits = unsafe {
            let b = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(usage)
                        .push_next(&mut ext),
                    None,
                )
                .ok()?;
            let bits = self
                .device
                .get_buffer_memory_requirements(b)
                .memory_type_bits;
            self.device.destroy_buffer(b, None);
            bits
        };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        (0..self.mem_props.memory_type_count).find(|&i| {
            let f = self.mem_props.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0
                && f.contains(want)
                && !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
    }

    /// Whether `sparse_pool_buffer` can work (sparse binding on the queue, 64 KiB bind blocks
    /// and a chunk memory type the buffers bind to).
    pub fn can_bind_sparse(&self) -> bool {
        // `NATIV64_XMEM_SPARSE=0` turns it off (scattered ranges then do not translate)
        std::env::var("NATIV64_XMEM_SPARSE").as_deref() != Ok("0")
            && self.sparse
            && self.sparse_type().is_some()
    }

    /// The chunk memory type if sparse buffers bind to it with 64 KiB blocks.
    fn sparse_type(&self) -> Option<u32> {
        *self.sparse_ty.get_or_init(|| {
            let ty = self.chunk_type(1 << 16)?;
            // SAFETY: a throwaway buffer, destroyed below.
            unsafe {
                let b = self
                    .device
                    .create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(1 << 20)
                            .usage(Self::chunk_usage())
                            .flags(
                                vk::BufferCreateFlags::SPARSE_BINDING
                                    | vk::BufferCreateFlags::SPARSE_RESIDENCY,
                            ),
                        None,
                    )
                    .ok()?;
                let r = self.device.get_buffer_memory_requirements(b);
                self.device.destroy_buffer(b, None);
                ((r.memory_type_bits & (1 << ty)) != 0 && (1u64 << 16).is_multiple_of(r.alignment))
                    .then_some(ty)
            }
        })
    }

    /// A sparse buffer of `len` bytes (a multiple of 64 KiB) with `pieces` bound, ready for the
    /// GPU when it returns (the bind is waited for).
    pub fn sparse_pool_buffer(&self, len: usize, pieces: &[PoolPiece]) -> Result<SparseBuffer<'_>> {
        if !self.can_bind_sparse() {
            return Err(VkError::Invalid("no sparse binding"));
        }
        let d = &self.device;
        // SAFETY: the buffer is destroyed on every error path; the bound memory is the pool's,
        // which lives for the process (or until its chunk is released, after the spans over
        // it are gone).
        unsafe {
            let buffer = vk_try(
                "vkCreateBuffer",
                d.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(len as u64)
                        .usage(Self::chunk_usage())
                        .flags(
                            vk::BufferCreateFlags::SPARSE_BINDING
                                | vk::BufferCreateFlags::SPARSE_RESIDENCY,
                        ),
                    None,
                ),
            )?;
            let binds: Vec<vk::SparseMemoryBind> = pieces
                .iter()
                .map(|p| {
                    vk::SparseMemoryBind::default()
                        .resource_offset(p.offset)
                        .size(p.len)
                        .memory(p.memory)
                        .memory_offset(p.memory_offset)
                })
                .collect();
            let buffer_binds = [vk::SparseBufferMemoryBindInfo::default()
                .buffer(buffer)
                .binds(&binds)];
            let info = [vk::BindSparseInfo::default().buffer_binds(&buffer_binds)];
            let done = (|| {
                let fence = vk_try(
                    "vkCreateFence",
                    d.create_fence(&vk::FenceCreateInfo::default(), None),
                )?;
                let r = {
                    let q = match &self.sparse_queue {
                        Some(q) => q.lock().unwrap(),
                        None => self.queue.lock().unwrap(),
                    };
                    vk_try("vkQueueBindSparse", d.queue_bind_sparse(*q, &info, fence))
                };
                let r = r.and_then(|_| {
                    vk_try(
                        "vkWaitForFences",
                        super::device::wait_fence(d, fence, "a sparse bind"),
                    )
                });
                d.destroy_fence(fence, None);
                r
            })();
            if let Err(e) = done {
                d.destroy_buffer(buffer, None);
                return Err(e);
            }
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Ok(SparseBuffer {
                gpu: self,
                buffer,
                address,
                len,
            })
        }
    }

    /// Allocates a chunk of `size` bytes (a multiple of 64 KiB).
    pub fn pool_chunk(&self, size: usize) -> Result<PoolChunk> {
        let Some(fd_ext) = &self.dma_buf else {
            return Err(VkError::Invalid("no dma-buf export"));
        };
        let ty = self.chunk_type(size as u64).ok_or(VkError::NoMemoryType)?;
        let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let d = &self.device;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        // SAFETY: each object is destroyed on the error paths below.
        unsafe {
            let buffer = vk_try(
                "vkCreateBuffer",
                d.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size as u64)
                        .usage(Self::chunk_usage())
                        .push_next(&mut ext),
                    None,
                ),
            )?;
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = match d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(size as u64)
                    .memory_type_index(ty)
                    .push_next(&mut export)
                    .push_next(&mut flags),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(VkError::Vk("vkAllocateMemory", e));
                }
            };
            let fail = |what: &'static str, e: vk::Result| {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                Err(VkError::Vk(what, e))
            };
            if let Err(e) = d.bind_buffer_memory(buffer, memory, 0) {
                return fail("vkBindBufferMemory", e);
            }
            let ptr = match d.map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty()) {
                Ok(p) => p as *mut u8,
                Err(e) => return fail("vkMapMemory", e),
            };
            let fd = match fd_ext.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(memory)
                    .handle_type(handle),
            ) {
                Ok(fd) => fd,
                Err(e) => return fail("vkGetMemoryFdKHR", e),
            };
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            super::va_log(true, "pool", address, size, &format!("fd={fd}"));
            Ok(PoolChunk {
                buffer,
                address,
                fd,
                ptr,
                size,
                memory,
            })
        }
    }

    /// Gives a chunk back to the system. The caller guarantees no slot of it is held or viewed
    /// and no import still points into it (the device is waited for here).
    pub fn free_pool_chunk(&self, c: PoolChunk) {
        // SAFETY: the caller no longer uses the chunk.
        unsafe {
            let _q = self.queue.lock().unwrap();
            let _ = self.device.device_wait_idle();
            libc::close(c.fd);
            self.device.destroy_buffer(c.buffer, None);
            self.device.free_memory(c.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::gpu_or_skip;
    use super::*;

    /// Views of a chunk at fixed addresses, in scattered order, plus aliases, see the GPU's
    /// writes and one another's.
    #[test]
    fn chunk_views_alias_each_other_and_the_gpu() {
        let Some(g) = gpu_or_skip() else { return };
        if !g.can_export_pool() {
            println!("skipped: no dma-buf export of a cached host type");
            return;
        }
        let size = 4usize << 20;
        let c = g.pool_chunk(size).unwrap();
        println!(
            "imports shared memory: {}; chunk fd {} address {:#x}",
            g.imports_shared_memory(),
            c.fd,
            c.address
        );
        const PAGE: usize = 1 << 16;
        let slots = size / PAGE;
        // SAFETY: a reservation of 2 * slots pages, replaced page by page with fixed views.
        unsafe {
            let base = libc::mmap(
                std::ptr::null_mut(),
                2 * size,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            ) as usize;
            assert_ne!(base as isize, -1);
            let view = |at: usize, slot: usize| -> bool {
                let m = libc::mmap(
                    at as *mut c_void,
                    PAGE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    c.fd,
                    (slot * PAGE) as libc::off_t,
                );
                m != libc::MAP_FAILED
            };
            // slot s is viewed at page (s * 7 % slots) and a second time in the upper half
            for s in 0..slots {
                if !view(base + (s * 7 % slots) * PAGE, s) || !view(base + size + s * PAGE, s) {
                    println!("skipped: the driver's dma-buf cannot be mapped at slot {s}'s offset");
                    libc::munmap(base as *mut c_void, 2 * size);
                    g.free_pool_chunk(c);
                    return;
                }
            }
            for s in 0..slots {
                let a = (base + (s * 7 % slots) * PAGE) as *mut u32;
                a.write_volatile(0x1000 + s as u32);
                let b = (base + size + s * PAGE) as *const u32;
                assert_eq!(b.read_volatile(), 0x1000 + s as u32, "alias of slot {s}");
                assert_eq!(
                    (c.ptr.add(s * PAGE) as *const u32).read_volatile(),
                    0x1000 + s as u32,
                    "host mapping of slot {s}"
                );
            }
            // the GPU fills slot 3 through its device address; every view sees it
            g.submit_once(|d, cb| {
                d.cmd_fill_buffer(cb, c.buffer, (3 * PAGE) as u64, PAGE as u64, 0xdead_beef);
            })
            .unwrap();
            for &at in &[base + (3 * 7 % slots) * PAGE, base + size + 3 * PAGE] {
                for w in [0usize, 100, PAGE / 4 - 1] {
                    assert_eq!((at as *const u32).add(w).read_volatile(), 0xdead_beef);
                }
            }
            // and a write through a view is what the GPU copies back
            libc::munmap(base as *mut c_void, 2 * size);
        }
        g.free_pool_chunk(c);
    }
}
