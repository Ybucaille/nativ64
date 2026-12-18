//! What a shader that indexes the whole resource heap really samples (`docs/shaders.md`):
//! such a shader reads the index of its texture from a buffer the GPU wrote, so the CPU cannot
//! tell which of the heap's textures a draw needs (`residency::Scan::whole`).
//!
//! One device-local buffer, whose device address sits in words 6 and 7 of view record 0
//! (`ViewTable::set_feedback`; a zero address means no feedback). Its `u32` words:
//!
//! * `[0]` the stamp of the execute (written by the host at its start, never zero);
//! * `[1]` how many registry indices the list holds (an atomic counter the shaders add to);
//! * `[2]` the list's capacity, `LIST_CAP`; `[3]` the length of the marks (the bindless set's
//!   descriptor count): both written once;
//! * `[4 .. 4 + LIST_CAP)` the registry indices that were sampled, once each per stamp;
//! * then one mark per registry index: the stamp of the last execute that sampled it.
//!
//! A shader (`Tr::mark_sampled` in `shader/spirv/emit/resource.rs`) swaps the stamp into the
//! mark of the index it samples and, when the mark held another stamp, appends the index to
//! the list. The host copies words `1 .. 4 + LIST_CAP` to a host-visible buffer at the end of
//! the submission and reads the list after the fence (`Feedback::collect`).

/// Lazy whole-heap textures through GPU sampling feedback (the shaders write the registry
/// indices they sample) are opt-in: `NATIV64_LAZY_TEX=1`. Without it a live run makes what the
/// whole-heap shaders may read once a frame (`fill_extras`) and the shaders get no feedback
/// buffer, as a replay. Unit tests exercise the feedback path.
pub(crate) fn lazy_tex() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(test) || *ON.get_or_init(|| lazy_from(std::env::var_os("NATIV64_LAZY_TEX")))
}

/// The form of the marks of a feedback run, for comparing them: 1 one shared function (the
/// default), 2 the sequence inlined at each site, 3 the shared function with a plain read
/// in place of the atomic one. `NATIV64_MARK_FORM=inline|plain`.
pub(crate) fn mark_form() -> u8 {
    static F: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("NATIV64_MARK_FORM").as_deref() {
        Ok("inline") => 2,
        Ok("plain") => 3,
        _ => 1,
    })
}

/// With `NATIV64_REPLAY_FEEDBACK=1` a replay gets a feedback buffer too, so that the marks
/// run on the GPU and their cost can be timed (nothing reads the list back).
pub(crate) fn replay_feedback() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lazy_from(std::env::var_os("NATIV64_REPLAY_FEEDBACK")))
}

/// The opt-in rule: set and not `0`.
fn lazy_from(v: Option<std::ffi::OsString>) -> bool {
    v.is_some_and(|v| v != "0")
}

use super::bindless::HostBuf;
use super::{vk_try, Gpu, Result, VkError};
use ash::vk;

/// Registry indices one execute can report; the later ones are dropped (they are reported by
/// the next execute, whose marks they did not get).
pub const LIST_CAP: usize = 16384;
/// Words before the list.
const HEADER: usize = 4;

pub struct Feedback<'g> {
    gpu: &'g Gpu,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The device address of the buffer.
    pub address: vk::DeviceAddress,
    /// Words `1 ..= 3 + LIST_CAP` as of the last `end`.
    readback: HostBuf<'g>,
    /// The stamp of the last execute that began (zero: none yet).
    stamp: std::cell::Cell<u32>,
}

/// The stamp after `prev`, never zero, and whether the marks must be cleared first: after
/// `u32::MAX` the numbers come round again and an old mark could equal the new stamp.
fn next_stamp(prev: u32) -> (u32, bool) {
    match prev.checked_add(1) {
        Some(s) => (s, false),
        None => (1, true),
    }
}

impl<'g> Feedback<'g> {
    /// A buffer with marks for `marks` registry indices, zeroed. Submits once: not to be
    /// called while a submission is being recorded.
    pub fn new(gpu: &'g Gpu, marks: u32) -> Result<Feedback<'g>> {
        let d = &gpu.device;
        let words = HEADER + LIST_CAP + marks as usize;
        let size = 4 * words as u64;
        let readback = HostBuf::new(gpu, 4 * (HEADER + LIST_CAP - 1))?;
        // SAFETY: each object is destroyed on the error paths and by `Drop`.
        unsafe {
            let buffer = vk_try(
                "vkCreateBuffer",
                d.create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(
                        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    ),
                    None,
                ),
            )?;
            let req = d.get_buffer_memory_requirements(buffer);
            let Some(ty) =
                gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            else {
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
                d.free_memory(memory, None);
                d.destroy_buffer(buffer, None);
                return Err(VkError::Vk("vkBindBufferMemory", e));
            }
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            let made = Feedback {
                gpu,
                buffer,
                memory,
                address,
                readback,
                stamp: std::cell::Cell::new(0),
            };
            let header: [u32; HEADER] = [0, 0, LIST_CAP as u32, marks];
            let bytes: Vec<u8> = header.iter().flat_map(|w| w.to_le_bytes()).collect();
            // on failure `made` drops and frees the buffer
            gpu.submit_once(|d, cb| {
                d.cmd_fill_buffer(cb, buffer, 0, vk::WHOLE_SIZE, 0);
                super::replay::global_barrier(d, cb);
                d.cmd_update_buffer(cb, buffer, 0, &bytes);
                super::replay::global_barrier(d, cb);
            })?;
            Ok(made)
        }
    }

    /// Starts an execute: a stamp of its own is set and the list emptied, before any shader
    /// runs. Executes of one frame must not share a stamp: an index a shader marked and the
    /// list had no room for would never be reported again by the next one.
    pub fn begin(&self, d: &ash::Device, cb: vk::CommandBuffer) -> u32 {
        let (stamp, wrapped) = next_stamp(self.stamp.get());
        self.stamp.set(stamp);
        if wrapped {
            // SAFETY: `cb` is recording; the buffer lives as long as `self`.
            unsafe {
                d.cmd_fill_buffer(
                    cb,
                    self.buffer,
                    4 * (HEADER + LIST_CAP) as u64,
                    vk::WHOLE_SIZE,
                    0,
                )
            };
            super::replay::global_barrier(d, cb);
        }
        let bytes: Vec<u8> = [stamp, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        // SAFETY: `cb` is recording; the buffer lives as long as `self`.
        unsafe { d.cmd_update_buffer(cb, self.buffer, 0, &bytes) };
        super::replay::global_barrier(d, cb);
        stamp
    }

    /// Ends an execute: what the shaders wrote is copied for the host (made visible to it by
    /// the submission's `host_barrier`).
    pub fn end(&self, d: &ash::Device, cb: vk::CommandBuffer) {
        super::replay::global_barrier(d, cb);
        let copy = [vk::BufferCopy::default()
            .src_offset(4)
            .dst_offset(0)
            .size(self.readback.size as u64)];
        // SAFETY: `cb` is recording; both buffers live as long as `self`.
        unsafe { d.cmd_copy_buffer(cb, self.buffer, self.readback.buffer, &copy) };
    }

    /// The registry indices the last submission's shaders sampled, and whether the list
    /// overflowed. Only after a submission that went through `end`.
    pub fn collect(&self) -> (Vec<u32>, bool) {
        let word = |bytes: &[u8], k: usize| {
            u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().expect("4 bytes"))
        };
        let head = self.readback.read(0, 4 * (HEADER - 1));
        let count = word(&head, 0) as usize;
        let n = count.min(LIST_CAP);
        let list = self.readback.read(4 * (HEADER - 1), 4 * n);
        ((0..n).map(|k| word(&list, k)).collect(), count > LIST_CAP)
    }
}

impl Drop for Feedback<'_> {
    fn drop(&mut self) {
        // SAFETY: created by `new`; the queue is idle when the backend drops.
        unsafe {
            self.gpu.device.destroy_buffer(self.buffer, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod lazy_tests {
    use super::{lazy_from, next_stamp};

    #[test]
    fn stamps_count_up_from_one_and_clear_the_marks_when_they_come_round() {
        assert_eq!(next_stamp(0), (1, false));
        assert_eq!(next_stamp(1), (2, false));
        assert_eq!(next_stamp(u32::MAX - 1), (u32::MAX, false));
        assert_eq!(next_stamp(u32::MAX), (1, true));
    }

    #[test]
    fn lazy_textures_are_off_unless_the_variable_is_set_and_not_zero() {
        assert!(!lazy_from(None));
        assert!(!lazy_from(Some("0".into())));
        assert!(lazy_from(Some("1".into())));
    }
}
