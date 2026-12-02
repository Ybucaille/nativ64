//! Vulkan backend (G2.1): instance, device choice, one queue, zero-copy import of host memory
//! and a device-local image with read-back. Nothing here knows about D3D12 or windows.
//!
//! The loader (`libvulkan.so.1`) is opened at run time; a machine without it gets
//! `VkError::Load`, never a link error. Driver failures are `VkError`s, not panics.

mod bindless;
mod composite;
mod compute;
mod device;
mod draw;
mod fault;
mod format;
mod gpumem;
mod gputime;
mod image;
mod imgheap;
mod indirect;
mod inspect;
mod instance;
mod memory;
mod mesh;
#[cfg(test)]
mod mesh_tests;
mod parallel;
mod passmap;
mod pipecache;
mod pipeline;
pub(crate) mod pool;
#[cfg(test)]
mod pool_chunks_probe;
#[cfg(test)]
mod pool_sparse_probe;
mod present;
mod profile;
mod readback;
mod replay;
mod residency;
mod rgb9e5;
mod rootblock;
mod sampler;
pub(crate) mod skiptally;
mod staging;
pub(crate) mod subgroup;
mod swapchain;
mod textures;
mod watch;

use crate::fx::HashSet;
use ash::vk;
use std::fmt;
use std::sync::{Mutex, OnceLock};

pub use compute::DispatchSkips;
pub use device::Gpu;
#[cfg(test)]
pub(crate) use device::{entry, loader_lock};
pub use draw::DrawSkips;
pub use memory::{AlignedBuf, HostBuffer};
pub use present::Window;
pub use replay::{Readback, ReplayStats, VkBackend};
pub use swapchain::Swapchain;

#[derive(Debug)]
pub enum VkError {
    /// The Vulkan loader could not be opened.
    Load(String),
    /// A Vulkan call failed (name of the call, result).
    Vk(&'static str, vk::Result),
    /// No physical device is usable (or the override matched none); the text says why.
    NoDevice(String),
    /// Host pointer or length not aligned to `minImportedHostPointerAlignment`.
    Misaligned { value: usize, align: usize },
    /// No memory type satisfies the request.
    NoMemoryType,
    /// A caller mistake (zero size, ...).
    Invalid(&'static str),
}

impl fmt::Display for VkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VkError::Load(e) => write!(f, "cannot load the Vulkan loader: {e}"),
            VkError::Vk(call, r) => write!(f, "{call} failed: {r}"),
            VkError::NoDevice(e) => write!(f, "no usable Vulkan device: {e}"),
            VkError::Misaligned { value, align } => {
                write!(f, "{value:#x} is not a multiple of {align:#x}")
            }
            VkError::NoMemoryType => write!(f, "no suitable memory type"),
            VkError::Invalid(e) => write!(f, "invalid argument: {e}"),
        }
    }
}

impl std::error::Error for VkError {}

pub type Result<T> = std::result::Result<T, VkError>;

/// Attach the name of the failing call to a raw Vulkan result; a lost device is reported first
/// (`NATIV64_VK_FAULT`), whichever call saw it.
fn vk_try<T>(call: &'static str, r: ash::prelude::VkResult<T>) -> Result<T> {
    r.map_err(|e| {
        fault::on_error(e);
        VkError::Vk(call, e)
    })
}

/// `NATIV64_VA_LOG=1`: appends `+`/`-` lines (time in ms, GPU address, length, kind, detail) for
/// every device-addressable allocation we make or free, to `/tmp/nativ64-va.log` (a path
/// given as the value is used instead): maps a faulting GPU address back to its object.
pub(crate) fn va_log(add: bool, kind: &str, addr: u64, len: usize, detail: &str) {
    use std::io::Write;
    static F: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let f = F.get_or_init(|| {
        let v = std::env::var("NATIV64_VA_LOG")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")?;
        let path = if v == "1" {
            "/tmp/nativ64-va.log".to_string()
        } else {
            v
        };
        std::fs::File::create(path).ok().map(Mutex::new)
    });
    let Some(f) = f else { return };
    let ms = T0
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis();
    let _ = writeln!(
        f.lock().unwrap(),
        "{ms} {} {kind} {addr:#x} {len:#x} {detail}",
        if add { '+' } else { '-' }
    );
}

/// Print `msg` to stderr unless the same message was already printed.
fn log_once(msg: String) {
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap().insert(msg.clone()) {
        eprintln!("nativ64-gpu: {msg}");
    }
}

/// Like `log_once`, for messages that carry variable values (addresses, counts): once per
/// pattern, the numbers left out of the key, so the set stays bounded. The first message of
/// a pattern is printed in full.
fn log_once_pattern(msg: String) {
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap().insert(number_pattern(&msg)) {
        eprintln!("nativ64-gpu: {msg}");
    }
}

/// `msg` with every word that starts with a digit (`12`, `0x1f00`) replaced by `#`.
fn number_pattern(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    let mut in_number = false;
    let mut prev_alnum = false;
    for c in msg.chars() {
        let alnum = c.is_ascii_alphanumeric();
        if in_number && alnum {
            continue;
        }
        in_number = c.is_ascii_digit() && !prev_alnum;
        if in_number {
            out.push('#');
        } else {
            out.push(c);
        }
        prev_alnum = alnum;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_pattern_drops_values() {
        assert_eq!(
            number_pattern("vertex buffer 0x1f00, groups [2, 30, 1] for v4"),
            "vertex buffer #, groups [#, #, #] for v4"
        );
    }

    /// Held by every test that drains the process-wide list of changed memory
    /// (`GpuMemory::sync`, which `execute` calls): run beside one that expects a change, it
    /// could take it. Also held by the test that measures the process's shared memory.
    pub fn gpu_changes_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A `Gpu`, or None after printing the skip line (no loader or no suitable device).
    pub fn gpu_or_skip() -> Option<Gpu> {
        super::rootblock::FULL_ROOT_ADDRESS.set(true);
        match Gpu::open() {
            Ok(g) => Some(g),
            Err(e) => {
                println!("skipped: no Vulkan device ({e})");
                None
            }
        }
    }

    #[test]
    fn errors_display() {
        let e = VkError::Misaligned {
            value: 3,
            align: 4096,
        };
        assert!(e.to_string().contains("0x1000"));
    }
}
