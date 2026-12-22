//! Where DXGI swapchains show their frames: one Vulkan device for the process (opened at first
//! use, also the adapter DXGI reports) and one Vulkan swapchain per window.

use crate::backend::vk::{AdapterInfo, Gpu, Swapchain};
use nativ64::windowing::{window_client_size, window_surface};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// What the adapter reports when no Vulkan device opens.
pub struct Adapter {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub vram: u64,
}

/// The most video memory the adapter admits: the project's VRAM budget, so a title sizing its
/// pools from `DedicatedVideoMemory` stays inside it.
const VRAM_CAP: u64 = 4 << 30;

static GPU: OnceLock<Option<&'static Gpu>> = OnceLock::new();

/// The process's Vulkan device (None, logged once, when none opens).
pub fn gpu() -> Option<&'static Gpu> {
    *GPU.get_or_init(|| match Gpu::open() {
        Ok(mut g) => {
            eprintln!("nativ64-gpu: DXGI adapter on {}", g.name());
            // Pipelines built in earlier runs come back from the cache file instead of
            // stalling the frames that first need them.
            g.persist_pipelines();
            let g: &'static Gpu = Box::leak(Box::new(g));
            crate::backend::save_at_exit(g);
            Some(g)
        }
        Err(e) => {
            eprintln!("nativ64-gpu: no Vulkan for DXGI ({e}); a software-like adapter is reported");
            None
        }
    })
}

/// The adapter DXGI describes.
pub fn adapter() -> Adapter {
    match gpu() {
        Some(g) => {
            let AdapterInfo {
                vendor_id,
                device_id,
                vram,
            } = g.adapter_info();
            Adapter {
                name: g.name().to_string(),
                vendor_id,
                device_id,
                vram: vram.min(VRAM_CAP),
            }
        }
        None => Adapter {
            name: "nativ64 adapter".into(),
            vendor_id: 0x1414,
            device_id: 0x8c,
            vram: 1 << 30,
        },
    }
}

struct Chain(Swapchain<'static>);
// SAFETY: the swapchain's Vulkan handles are plain ids and its staging mapping is only touched
// through `&mut` under the `CHAINS` lock.
unsafe impl Send for Chain {}

static CHAINS: Mutex<Option<HashMap<usize, Chain>>> = Mutex::new(None);
static FRAMES: Mutex<u64> = Mutex::new(0);

fn dump_dir() -> Option<PathBuf> {
    std::env::var_os("NATIV64_DUMP_FRAMES")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
}

/// Whether the frame about to be presented is written to `NATIV64_DUMP_FRAMES` (it then
/// goes through host memory).
pub fn next_frame_dumped() -> bool {
    let next = *FRAMES.lock().unwrap_or_else(|e| e.into_inner()) + 1;
    if dump_dir().is_none() {
        return false;
    }
    crate::backend::vk::note_timed_dump(next);
    crate::backend::vk::dump_wanted(next)
}

/// Counts a presented frame (logged at powers of two) and returns its number.
fn new_frame(w: u32, h: u32, hwnd: usize) -> u64 {
    let frame = {
        let mut f = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        *f += 1;
        *f
    };
    if frame == 1 || frame.is_power_of_two() {
        eprintln!("nativ64-gpu: DXGI present {frame}: {w}x{h} into window {hwnd:#x}");
    }
    nativ64::gameinput::set_presented_frame(frame);
    profile_tick(frame);
    frame
}

/// Shows `w` x `h` pixels (R, G, B, A bytes) in `hwnd`. Never fails for the title: a window
/// without a surface or a device that cannot present is logged once and skipped.
pub fn present(hwnd: usize, w: u32, h: u32, rgba: &[u8]) {
    let frame = new_frame(w, h, hwnd);
    if let Some(dir) = dump_dir() {
        crate::backend::vk::note_timed_dump(frame);
        if crate::backend::vk::dump_wanted(frame) {
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("frame_{frame:05}.png"));
            if let Err(e) = crate::backend::vk::write_png(&path, w, h, rgba) {
                eprintln!("nativ64-gpu: dump {}: {e}", path.display());
            }
            super::render::dump_last_target(&dir, frame);
        }
    }
    with_chain(hwnd, (w, h), |sc| sc.present_rgba(w, h, rgba));
}

/// Shows the device image `image` (`w` x `h`, UNORM, `GENERAL` layout, its drawing already
/// submitted) in `hwnd`, scaled to the window.
pub fn present_image(hwnd: usize, w: u32, h: u32, image: ash::vk::Image, format: ash::vk::Format) {
    new_frame(w, h, hwnd);
    with_chain(hwnd, (w, h), |sc| sc.present_image(image, format, w, h));
}

/// Runs `show` on the window's swapchain (made at first use, resized to the window).
fn with_chain(
    hwnd: usize,
    fallback: (u32, u32),
    show: impl FnOnce(&mut Swapchain<'static>) -> crate::backend::vk::Result<bool>,
) {
    let Some(gpu) = gpu() else { return };
    let mut chains = CHAINS.lock().unwrap_or_else(|e| e.into_inner());
    let chains = chains.get_or_insert_with(HashMap::new);
    let size = window_client_size(hwnd).map(|(a, b)| (a.max(0) as u32, b.max(0) as u32));
    if let std::collections::hash_map::Entry::Vacant(e) = chains.entry(hwnd) {
        let Some(surface) = window_surface(hwnd) else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| eprintln!("nativ64-gpu: window {hwnd:#x} has no surface yet"));
            return;
        };
        match gpu.create_swapchain(surface, size.unwrap_or(fallback)) {
            Ok(sc) => {
                e.insert(Chain(sc));
            }
            Err(e) => {
                eprintln!("nativ64-gpu: swapchain for window {hwnd:#x}: {e}");
                return;
            }
        }
    }
    let Some(Chain(sc)) = chains.get_mut(&hwnd) else {
        return;
    };
    if let Some((cw, ch)) = size {
        sc.resize(cw, ch);
    }
    if !sc.follow_window(hwnd) {
        return;
    }
    if let Err(e) = show(sc) {
        eprintln!("nativ64-gpu: present: {e}");
    }
}

/// Frames between two profile lines.
const PROFILE_EVERY: u64 = 300;

/// With `NATIV64_PROFILE`: every `PROFILE_EVERY` frames, one line with the frame rate, the
/// frame times and what the D3D11 renderer did per frame, plus the process's memory.
fn profile_tick(frame: u64) {
    use crate::backend::vk::dxrender::{profiling, stats};
    use std::time::Instant;
    struct Window {
        start: Instant,
        last: Instant,
        worst: f64,
    }
    static WIN: Mutex<Option<Window>> = Mutex::new(None);
    if !profiling() {
        return;
    }
    let now = Instant::now();
    let mut g = WIN.lock().unwrap_or_else(|e| e.into_inner());
    let w = g.get_or_insert(Window {
        start: now,
        last: now,
        worst: 0.0,
    });
    w.worst = w.worst.max(now.duration_since(w.last).as_secs_f64() * 1e3);
    w.last = now;
    if !frame.is_multiple_of(PROFILE_EVERY) {
        return;
    }
    let secs = now.duration_since(w.start).as_secs_f64().max(1e-9);
    let n = PROFILE_EVERY as f64;
    let [flushes, wait, draws, disp, buf, tex, pipes, pipe_ns, reads, statics, read_wait, gpu, passes] =
        stats::take();
    let mib = |b: u64| b as f64 / n / (1 << 20) as f64;
    let (rss, hwm) = memory_kib();
    eprintln!(
        "nativ64-profile: d3d11 frame {frame}: {:.1} fps, frame avg {:.1} ms max {:.1} ms; \
         per frame: {:.1} batches, wait {:.1} ms (read-backs {:.1}), gpu {:.1} ms, {:.0} draws in {:.0} passes, {:.0} dispatches, copied \
         {:.1} MiB (textures {:.1}), {:.1} read-backs, {:.1} static uploads; {pipes} pipelines in {:.0} ms; \
         rss {} MiB, peak {} MiB",
        n / secs,
        secs * 1e3 / n,
        w.worst,
        flushes as f64 / n,
        wait as f64 / 1e6 / n,
        read_wait as f64 / 1e6 / n,
        gpu as f64 / 1e6 / n,
        draws as f64 / n,
        passes as f64 / n,
        disp as f64 / n,
        mib(buf),
        mib(tex),
        reads as f64 / n,
        statics as f64 / n,
        pipe_ns as f64 / 1e6,
        rss >> 10,
        hwm >> 10,
    );
    for (site, count, ns) in stats::take_sites().iter().take(6) {
        eprintln!(
            "nativ64-profile:   read-back {:.2}/frame, {:.2} ms/frame: {site}",
            *count as f64 / n,
            *ns as f64 / 1e6 / n
        );
    }
    *w = Window {
        start: now,
        last: now,
        worst: 0.0,
    };
}

/// The process's resident and peak resident memory, in KiB (`/proc/self/status`).
fn memory_kib() -> (u64, u64) {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|v| v.split_whitespace().next()?.parse().ok())
            .unwrap_or(0)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// Forgets the window's swapchain (the window goes away or the title makes another).
pub fn forget(hwnd: usize) {
    if let Some(m) = CHAINS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&hwnd);
    }
}
