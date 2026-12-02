//! `PresentX` on Vulkan: the first resource of plane 0 is blitted to the title's window and,
//! with a dump directory, written as a PNG (`frame_00001.png`, ...).

use super::log_once;
use super::replay::{Readback, VkBackend};
use crate::d3d12::command::Rect;
use ash::vk;
use nativ64::windowing::RawSurface;
use std::path::Path;

/// The window a frame goes to: its handle, host surface and client size.
#[derive(Clone, Copy)]
pub struct Window {
    pub hwnd: usize,
    pub surface: RawSurface,
    pub size: (u32, u32),
}

/// RGBA8 bytes of a read-back image, or None for formats the dump does not convert.
pub fn rgba8(rb: &Readback) -> Option<Vec<u8>> {
    match rb.format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => Some(rb.bytes.clone()),
        // Single-channel planes (video luma/chroma) show as grey.
        vk::Format::R8_UNORM => Some(rb.bytes.iter().flat_map(|&v| [v, v, v, 255]).collect()),
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
            let mut v = rb.bytes.clone();
            v.as_chunks_mut::<4>()
                .0
                .iter_mut()
                .for_each(|p| p.swap(0, 2));
            Some(v)
        }
        _ => None,
    }
}

/// Write `rgba` (`w` x `h`, 4 bytes per pixel) as a PNG file.
pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().map_err(std::io::Error::other)?;
    writer.write_image_data(rgba).map_err(std::io::Error::other)
}

/// Set once a present came more than `NATIV64_DUMP_AFTER_SLOW=<ms>` after the previous one: from
/// then on every frame is dumped (frame numbers drift between runs, a stall marks a scene load).
static SLOW_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The presented frame that came after the stall (0 until then).
pub static SLOW_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Note a present for `NATIV64_DUMP_AFTER_SLOW`.
fn note_present_time(frame: u64) {
    static THRESHOLD: std::sync::OnceLock<Option<u128>> = std::sync::OnceLock::new();
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Some(ms) = *THRESHOLD.get_or_init(|| {
        std::env::var("NATIV64_DUMP_AFTER_SLOW")
            .ok()
            .and_then(|v| v.parse().ok())
    }) else {
        return;
    };
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap();
    let from: u64 = std::env::var("NATIV64_DUMP_FROM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if frame >= from
        && last.is_some_and(|t| now.duration_since(t).as_millis() > ms)
        && !SLOW_SEEN.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        SLOW_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
    }
    *last = Some(now);
}

/// The presented frame `NATIV64_DUMP_EVERY_S` picked for a dump (0 until the first).
static TIMED_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `NATIV64_DUMP_EVERY_S=<s>` (seconds, may be fractional): the seconds between two timed dumps.
fn timed_period() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("NATIV64_DUMP_EVERY_S")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(std::time::Duration::from_secs_f64)
    })
}

/// Whether a timed dump is due at `now`, the last one having been at `last` (None: none yet,
/// so the first present gets one).
fn timed_due(
    now: std::time::Instant,
    last: Option<std::time::Instant>,
    period: std::time::Duration,
) -> bool {
    last.is_none_or(|t| now.duration_since(t) >= period)
}

/// Picks the frame `frame` for a timed dump when the period has passed since the last one.
fn note_timed_dump(frame: u64) {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Some(period) = timed_period() else { return };
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if timed_due(now, *last, period) {
        *last = Some(now);
        TIMED_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Which presented frames are dumped: 1, 2, 4, 8, ... and every 60th, so a long run does not
/// fill the disk with 4K PNGs. `NATIV64_DUMP_FROM=<n>` skips the frames before `n` (a late frame
/// is then reached without paying for the dumps of the early ones). `NATIV64_DUMP_EVERY=<n>`
/// also keeps every `n`th frame (dense dumps around a moment of interest). With
/// `NATIV64_DUMP_EVERY_S=<s>` the 1, 2, 4, ... and every 60th frame schedule gives way to one
/// frame every `s` seconds of wall time (runs on a hidden workspace still get pictures).
pub fn dump_wanted(frame: u64) -> bool {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("NATIV64_DUMP_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let from = *FROM.get_or_init(|| {
        std::env::var("NATIV64_DUMP_FROM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    if std::env::var_os("NATIV64_DUMP_AFTER_SLOW").is_some() {
        // Waiting for the stall: no periodic dumps (each costs seconds and shifts the run); then
        // the dense dump, or only the frame `NATIV64_DUMP_DRAWS` names.
        return frame >= from
            && (super::inspect::is_draws_frame(frame)
                || (SLOW_SEEN.load(std::sync::atomic::Ordering::Relaxed)
                    && std::env::var_os("NATIV64_DUMP_DRAWS").is_none()));
    }
    if timed_period().is_some() {
        return frame >= from
            && (frame == TIMED_FRAME.load(std::sync::atomic::Ordering::Relaxed)
                || (every > 0 && frame.is_multiple_of(every)));
    }
    frame >= from
        && ((SLOW_SEEN.load(std::sync::atomic::Ordering::Relaxed)
            && std::env::var_os("NATIV64_DUMP_DRAWS").is_none())
            || frame.is_power_of_two()
            || frame.is_multiple_of(60)
            || (every > 0 && frame.is_multiple_of(every)))
}

/// The first of `planes` that `drawn` accepts, else the first plane (`planes` is not empty).
fn first_drawn(
    planes: &[(usize, Option<Rect>)],
    drawn: impl Fn(usize) -> bool,
) -> (usize, Option<Rect>) {
    planes
        .iter()
        .copied()
        .find(|&(r, _)| drawn(r))
        .unwrap_or(planes[0])
}

impl<'g> VkBackend<'g> {
    /// Dump presented images (see `dump_wanted`) as PNGs in `dir` (created when missing).
    pub fn set_dump_dir(&mut self, dir: std::path::PathBuf) {
        if let Err(e) = std::fs::create_dir_all(&dir) {
            log_once(format!("cannot create {}: {e}", dir.display()));
        }
        self.dump = Some(dir);
    }

    /// Frames presented so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Present `resource` (after the earlier submissions, which have completed): dump it, and
    /// blit `rect` of it (all when None) to `window`.
    pub fn present(&mut self, resource: usize, rect: Option<Rect>, window: Option<Window>) {
        self.present_planes(&[(resource, rect)], window);
    }

    /// Present `planes` (resource and source rectangle each): plane 0 alone, or plane 1 over
    /// plane 0 when both have an image (`composite.rs`), dumped and blitted to `window`.
    pub fn present_planes(&mut self, planes: &[(usize, Option<Rect>)], window: Option<Window>) {
        if planes.is_empty() {
            return;
        }
        let _call = super::profile::call(true, super::profile::Step::Present);
        let remaps = crate::xmem::gpu_submission();
        self.draw.mem.drop_changed();
        self.frames += 1;
        self.draw.mem.end_frame();
        note_present_time(self.frames);
        note_timed_dump(self.frames);
        let _timer = super::profile::present_timer(self.frames);
        if self.frames.is_multiple_of(60) {
            super::profile::report(self.frames, 60);
            if let Some(t) = self.times.as_mut() {
                t.report(60);
            }
        }
        if self.frames.is_multiple_of(600)
            || (super::profile::enabled() && self.frames.is_multiple_of(60))
        {
            let line = self.memory_line();
            eprintln!("{line}");
        }
        self.pass_map_present(planes);
        let composed = self.compose_planes(planes);
        // Alone, the first plane that has an image (not always plane 0) and its rectangle.
        let (resource, rect) = first_drawn(planes, |r| self.colour_image(r).is_some());
        let Some((image, w, h)) = composed.or_else(|| self.colour_image(resource)) else {
            log_once("PresentX of a resource nothing rendered to: nothing shown".into());
            return;
        };
        let source_format = match composed {
            Some(_) => super::composite::COMPOSED_FORMAT,
            None => {
                self.images[&resource]
                    .as_ref()
                    .expect("a colour image")
                    .info
                    .format
            }
        };
        if let Some(dir) = self.dump.clone().filter(|_| dump_wanted(self.frames)) {
            let t = super::profile::start();
            match composed {
                Some(_) => self.dump_image(image, w, h, source_format, &dir),
                None => self.dump_frame(resource, &dir),
            }
            super::profile::stop(super::profile::Phase::Dump, t);
        }
        if self.inspecting_at_present() {
            self.dump_targets();
        }
        // the blit's own submission takes the gate again (`present_with`), not acquire or vsync
        drop(remaps);
        let Some(win) = window else { return };
        if !self.swapchains.contains_key(&win.hwnd) {
            let sc =
                match self
                    .gpu
                    .create_swapchain_for_format(win.surface, win.size, source_format)
                {
                    Ok(sc) => Some(sc),
                    Err(e) => {
                        log_once(format!("no swapchain for the window: {e}"));
                        None
                    }
                };
            self.swapchains.insert(win.hwnd, sc);
        }
        let Some(Some(sc)) = self.swapchains.get_mut(&win.hwnd) else {
            return;
        };
        sc.set_source_format(source_format);
        sc.resize(win.size.0, win.size.1);
        // The source region: the rectangle clamped to the image, or all of it (the composed
        // image is already the planes' windows).
        let rect = if composed.is_some() { None } else { rect };
        let r = super::composite::source_window(rect, w, h);
        let result = sc.present_with(|d, cb, dst, _, extent| {
            let layer = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            // A 2D blit spans depth 0..1: a zero-thickness Z range breaks the blit VUIDs.
            let off = |x: i32, y: i32, z: i32| vk::Offset3D { x, y, z };
            let region = [vk::ImageBlit {
                src_subresource: layer,
                src_offsets: [off(r[0], r[1], 0), off(r[2], r[3], 1)],
                dst_subresource: layer,
                dst_offsets: [
                    off(0, 0, 0),
                    off(extent.width as i32, extent.height as i32, 1),
                ],
            }];
            // SAFETY: `cb` is recording; the source is in GENERAL, the target in
            // TRANSFER_DST_OPTIMAL; the source image outlives the submission.
            unsafe {
                d.cmd_blit_image(
                    cb,
                    image,
                    vk::ImageLayout::GENERAL,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                    vk::Filter::LINEAR,
                )
            };
        });
        if let Err(e) = result {
            log_once(format!("present failed: {e}"));
        }
    }

    fn dump_frame(&mut self, resource: usize, dir: &Path) {
        let Some(rb) = self.read_back(resource) else {
            return;
        };
        self.write_dump(&rb, dir);
    }

    /// Dumps the composed image (4 bytes per pixel).
    fn dump_image(&mut self, image: vk::Image, w: u32, h: u32, format: vk::Format, dir: &Path) {
        if let Some(rb) = self.read_back_image(image, w, h, 4, format) {
            self.write_dump(&rb, dir);
        }
    }

    fn write_dump(&self, rb: &Readback, dir: &Path) {
        let Some(rgba) = rgba8(rb) else {
            log_once(format!("the dump does not convert {:?}", rb.format));
            return;
        };
        let path = dir.join(format!("frame_{:05}.png", self.frames));
        if let Err(e) = write_png(&path, rb.width, rb.height, &rgba) {
            log_once(format!("cannot write {}: {e}", path.display()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alone_falls_back_to_the_first_drawn_plane() {
        let r: Rect = [0, 0, 4, 4];
        let planes = [(1, None), (2, Some(r))];
        assert_eq!(first_drawn(&planes, |x| x == 2), (2, Some(r)));
        assert_eq!(first_drawn(&planes, |_| true), (1, None));
        assert_eq!(first_drawn(&planes, |_| false), (1, None));
    }

    #[test]
    fn timed_dumps_follow_the_period() {
        use std::time::{Duration, Instant};
        let t = Instant::now();
        let p = Duration::from_secs(60);
        assert!(timed_due(t, None, p));
        assert!(!timed_due(t + Duration::from_secs(59), Some(t), p));
        assert!(timed_due(t + Duration::from_secs(60), Some(t), p));
    }

    #[test]
    fn dump_subset() {
        let picked: Vec<u64> = (1..=130).filter(|&f| dump_wanted(f)).collect();
        assert_eq!(picked, [1, 2, 4, 8, 16, 32, 60, 64, 120, 128]);
    }

    #[test]
    fn single_channel_plane_is_grey() {
        let rb = Readback {
            width: 2,
            height: 1,
            format: vk::Format::R8_UNORM,
            bytes: vec![7, 9],
        };
        assert_eq!(rgba8(&rb).unwrap(), [7, 7, 7, 255, 9, 9, 9, 255]);
    }

    #[test]
    fn bgra_is_swapped_to_rgba() {
        let rb = Readback {
            width: 1,
            height: 1,
            format: vk::Format::B8G8R8A8_UNORM,
            bytes: vec![1, 2, 3, 4],
        };
        assert_eq!(rgba8(&rb).unwrap(), [3, 2, 1, 4]);
        let rb = Readback {
            format: vk::Format::R16_UNORM,
            ..rb
        };
        assert!(rgba8(&rb).is_none());
    }
}
