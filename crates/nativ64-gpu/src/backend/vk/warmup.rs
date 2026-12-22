//! The card's power state during `NATIV64_GPU_TIMES`, and a load that brings it up.
//!
//! A replay is mostly idle: between two submissions the card falls to its lowest clocks and bus
//! generation, and a program timed there takes several times what it takes in the title (which
//! keeps the card busy). Timings made in different states cannot be compared. So, before a timed
//! submission, when the card has been idle (or was out of state at the last one), `Warmup` runs
//! short loads (arithmetic, plus reads and writes of device and host-visible memory, so the bus
//! is used too), each submitted and waited for: they never overlap the timed commands. A
//! sampler thread reads the card's state without privileges (`nvidia-smi` in a loop; on AMD the
//! `pp_dpm_*` files of sysfs) and the submission is timed only if the state read under the load
//! is the card's top one. Otherwise its times are marked invalid and left out of the report.
//!
//! `NATIV64_GPU_WARMUP=0` turns the load and the check off; `NATIV64_GPU_STATE_MIN=<fraction>`
//! (0.8 by default) is how close to its maximum each of core clock, memory clock and the bus
//! generation must be (the bus generation must be the maximum). `NATIV64_GPU_WARMUP=watch` is
//! for a title run: it only samples the state (every 250 ms), never loads, never waits and
//! never leaves a submission out, and the report gives the range seen.

use super::{log_once, Gpu};
use ash::{vk, Device};
use std::io::{BufRead, BufReader};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A reading of the card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct State {
    /// Core and memory clocks, now and at their maximum (MHz).
    pub gr: u32,
    pub gr_max: u32,
    pub mem: u32,
    pub mem_max: u32,
    /// The bus generation, now and at its maximum.
    pub gen: u32,
    pub gen_max: u32,
}

impl State {
    /// Whether the card is as fast as the title's state: each clock at `frac` of its maximum,
    /// the bus at its maximum generation.
    pub(super) fn in_state(&self, frac: f64) -> bool {
        let near = |v: u32, max: u32| max == 0 || f64::from(v) >= frac * f64::from(max);
        near(self.gr, self.gr_max) && near(self.mem, self.mem_max) && self.gen >= self.gen_max
    }

    pub(super) fn text(&self) -> String {
        format!(
            "{}/{} MHz core, {}/{} MHz memory, PCIe gen {}/{}",
            self.gr, self.gr_max, self.mem, self.mem_max, self.gen, self.gen_max
        )
    }
}

/// The fraction of `NATIV64_GPU_STATE_MIN`.
pub(super) fn state_min() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NATIV64_GPU_STATE_MIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|f: &f64| *f > 0.0 && *f <= 1.0)
            .unwrap_or(0.8)
    })
}

/// Whether the load and the check are on (`NATIV64_GPU_WARMUP=0` turns them off).
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NATIV64_GPU_WARMUP").as_deref() != Ok("0"))
}

/// Whether the card is only watched (`NATIV64_GPU_WARMUP=watch`): no load, no wait for a
/// reading, no submission left out, the state sampled every 250 ms and the range seen
/// reported. For a title run, which keeps the card busy and must not be delayed.
pub(super) fn watching() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NATIV64_GPU_WARMUP").as_deref() == Ok("watch"))
}

/// One line of `nvidia-smi --query-gpu=clocks.gr,clocks.max.gr,clocks.mem,clocks.max.mem,
/// pcie.link.gen.current,pcie.link.gen.max --format=csv,noheader,nounits`.
fn parse_smi(line: &str) -> Option<State> {
    let v: Vec<u32> = line
        .split(',')
        .map(|f| f.trim().parse::<u32>().ok())
        .collect::<Option<_>>()?;
    let [gr, gr_max, mem, mem_max, gen, gen_max] = v[..] else {
        return None;
    };
    Some(State {
        gr,
        gr_max,
        mem,
        mem_max,
        gen,
        gen_max,
    })
}

/// The current and the highest level of a `pp_dpm_*` file (`1: 1350Mhz *` lines).
fn parse_dpm(text: &str) -> Option<(u32, u32)> {
    let mut now = None;
    let mut max = 0;
    for l in text.lines() {
        let mhz: u32 = l
            .split_whitespace()
            .nth(1)?
            .trim_end_matches(|c: char| !c.is_ascii_digit())
            .parse()
            .ok()?;
        max = max.max(mhz);
        if l.trim_end().ends_with('*') {
            now = Some(mhz);
        }
    }
    Some((now?, max))
}

/// The generation of a `current_link_speed` value (`8.0 GT/s PCIe`).
fn gen_of_speed(text: &str) -> Option<u32> {
    let gts: f64 = text.split_whitespace().next()?.parse().ok()?;
    Some(match gts {
        s if s < 3.0 => 1,
        s if s < 6.0 => 2,
        s if s < 12.0 => 3,
        s if s < 24.0 => 4,
        _ => 5,
    })
}

/// The state of the first AMD card with `pp_dpm_sclk`.
fn read_amd() -> Option<State> {
    for e in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let dev = e.path().join("device");
        let read = |f: &str| std::fs::read_to_string(dev.join(f)).ok();
        if read("vendor").as_deref().map(str::trim) != Some("0x1002") {
            continue;
        }
        let Some((gr, gr_max)) = read("pp_dpm_sclk").as_deref().and_then(parse_dpm) else {
            continue;
        };
        let (mem, mem_max) = read("pp_dpm_mclk")
            .as_deref()
            .and_then(parse_dpm)
            .unwrap_or((0, 0));
        let gen = read("current_link_speed").as_deref().and_then(gen_of_speed);
        let gen_max = read("max_link_speed").as_deref().and_then(gen_of_speed);
        return Some(State {
            gr,
            gr_max,
            mem,
            mem_max,
            gen: gen?,
            gen_max: gen_max?,
        });
    }
    None
}

type Latest = Arc<Mutex<Option<(State, Instant)>>>;

/// A thread that keeps the latest reading of the card, every 50 ms.
pub(super) struct Sampler {
    latest: Latest,
    child: Option<std::process::Child>,
}

impl Sampler {
    /// None when neither `nvidia-smi` nor an AMD card's sysfs answers: the state is unknown.
    pub(super) fn start() -> Option<Sampler> {
        let ms = if watching() { 250 } else { 50 };
        let latest: Latest = Arc::default();
        let spawned = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=clocks.gr,clocks.max.gr,clocks.mem,clocks.max.mem,\
                 pcie.link.gen.current,pcie.link.gen.max",
                "--format=csv,noheader,nounits",
                "-lms",
                &ms.to_string(),
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .stdin(std::process::Stdio::null())
            .spawn();
        if let Ok(mut child) = spawned {
            let out = child.stdout.take()?;
            let slot = latest.clone();
            std::thread::spawn(move || {
                for l in BufReader::new(out).lines().map_while(Result::ok) {
                    if let Some(s) = parse_smi(&l) {
                        *slot.lock().unwrap() = Some((s, Instant::now()));
                    }
                }
            });
            return Some(Sampler {
                latest,
                child: Some(child),
            });
        }
        read_amd()?;
        let slot = latest.clone();
        std::thread::spawn(move || {
            // Ends with the process: the sampler is never joined.
            while let Some(s) = read_amd() {
                *slot.lock().unwrap() = Some((s, Instant::now()));
                std::thread::sleep(Duration::from_millis(ms));
            }
        });
        Some(Sampler {
            latest,
            child: None,
        })
    }

    /// The latest reading and when it came in.
    pub(super) fn latest(&self) -> Option<(State, Instant)> {
        *self.latest.lock().unwrap()
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() {
            // The process this sampler started.
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// 32-bit words per buffer (8 MiB each).
const WORDS: u32 = 2 << 20;
const GROUP: u32 = 256;
/// Loop trips of each thread: about 0.3 ms a dispatch on a 2070.
const ITERS: u32 = 512;
const PUSH: u32 = 24;
/// The wall time one submitted burst is aimed at.
const BURST: Duration = Duration::from_millis(25);

struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
}

/// The load: a pipeline, a device buffer and a host-visible one, made at the first use.
pub(super) struct Warmup {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    dev: Buf,
    host: Buf,
    /// Dispatches in one burst, adjusted toward `BURST`.
    dispatches: u32,
}

fn make_buf(gpu: &Gpu, host: bool) -> Option<Buf> {
    let d = &gpu.device;
    let len = u64::from(WORDS) * 4;
    // SAFETY: each object is destroyed on the error paths and by `Warmup::destroy`.
    unsafe {
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default().size(len).usage(
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                ),
                None,
            )
            .ok()?;
        let req = d.get_buffer_memory_requirements(buffer);
        let ty = if host {
            let flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // plain host memory when there is some: the bus is the point
            (0..gpu.mem_props.memory_type_count)
                .find(|&i| {
                    let f = gpu.mem_props.memory_types[i as usize].property_flags;
                    req.memory_type_bits & (1 << i) != 0
                        && f.contains(flags)
                        && !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .or_else(|| gpu.memory_type(req.memory_type_bits, flags))
        } else {
            gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory = ty.and_then(|ty| {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty)
                    .push_next(&mut flags),
                None,
            )
            .ok()
        });
        let Some(memory) = memory else {
            d.destroy_buffer(buffer, None);
            return None;
        };
        if d.bind_buffer_memory(buffer, memory, 0).is_err() {
            d.free_memory(memory, None);
            d.destroy_buffer(buffer, None);
            return None;
        }
        let address =
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
        Some(Buf {
            buffer,
            memory,
            address,
        })
    }
}

impl Warmup {
    pub(super) fn new(gpu: &Gpu) -> Option<Warmup> {
        let d = &gpu.device;
        let bytes = include_bytes!("warmup.spv");
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let dev = make_buf(gpu, false)?;
        let Some(host) = make_buf(gpu, true) else {
            free(d, &dev);
            return None;
        };
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH)];
        // SAFETY: device-owned objects, destroyed on the error paths and by `destroy`.
        unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                    None,
                )
                .ok();
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .ok();
            let pipeline = layout.zip(module).and_then(|(layout, module)| {
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                d.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
                .ok()
                .map(|p| p[0])
            });
            if let Some(m) = module {
                d.destroy_shader_module(m, None);
            }
            let (Some(layout), Some(pipeline)) = (layout, pipeline) else {
                if let Some(l) = layout {
                    d.destroy_pipeline_layout(l, None);
                }
                free(d, &dev);
                free(d, &host);
                return None;
            };
            Some(Warmup {
                layout,
                pipeline,
                dev,
                host,
                dispatches: 32,
            })
        }
    }

    /// Records `n` dispatches of the load, then a full barrier, in `cb` (outside a rendering
    /// instance).
    pub(super) fn record(&self, d: &Device, cb: vk::CommandBuffer, n: u32) {
        let mut push = [0u8; PUSH as usize];
        push[0..8].copy_from_slice(&self.dev.address.to_le_bytes());
        push[8..16].copy_from_slice(&self.host.address.to_le_bytes());
        push[16..20].copy_from_slice(&ITERS.to_le_bytes());
        // SAFETY: `cb` is recording; the buffers and the pipeline live until `destroy`, after
        // the queue is idle.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            let b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            for _ in 0..n {
                d.cmd_dispatch(cb, WORDS / GROUP, 1, 1);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &b,
                    &[],
                    &[],
                );
            }
            // nothing after the load starts before it is over
            let all = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &all,
                &[],
                &[],
            );
        }
    }

    /// One submitted burst, waited for; its wall time. None when the submission failed.
    pub(super) fn burst(&mut self, gpu: &Gpu) -> Option<Duration> {
        let t0 = Instant::now();
        let n = self.dispatches;
        gpu.submit_once(|d, cb| self.record(d, cb, n)).ok()?;
        let took = t0.elapsed();
        // toward BURST, never more than doubling or halving
        let ratio = (BURST.as_secs_f64() / took.as_secs_f64().max(1e-4)).clamp(0.5, 2.0);
        self.dispatches = ((f64::from(n) * ratio) as u32).clamp(1, 4096);
        Some(took)
    }

    /// The queue must be idle.
    pub(super) fn destroy(&self, d: &Device) {
        // SAFETY: made by `new`; the device is idle.
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
        }
        free(d, &self.dev);
        free(d, &self.host);
    }
}

fn free(d: &Device, b: &Buf) {
    // SAFETY: made by `make_buf`, unused by the queue.
    unsafe {
        d.destroy_buffer(b.buffer, None);
        d.free_memory(b.memory, None);
    }
}

/// How one submission's timing stands.
#[derive(Clone, Copy, Debug)]
pub(super) struct Verdict {
    /// The reading taken under the load just before the submission (None: state unknown).
    pub state: Option<State>,
    /// False when the card was out of state: the times are not comparable.
    pub valid: bool,
}

/// The load and the sampler, as `GpuTimes` uses them.
///
/// The load is recorded at the start of the timed submission's own command buffer, before its
/// first timestamp and behind a full barrier: the card is loaded until the timed commands
/// begin (a load submitted before the recording would be over by the time the recording, which
/// can take long, is done), and it cannot overlap them.
pub(super) struct Gate {
    sampler: Option<Sampler>,
    warm: Option<Warmup>,
    /// Made once; false after a failure.
    tried: bool,
    last_end: Option<Instant>,
    last_ok: bool,
    /// Dispatches of the load to record in the submission being prepared (None: none).
    load: Option<u32>,
    /// When its recording ended.
    recorded_at: Option<Instant>,
    /// Counters for the report: loads recorded, and their dispatches.
    pub(super) loads: u64,
    pub(super) dispatches: u64,
}

/// Idle for longer than this, the card has gone down: load it again.
const IDLE: Duration = Duration::from_millis(100);
/// How long the load keeps the card busy before the timed commands (`NATIV64_GPU_WARMUP_MS`).
fn load_time() -> Duration {
    static V: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let ms = std::env::var("NATIV64_GPU_WARMUP_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(250);
        Duration::from_millis(ms)
    })
}
/// How long to wait for a reading taken after the recording.
const READ_WAIT: Duration = Duration::from_millis(200);

impl Gate {
    pub(super) fn new() -> Gate {
        Gate {
            sampler: None,
            warm: None,
            tried: false,
            last_end: None,
            last_ok: false,
            load: None,
            recorded_at: None,
            loads: 0,
            dispatches: 0,
        }
    }

    /// Before the recording of a timed submission: decides whether it starts with the load (the
    /// card idle, or out of state at the last one). The first time, makes the load and
    /// measures how long a dispatch of it takes with the card up.
    pub(super) fn before(&mut self, gpu: &Gpu) {
        self.load = None;
        self.recorded_at = None;
        if !enabled() {
            return;
        }
        if !self.tried {
            self.tried = true;
            self.sampler = Sampler::start();
            self.warm = if watching() { None } else { Warmup::new(gpu) };
            if self.sampler.is_none() {
                log_once("gputime: the card's state cannot be read (no nvidia-smi, no AMD sysfs): timings are not checked".into());
            }
            match self.warm.as_mut() {
                None if watching() => {}
                None => log_once(
                    "gputime: the warm-up load could not be made: timings are not warmed".into(),
                ),
                Some(w) => {
                    // each burst adjusts its size toward 25 ms: the last ones are with the card up
                    for _ in 0..12 {
                        w.burst(gpu);
                    }
                }
            }
        }
        let idle = self.last_end.is_none_or(|t| t.elapsed() > IDLE);
        if let Some(w) = self.warm.as_ref().filter(|_| idle || !self.last_ok) {
            // `dispatches` fills BURST (25 ms) when the card is up
            let per = BURST.as_secs_f64() / f64::from(w.dispatches);
            self.load = Some(((load_time().as_secs_f64() / per) as u32).clamp(1, 100_000));
        }
    }

    /// At the start of the command buffer, before the first timestamp.
    pub(super) fn record(&mut self, d: &Device, cb: vk::CommandBuffer) {
        if let (Some(n), Some(w)) = (self.load, self.warm.as_ref()) {
            w.record(d, cb, n);
            self.loads += 1;
            self.dispatches += u64::from(n);
        }
    }

    /// At the end of the recording.
    pub(super) fn recorded(&mut self) {
        self.recorded_at = Some(Instant::now());
    }

    /// After the submission was waited for: the card's state, read after the recording (during
    /// the commands, or just after them, while the clocks have not fallen yet).
    pub(super) fn after(&mut self) -> Option<Verdict> {
        self.last_end = Some(Instant::now());
        if !enabled() {
            return None;
        }
        let Some(sampler) = self.sampler.as_ref() else {
            // nothing to read the state with
            return Some(Verdict {
                state: None,
                valid: true,
            });
        };
        if watching() {
            let state = sampler.latest().map(|r| r.0);
            self.last_ok = true;
            return Some(Verdict { state, valid: true });
        }
        let since = self.recorded_at.unwrap_or_else(Instant::now);
        let limit = Instant::now() + READ_WAIT;
        let state = loop {
            if let Some((s, _)) = sampler.latest().filter(|r| r.1 >= since) {
                break Some(s);
            }
            if Instant::now() >= limit {
                break None;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let valid = state.is_some_and(|s| s.in_state(state_min()));
        self.last_ok = valid;
        Some(Verdict { state, valid })
    }

    pub(super) fn destroy(&self, d: &Device) {
        if let Some(w) = &self.warm {
            w.destroy(d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_nvidia_smi_line_is_read() {
        let s = parse_smi("1410, 2100, 7000, 7001, 3, 3").unwrap();
        assert_eq!(
            (s.gr, s.gr_max, s.mem, s.gen, s.gen_max),
            (1410, 2100, 7000, 3, 3)
        );
        assert!(parse_smi("1410, [N/A], 7000, 7001, 3, 3").is_none());
        assert!(parse_smi("1410, 2100").is_none());
    }

    #[test]
    fn the_state_is_the_titles_when_clocks_and_bus_are_up() {
        let hot = State {
            gr: 1830,
            gr_max: 2100,
            mem: 7000,
            mem_max: 7000,
            gen: 3,
            gen_max: 3,
        };
        assert!(hot.in_state(0.8));
        // the 1410 MHz of the old runs is 67% of the top
        assert!(!State { gr: 1410, ..hot }.in_state(0.8));
        assert!(!State { gen: 1, ..hot }.in_state(0.8));
        assert!(!State { mem: 810, ..hot }.in_state(0.8));
    }

    #[test]
    fn an_amd_dpm_file_gives_the_current_and_the_top_level() {
        let t = "0: 500Mhz\n1: 1350Mhz\n2: 2400Mhz *\n";
        assert_eq!(parse_dpm(t), Some((2400, 2400)));
        assert_eq!(parse_dpm("0: 500Mhz *\n1: 2400Mhz\n"), Some((500, 2400)));
        assert_eq!(gen_of_speed("8.0 GT/s PCIe"), Some(3));
        assert_eq!(gen_of_speed("16.0 GT/s PCIe"), Some(4));
        assert_eq!(gen_of_speed("2.5 GT/s PCIe"), Some(1));
    }

    #[test]
    fn the_load_runs_and_is_waited_for() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let Some(mut w) = Warmup::new(&g) else {
            return;
        };
        for _ in 0..3 {
            assert!(w.burst(&g).is_some());
        }
        w.destroy(&g.device);
    }

    /// A diagnostic for a new card: `cargo test --release -p nativ64-gpu --lib the_load_brings -- --ignored
    /// --nocapture` prints the card's state every 100 ms, 1 s idle, 3 s under the load, 1 s idle.
    #[test]
    #[ignore]
    fn the_load_brings_the_card_up() {
        let Some(g) = super::super::tests::gpu_or_skip() else {
            return;
        };
        let (Some(mut w), Some(s)) = (Warmup::new(&g), Sampler::start()) else {
            eprintln!("no load or no sampler");
            return;
        };
        let t0 = Instant::now();
        let show = |what: &str| {
            let r = s.latest();
            eprintln!(
                "{:5.2}s {what}: {}",
                t0.elapsed().as_secs_f64(),
                r.map_or("-".into(), |r| format!(
                    "{} (read {} ms ago)",
                    r.0.text(),
                    r.1.elapsed().as_millis()
                ))
            );
        };
        for _ in 0..10 {
            std::thread::sleep(Duration::from_millis(100));
            show("idle");
        }
        let mut next = Instant::now();
        while t0.elapsed() < Duration::from_secs(4) {
            w.burst(&g);
            if Instant::now() >= next {
                show("load");
                next += Duration::from_millis(100);
            }
        }
        for _ in 0..10 {
            std::thread::sleep(Duration::from_millis(100));
            show("idle");
        }
        w.destroy(&g.device);
    }
}
