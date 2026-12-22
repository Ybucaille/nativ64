//! `WindowBackend` over Wayland (`wayland-client` with `system`, so the raw `wl_display *` and
//! `wl_surface *` exist for Vulkan; `libwayland-client` is opened at run time).
//!
//! Thread model: the backend sits in the global `Mutex` of `nativ64::windowing`, and every hook
//! (`on_create`, `on_show`, `on_destroy`, `poll_events`) runs on the title thread that owns the
//! window, so the main event queue is only ever read from one thread at a time. The connection
//! is made in `new()` (to fail early without a compositor); globals are bound and the queue is
//! created on the first `on_create`. Nothing here blocks except that one roundtrip.
//!
//! The one exception is `xdg_wm_base`, which lives on its own event queue served by a small
//! helper thread (`ping_loop`): the compositor's `ping` must be answered even while the title
//! does not poll for a long time (loading), or the window is flagged "not responding". The
//! helper polls the shared socket without holding a read intent (20 ms timeout, so it
//! sees the stop flag) and dispatches only its own queue; everything created from `xdg_wm_base`
//! (`xdg_surface`, `xdg_toplevel`) is still put on the main queue. Events it reads for the main
//! queue just wait there for the next `poll_events`. The thread is joined when the backend drops.
//!
//! One `xdg_toplevel` per HWND. We never attach a buffer ourselves: the window is mapped by the
//! first buffer the Vulkan swapchain presents, and `on_show(false)` unmaps it by attaching a
//! null buffer; `on_show(true)` then makes the initial commit again. `surface_state` says when the
//! configure came and a present may map the window. `renew_surface` swaps the toplevel for a new
//! one when the compositor holds the old surface's commits back (`backend/vk/refusals.rs`).
//! The compositor's size hint (`xdg_toplevel.configure`) becomes `WM_SIZE`; the swapchain
//! picks its extent from `client_size`. Server-side decorations are requested when
//! `xdg-decoration` is offered, otherwise the window has none. Focus comes from the
//! `activated` toplevel state (`WM_ACTIVATE`).
//!
//! Keyboard: `wl_seat` (version <= 5) is bound on the main queue, so its events arrive in
//! `poll_events`; a `wl_keyboard` is held while the seat has the capability. The keymap fd is
//! closed unread: `wl_keyboard.key` codes are raw evdev codes, mapped by `key_button` to
//! gamepad bits (Enter / Space = A; Escape / Backspace = B; X; Y; arrows = dpad; Tab = View;
//! M = Menu; Q / E = shoulders; positions of a QWERTY layout). The pressed set is folded to a
//! mask and handed to `gameinput::set_keyboard_buttons` on each change; key repeat does not
//! change the set, and `leave` releases everything. The same events also become `WM_KEYDOWN` /
//! `WM_KEYUP` (repeats too) and, from `wl_pointer`, `WM_MOUSEMOVE`, the button and wheel
//! messages, through `nativ64::keyboard` (US layout, evdev codes, window at the screen origin).

use nativ64::gameinput;
use nativ64::keyboard;
use nativ64::windowing::{
    Msg, RawSurface, SurfaceState, WindowBackend, SIZE_MAXIMIZED, SIZE_RESTORED, WA_ACTIVE,
    WM_ACTIVATE, WM_CLOSE, WM_SIZE,
};
use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{
    wl_compositor, wl_keyboard, wl_output, wl_pointer, wl_registry, wl_seat, wl_surface,
};
use wayland_client::WEnum;
use wayland_client::{
    delegate_noop, Connection, Dispatch, DispatchError, EventQueue, Proxy, QueueHandle,
};
use wayland_protocols::xdg::decoration::zv1::client::{
    zxdg_decoration_manager_v1::ZxdgDecorationManagerV1,
    zxdg_toplevel_decoration_v1::{self, ZxdgToplevelDecorationV1},
};
use wayland_protocols::xdg::shell::client::{
    xdg_surface::{self, XdgSurface},
    xdg_toplevel::{self, XdgToplevel},
    xdg_wm_base::{self, XdgWmBase},
};

#[derive(Debug)]
pub enum WaylandError {
    /// No compositor reachable (`WAYLAND_DISPLAY` unset, socket missing, no libwayland...).
    Connect(String),
}

impl std::fmt::Display for WaylandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WaylandError::Connect(e) => write!(f, "cannot connect to a Wayland compositor: {e}"),
        }
    }
}

impl std::error::Error for WaylandError {}

// ---- Pure message mapping (unit-tested without a compositor) ----

fn makelong(lo: i32, hi: i32) -> isize {
    ((lo as u16 as u32) | ((hi as u16 as u32) << 16)) as isize
}

/// Toplevel states of an `xdg_toplevel.configure`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct States {
    maximized: bool,
    fullscreen: bool,
    activated: bool,
    /// The compositor does not show the window.
    suspended: bool,
}

fn decode_states(states: &[u8]) -> States {
    let mut out = States::default();
    for c in states.as_chunks::<4>().0 {
        match u32::from_ne_bytes(*c) {
            1 => out.maximized = true,
            2 => out.fullscreen = true,
            4 => out.activated = true,
            9 => out.suspended = true,
            _ => {}
        }
    }
    out
}

/// Whether a window is surely on a screen: the compositor put it on an output or gave it the
/// focus, and did not suspend it.
fn on_screen(outputs: usize, states: States) -> bool {
    !states.suspended && (outputs > 0 || states.activated)
}

/// Dispatches what `step` has queued. An event naming a surface we have destroyed since (the
/// keyboard or the pointer leaving a replaced window) cannot be decoded: `wayland-client`
/// reports it as a bad message and drops it alone, the connection is good.
fn dispatch_all(mut step: impl FnMut() -> Result<usize, DispatchError>) -> Result<(), String> {
    loop {
        match step() {
            Ok(_) => return Ok(()),
            Err(DispatchError::BadMessage { .. }) => {}
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// The `WM_SIZE` for a compositor size hint, or None when it changes nothing. A hint of 0 on
/// an axis means "your choice": that axis keeps its current value.
fn size_msg(
    hwnd: usize,
    cur: (i32, i32),
    hint: (i32, i32),
    maximized: bool,
) -> Option<(Msg, (i32, i32))> {
    let new = (
        if hint.0 > 0 { hint.0 } else { cur.0 },
        if hint.1 > 0 { hint.1 } else { cur.1 },
    );
    if new == cur {
        return None;
    }
    let kind = if maximized {
        SIZE_MAXIMIZED
    } else {
        SIZE_RESTORED
    };
    Some((Msg::new(hwnd, WM_SIZE, kind, makelong(new.0, new.1)), new))
}

/// `WM_ACTIVATE` on a focus change (`WA_INACTIVE` is 0).
fn activate_msg(hwnd: usize, was: bool, now: bool) -> Option<Msg> {
    (was != now).then(|| Msg::new(hwnd, WM_ACTIVATE, if now { WA_ACTIVE } else { 0 }, 0))
}

/// The gamepad bit of a Linux evdev key code (0 when the key does nothing).
fn key_button(code: u32) -> u32 {
    match code {
        28 | 57 => gameinput::A, // Enter, Space
        1 | 14 => gameinput::B,  // Escape, Backspace
        45 => gameinput::X,      // X
        21 => gameinput::Y,      // Y
        103 => gameinput::UP,
        108 => gameinput::DOWN,
        105 => gameinput::LEFT,
        106 => gameinput::RIGHT,
        15 => gameinput::VIEW,           // Tab
        50 => gameinput::MENU,           // M
        16 => gameinput::LEFT_SHOULDER,  // Q
        18 => gameinput::RIGHT_SHOULDER, // E
        _ => 0,
    }
}

/// The buttons held for a set of pressed evdev codes.
fn keys_mask(pressed: &[u32]) -> u32 {
    pressed.iter().fold(0, |m, &c| m | key_button(c))
}

/// Press or release `code` in the set; true when the set changed (repeats change nothing).
fn apply_key(pressed: &mut Vec<u32>, code: u32, down: bool) -> bool {
    match (pressed.iter().position(|&c| c == code), down) {
        (None, true) => {
            pressed.push(code);
            true
        }
        (Some(i), false) => {
            pressed.swap_remove(i);
            true
        }
        _ => false,
    }
}

// ---- Wayland state ----

struct Win {
    surface: wl_surface::WlSurface,
    xdg: XdgSurface,
    top: XdgToplevel,
    deco: Option<ZxdgToplevelDecorationV1>,
    size: (i32, i32),
    /// Latest size hint and states from `xdg_toplevel.configure`, applied at the next
    /// `xdg_surface.configure`.
    pending: Option<((i32, i32), States)>,
    states: States,
    title: String,
    /// A first `xdg_surface.configure` was acknowledged: a buffer may be attached.
    configured: bool,
    /// False between `on_show(false)` and `on_show(true)`.
    shown: bool,
    /// The outputs the surface is on.
    outputs: Vec<wl_output::WlOutput>,
}

impl Win {
    /// Destroys the window's objects, the role before the surface.
    fn destroy(self) {
        if let Some(d) = &self.deco {
            d.destroy();
        }
        self.top.destroy();
        self.xdg.destroy();
        self.surface.destroy();
    }
}

/// State of the ping queue: `xdg_wm_base.ping` needs nothing but the object itself.
struct Ping;

/// The helper thread answering `xdg_wm_base.ping`; stopped and joined on drop.
struct PingThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for PingThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// How long the ping thread sleeps in `poll` before it re-checks its queue and the stop flag.
/// Short, because another thread (the title's pump, the Vulkan WSI) may read the shared socket
/// and park the `ping` in our queue without waking our `poll`.
const PING_POLL_MS: i32 = 20;

/// Wait until `fd` is readable or `timeout_ms` elapsed, WITHOUT holding a libwayland read intent
/// (a held intent makes every other reader of the connection wait for us).
fn wait_readable(fd: std::os::fd::RawFd, timeout_ms: i32) -> bool {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid pollfd for the duration of the call.
    unsafe { libc::poll(&mut p, 1, timeout_ms) > 0 }
}

/// One turn of the ping thread: answer what is queued, then read the socket if it has data.
/// Returns false when the connection is gone.
fn ping_step(conn: &Connection, queue: &mut EventQueue<Ping>, st: &mut Ping) -> bool {
    if queue.dispatch_pending(st).is_err() || flush(conn).is_err() {
        return false;
    }
    let Some(guard) = queue.prepare_read() else {
        // Events are pending in libwayland's own queue: let them be dispatched.
        std::thread::sleep(std::time::Duration::from_millis(2));
        return true;
    };
    // Poll before committing: the intent is only held for the instant of the read, so a busy
    // title thread can never be stuck behind us, nor we behind it for long.
    if !wait_readable(guard.connection_fd().as_raw_fd(), 0) {
        drop(guard);
        let fd = conn.backend().poll_fd().as_raw_fd();
        wait_readable(fd, PING_POLL_MS);
        return true;
    }
    match guard.read() {
        Err(wayland_client::backend::WaylandError::Io(e))
            if e.kind() == std::io::ErrorKind::WouldBlock =>
        {
            true
        }
        Err(_) => false,
        Ok(_) => true,
    }
}

/// Serve `queue` (the `xdg_wm_base` queue) until `stop` is set or the connection fails.
fn ping_loop(conn: Connection, mut queue: EventQueue<Ping>, stop: Arc<AtomicBool>) {
    let mut st = Ping;
    while !stop.load(Ordering::Relaxed) {
        if !ping_step(&conn, &mut queue, &mut st) {
            eprintln!("nativ64-gpu: wayland: ping thread stopped (connection lost)");
            return;
        }
    }
}

/// Time the title gets to quit after `WM_CLOSE` before the run is ended for it.
const CLOSE_GRACE: std::time::Duration = std::time::Duration::from_secs(2);
static CLOSE_ARMED: AtomicBool = AtomicBool::new(false);

/// A console title has no window-close path, so it never quits on `WM_CLOSE`. Arms (once) a
/// detached timer that ends the process with status 0, like `--timeout` ends it with 124.
/// Returns whether this call armed the timer.
fn arm_close_exit(armed: &AtomicBool, grace: std::time::Duration) -> bool {
    if armed.swap(true, Ordering::SeqCst) {
        return false;
    }
    let _ = std::thread::Builder::new()
        .name("n64-closetimer".into())
        .spawn(move || {
            std::thread::sleep(grace);
            let msg = b"nativ64: window closed\n";
            // SAFETY: async-signal-safe write of a static buffer, then immediate process exit.
            unsafe {
                libc::write(2, msg.as_ptr().cast(), msg.len());
                libc::_exit(0)
            }
        });
    true
}

struct State {
    wm_base: Option<XdgWmBase>,
    compositor: Option<wl_compositor::WlCompositor>,
    deco_mgr: Option<ZxdgDecorationManagerV1>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    /// The windows holding the keyboard and the pointer (0: none).
    key_focus: usize,
    pointer_focus: usize,
    pressed: Vec<u32>,
    wins: HashMap<usize, Win>,
    out: Vec<Msg>,
}

struct Live {
    queue: EventQueue<State>,
    state: State,
}

pub struct WaylandBackend {
    conn: Connection,
    live: Option<Live>,
    ping: Option<PingThread>,
    /// A protocol or socket error happened: the backend stops dispatching.
    dead: bool,
}

impl WaylandBackend {
    /// Connect to the compositor named by the environment. An error, never a panic, when
    /// there is none.
    pub fn new() -> Result<WaylandBackend, WaylandError> {
        // `connect_to_env` panics inside libwayland-sys when the library is missing with
        // `dlopen`; the check below keeps that out of the picture.
        if std::env::var_os("WAYLAND_DISPLAY").is_none()
            && std::env::var_os("WAYLAND_SOCKET").is_none()
        {
            return Err(WaylandError::Connect("WAYLAND_DISPLAY is not set".into()));
        }
        let conn = std::panic::catch_unwind(Connection::connect_to_env)
            .map_err(|_| WaylandError::Connect("libwayland-client could not be loaded".into()))?
            .map_err(|e| WaylandError::Connect(e.to_string()))?;
        Ok(WaylandBackend {
            conn,
            live: None,
            ping: None,
            dead: false,
        })
    }

    /// Bind the globals and create the event queue (first use only). False when the
    /// compositor lacks what we need.
    fn ensure_live(&mut self) -> bool {
        if self.dead {
            return false;
        }
        if self.live.is_some() {
            return true;
        }
        let (globals, mut queue) = match registry_queue_init::<State>(&self.conn) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("nativ64-gpu: wayland: registry: {e}");
                self.dead = true;
                return false;
            }
        };
        let qh = queue.handle();
        let ping_queue = self.conn.new_event_queue::<Ping>();
        let mut state = State {
            wm_base: globals.bind(&ping_queue.handle(), 1..=6, ()).ok(),
            compositor: globals.bind(&qh, 1..=6, ()).ok(),
            deco_mgr: globals.bind(&qh, 1..=1, ()).ok(),
            keyboard: None,
            pointer: None,
            key_focus: 0,
            pointer_focus: 0,
            pressed: Vec::new(),
            wins: HashMap::new(),
            out: Vec::new(),
        };
        if state.wm_base.is_none() || state.compositor.is_none() {
            eprintln!("nativ64-gpu: wayland: the compositor has no xdg_wm_base/wl_compositor");
            self.dead = true;
            return false;
        }
        // Bound so that `wl_surface.enter` tells which output shows a window; the queue keeps them.
        globals.contents().with_list(|l| {
            for g in l.iter().filter(|g| g.interface == "wl_output") {
                let _: wl_output::WlOutput = globals.registry().bind(g.name, 1, &qh, ());
            }
        });
        // The seat proxy is kept by the queue; its capability events create the keyboard.
        let _seat: Option<wl_seat::WlSeat> = globals.bind(&qh, 1..=5, ()).ok();
        let _ = queue.roundtrip(&mut state);
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let (conn, stop) = (self.conn.clone(), stop.clone());
            std::thread::Builder::new()
                .name("nativ64-wl-ping".into())
                .spawn(move || ping_loop(conn, ping_queue, stop))
        };
        match handle {
            Ok(h) => {
                self.ping = Some(PingThread {
                    stop,
                    handle: Some(h),
                })
            }
            Err(e) => eprintln!("nativ64-gpu: wayland: ping thread: {e}"),
        }
        self.live = Some(Live { queue, state });
        true
    }

    /// Read and dispatch what the compositor sent, without waiting. The messages for the title
    /// stay in `State::out` until its next `poll_events`.
    fn pump(&mut self) {
        let Some(live) = self.live.as_mut().filter(|_| !self.dead) else {
            return;
        };
        let conn = &self.conn;
        let step = |live: &mut Live| -> Result<(), String> {
            dispatch_all(|| live.queue.dispatch_pending(&mut live.state))?;
            flush(conn)?;
            if let Some(guard) = live.queue.prepare_read() {
                let mut p = libc::pollfd {
                    fd: guard.connection_fd().as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: one valid pollfd, zero timeout.
                if unsafe { libc::poll(&mut p, 1, 0) } > 0 {
                    match guard.read() {
                        Err(wayland_client::backend::WaylandError::Io(e))
                            if e.kind() == std::io::ErrorKind::WouldBlock => {}
                        Err(e) => return Err(e.to_string()),
                        Ok(_) => {}
                    }
                } else {
                    drop(guard);
                }
            }
            dispatch_all(|| live.queue.dispatch_pending(&mut live.state))
        };
        if let Err(e) = step(live) {
            self.fail("connection lost", e);
        }
    }

    fn fail(&mut self, what: &str, e: impl std::fmt::Display) {
        eprintln!("nativ64-gpu: wayland: {what}: {e}");
        self.dead = true;
    }
}

impl WindowBackend for WaylandBackend {
    fn on_create(&mut self, hwnd: usize, w: i32, h: i32, title: &str) {
        if !self.ensure_live() {
            return;
        }
        let live = self.live.as_mut().unwrap();
        let qh = live.queue.handle();
        let Some(win) = live.state.make_window(&qh, hwnd, (w, h), title) else {
            return;
        };
        live.state.wins.insert(hwnd, win);
        if let Err(e) = flush(&self.conn) {
            self.fail("flush", e);
        }
    }

    fn on_show(&mut self, hwnd: usize, visible: bool) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        let Some(win) = live.state.wins.get_mut(&hwnd) else {
            return;
        };
        if !visible {
            // A null buffer unmaps the toplevel.
            win.surface.attach(None, 0, 0);
            win.surface.commit();
            win.shown = false;
            win.configured = false;
            win.outputs.clear();
            let _ = flush(&self.conn);
        } else if !win.shown {
            // An unmapped toplevel starts over: a commit without a buffer, a configure, then the
            // swapchain's next present maps it.
            win.shown = true;
            win.surface.commit();
            let _ = flush(&self.conn);
        }
    }

    fn on_destroy(&mut self, hwnd: usize) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        if let Some(w) = live.state.wins.remove(&hwnd) {
            w.destroy();
            let _ = flush(&self.conn);
        }
    }

    fn poll_events(&mut self) -> Vec<Msg> {
        self.pump();
        match self.live.as_mut() {
            Some(live) if !self.dead => std::mem::take(&mut live.state.out),
            _ => Vec::new(),
        }
    }

    fn surface(&self, hwnd: usize) -> Option<RawSurface> {
        let w = self.live.as_ref()?.state.wins.get(&hwnd)?;
        Some(RawSurface::Wayland {
            display: self.conn.backend().display_ptr().cast(),
            surface: w.surface.id().as_ptr().cast(),
        })
    }

    fn client_size(&self, hwnd: usize) -> Option<(i32, i32)> {
        Some(self.live.as_ref()?.state.wins.get(&hwnd)?.size)
    }

    fn surface_state(&mut self, hwnd: usize) -> SurfaceState {
        let win = |b: &Self| {
            let w = b.live.as_ref()?.state.wins.get(&hwnd)?;
            Some((w.shown, w.configured, on_screen(w.outputs.len(), w.states)))
        };
        // The configure may be waiting in the socket while the title does not poll.
        if win(self).is_some_and(|(shown, configured, _)| shown && !configured) {
            self.pump();
        }
        match win(self) {
            Some((false, ..)) => SurfaceState::Hidden,
            Some((_, false, _)) => SurfaceState::Waiting,
            Some((.., visible)) => SurfaceState::Ready { visible },
            None => SurfaceState::Ready { visible: false },
        }
    }

    fn renew_surface(&mut self, hwnd: usize) -> bool {
        let Some(live) = self.live.as_mut().filter(|_| !self.dead) else {
            return false;
        };
        let qh = live.queue.handle();
        let st = &mut live.state;
        let Some(old) = st.wins.get(&hwnd).filter(|w| w.shown) else {
            return false;
        };
        let Some(mut new) = st.make_window(&qh, hwnd, old.size, &old.title) else {
            return false;
        };
        if old.states.fullscreen {
            new.top.set_fullscreen(None);
        } else if old.states.maximized {
            new.top.set_maximized();
        }
        // The title keeps its focus: the new window's first configure says if that changed.
        new.states.activated = old.states.activated;
        // The old surface's `leave` can no longer be read: let go of its keys and pointer here.
        st.forget_focus(hwnd);
        if let Some(old) = st.wins.insert(hwnd, new) {
            old.destroy();
        }
        if let Err(e) = flush(&self.conn) {
            self.fail("flush", e);
        }
        true
    }
}

/// Flush the outgoing requests; a full socket (`EAGAIN`) is not an error, the rest goes out
/// at the next poll.
fn flush(conn: &Connection) -> Result<(), String> {
    match conn.flush() {
        Err(wayland_client::backend::WaylandError::Io(e))
            if e.kind() == std::io::ErrorKind::WouldBlock =>
        {
            Ok(())
        }
        Err(e) => Err(e.to_string()),
        Ok(()) => Ok(()),
    }
}

delegate_noop!(State: ignore wl_compositor::WlCompositor);
delegate_noop!(State: ignore wl_output::WlOutput);
delegate_noop!(State: ignore ZxdgDecorationManagerV1);
delegate_noop!(State: ignore ZxdgToplevelDecorationV1);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl State {
    /// A new toplevel, waiting for its first configure.
    fn make_window(
        &self,
        qh: &QueueHandle<State>,
        hwnd: usize,
        size: (i32, i32),
        title: &str,
    ) -> Option<Win> {
        let (comp, base) = (self.compositor.as_ref()?, self.wm_base.as_ref()?);
        let surface = comp.create_surface(qh, hwnd);
        let xdg = base.get_xdg_surface(&surface, qh, hwnd);
        let top = xdg.get_toplevel(qh, hwnd);
        top.set_title(title.to_string());
        // `NATIV64_APP_ID` lets a compositor rule tell parallel runs apart (one workspace each)
        top.set_app_id(std::env::var("NATIV64_APP_ID").unwrap_or_else(|_| "nativ64".into()));
        let deco = self.deco_mgr.as_ref().map(|m| {
            let d = m.get_toplevel_decoration(&top, qh, ());
            d.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
            d
        });
        // Initial commit without a buffer: the compositor answers with a configure.
        surface.commit();
        Some(Win {
            surface,
            xdg,
            top,
            deco,
            size,
            pending: None,
            states: States::default(),
            title: title.to_string(),
            configured: false,
            shown: true,
            outputs: Vec::new(),
        })
    }

    fn publish_keys(&self) {
        gameinput::set_keyboard_buttons(keys_mask(&self.pressed));
    }

    /// The window of a surface (0 when none of ours).
    fn hwnd_of(&self, surface: &wl_surface::WlSurface) -> usize {
        self.wins
            .iter()
            .find(|(_, w)| w.surface == *surface)
            .map_or(0, |(&h, _)| h)
    }

    /// The window of `hwnd` loses the keyboard and the pointer; the next `enter` gives them back.
    fn forget_focus(&mut self, hwnd: usize) {
        if self.key_focus == hwnd {
            self.pressed.clear();
            self.publish_keys();
            self.release_keys();
            self.key_focus = 0;
        }
        if self.pointer_focus == hwnd {
            self.pointer_focus = 0;
        }
    }

    /// The keys still down go up for the window that had the keyboard.
    fn release_keys(&mut self) {
        if self.key_focus != 0 {
            self.out.extend(keyboard::release_all(self.key_focus));
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(
        st: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_seat::Event::Capabilities { capabilities } = event else {
            return;
        };
        let has =
            matches!(capabilities, WEnum::Value(c) if c.contains(wl_seat::Capability::Keyboard));
        match (has, st.keyboard.is_some()) {
            (true, false) => st.keyboard = Some(seat.get_keyboard(qh, ())),
            (false, true) => {
                if let Some(k) = st.keyboard.take() {
                    if k.version() >= 3 {
                        k.release();
                    }
                }
                st.pressed.clear();
                st.publish_keys();
                st.release_keys();
            }
            _ => {}
        }
        let has =
            matches!(capabilities, WEnum::Value(c) if c.contains(wl_seat::Capability::Pointer));
        match (has, st.pointer.is_some()) {
            (true, false) => st.pointer = Some(seat.get_pointer(qh, ())),
            (false, true) => {
                if let Some(p) = st.pointer.take() {
                    if p.version() >= 3 {
                        p.release();
                    }
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for State {
    fn event(
        st: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            // The keymap fd is dropped (closed) with the event: raw evdev codes are used.
            wl_keyboard::Event::Keymap { .. } => {}
            wl_keyboard::Event::Enter { keys, surface, .. } => {
                st.key_focus = st.hwnd_of(&surface);
                st.pressed.clear();
                for c in keys.as_chunks::<4>().0 {
                    let code = u32::from_ne_bytes(*c);
                    apply_key(&mut st.pressed, code, true);
                    if st.key_focus != 0 {
                        let m = keyboard::key_event(st.key_focus, code, true);
                        st.out.extend(m);
                    }
                }
                st.publish_keys();
            }
            wl_keyboard::Event::Leave { .. } => {
                st.pressed.clear();
                st.publish_keys();
                st.release_keys();
                st.key_focus = 0;
            }
            wl_keyboard::Event::Key { key, state, .. } => {
                let down = matches!(state, WEnum::Value(wl_keyboard::KeyState::Pressed));
                if apply_key(&mut st.pressed, key, down) {
                    st.publish_keys();
                }
                // Repeats arrive as further presses, as Windows reports them.
                if st.key_focus != 0 {
                    let m = keyboard::key_event(st.key_focus, key, down);
                    st.out.extend(m);
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for State {
    fn event(
        st: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                surface,
                surface_x,
                surface_y,
                ..
            } => {
                st.pointer_focus = st.hwnd_of(&surface);
                if st.pointer_focus != 0 {
                    let m = keyboard::pointer_move(
                        st.pointer_focus,
                        surface_x as i32,
                        surface_y as i32,
                    );
                    st.out.push(m);
                }
            }
            wl_pointer::Event::Leave { .. } => st.pointer_focus = 0,
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } if st.pointer_focus != 0 => {
                let m =
                    keyboard::pointer_move(st.pointer_focus, surface_x as i32, surface_y as i32);
                st.out.push(m);
            }
            wl_pointer::Event::Button { button, state, .. } if st.pointer_focus != 0 => {
                let down = matches!(state, WEnum::Value(wl_pointer::ButtonState::Pressed));
                st.out
                    .extend(keyboard::pointer_button(st.pointer_focus, button, down));
            }
            wl_pointer::Event::Axis { axis, value, .. }
                if st.pointer_focus != 0
                    && matches!(axis, WEnum::Value(wl_pointer::Axis::VerticalScroll)) =>
            {
                // 10 surface units per notch; down is positive on Wayland, negative on Windows.
                let notches = (-value / 10.0).round() as i32;
                if notches != 0 {
                    st.out
                        .push(keyboard::pointer_wheel(st.pointer_focus, notches));
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_surface::WlSurface, usize> for State {
    fn event(
        st: &mut Self,
        surface: &wl_surface::WlSurface,
        event: wl_surface::Event,
        hwnd: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(win) = st.wins.get_mut(hwnd).filter(|w| w.surface == *surface) else {
            return;
        };
        match event {
            wl_surface::Event::Enter { output } => win.outputs.push(output),
            wl_surface::Event::Leave { output } => win.outputs.retain(|o| *o != output),
            _ => {}
        }
    }
}

impl Dispatch<XdgWmBase, ()> for Ping {
    fn event(
        _: &mut Self,
        base: &XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            base.pong(serial);
        }
    }
}

impl Dispatch<XdgSurface, usize> for State {
    fn event(
        st: &mut Self,
        xdg: &XdgSurface,
        event: xdg_surface::Event,
        &hwnd: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg.ack_configure(serial);
            let Some(win) = st.wins.get_mut(&hwnd).filter(|w| w.xdg == *xdg) else {
                return;
            };
            win.configured = win.shown;
            if let Some((hint, states)) = win.pending.take() {
                if let Some((m, new)) = size_msg(hwnd, win.size, hint, states.maximized) {
                    win.size = new;
                    st.out.push(m);
                }
                if let Some(m) = activate_msg(hwnd, win.states.activated, states.activated) {
                    st.out.push(m);
                }
                win.states = states;
            }
        }
    }
}

impl Dispatch<XdgToplevel, usize> for State {
    fn event(
        st: &mut Self,
        top: &XdgToplevel,
        event: xdg_toplevel::Event,
        &hwnd: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure {
                width,
                height,
                states,
            } => {
                if let Some(win) = st.wins.get_mut(&hwnd).filter(|w| w.top == *top) {
                    win.pending = Some(((width, height), decode_states(&states)));
                }
            }
            xdg_toplevel::Event::Close => {
                st.out.push(Msg::new(hwnd, WM_CLOSE, 0, 0));
                arm_close_exit(&CLOSE_ARMED, CLOSE_GRACE);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_event_for_a_destroyed_surface_keeps_the_connection() {
        let mut calls = 0;
        let r = dispatch_all(|| {
            calls += 1;
            match calls {
                1 => Err(DispatchError::BadMessage {
                    sender_id: wayland_client::backend::ObjectId::null(),
                    interface: "wl_keyboard",
                    opcode: 2,
                }),
                _ => Ok(0),
            }
        });
        assert_eq!(
            (r, calls),
            (Ok(()), 2),
            "the events behind it are dispatched"
        );
    }

    #[test]
    fn a_replaced_window_lets_go_of_its_keys() {
        let mut st = State {
            wm_base: None,
            compositor: None,
            deco_mgr: None,
            keyboard: None,
            pointer: None,
            key_focus: 7,
            pointer_focus: 7,
            pressed: vec![28],
            wins: HashMap::new(),
            out: Vec::new(),
        };
        st.forget_focus(8);
        assert_eq!(
            (st.key_focus, st.pointer_focus, st.pressed.len()),
            (7, 7, 1)
        );
        st.forget_focus(7);
        assert_eq!(
            (st.key_focus, st.pointer_focus, st.pressed.len()),
            (0, 0, 0)
        );
    }

    #[test]
    fn close_exit_is_armed_once() {
        let flag = AtomicBool::new(true);
        // Already armed: no second timer (and no exit) is started.
        assert!(!arm_close_exit(&flag, std::time::Duration::from_secs(3600)));
    }

    #[test]
    fn states_decode() {
        let bytes: Vec<u8> = [1u32, 4, 7].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let s = decode_states(&bytes);
        assert!(s.activated && s.maximized && !s.fullscreen && !s.suspended);
        assert_eq!(decode_states(&[]), States::default());
        assert_eq!(decode_states(&3u32.to_ne_bytes()), States::default());
        assert!(decode_states(&2u32.to_ne_bytes()).fullscreen);
        // on an output or focused is visible, unless the compositor suspended the window
        assert!(on_screen(1, States::default()) && on_screen(0, s));
        assert!(!on_screen(0, States::default()));
        assert!(!on_screen(1, decode_states(&9u32.to_ne_bytes())));
    }

    #[test]
    fn size_hint_to_wm_size() {
        // A zero hint keeps the size: no message.
        assert!(size_msg(7, (640, 480), (0, 0), false).is_none());
        assert!(size_msg(7, (640, 480), (640, 480), false).is_none());
        let (m, new) = size_msg(7, (640, 480), (800, 0), false).unwrap();
        assert_eq!(new, (800, 480));
        assert_eq!((m.hwnd, m.message, m.wparam), (7, WM_SIZE, SIZE_RESTORED));
        assert_eq!(m.lparam, 800 | (480 << 16));
        let (m, _) = size_msg(7, (640, 480), (1920, 1080), true).unwrap();
        assert_eq!(m.wparam, SIZE_MAXIMIZED);
    }

    #[test]
    fn focus_changes_only() {
        assert!(activate_msg(1, false, false).is_none());
        assert_eq!(activate_msg(1, false, true).unwrap().wparam, WA_ACTIVE);
        let m = activate_msg(1, true, false).unwrap();
        assert_eq!((m.message, m.wparam), (WM_ACTIVATE, 0));
    }

    #[test]
    fn evdev_codes_map_to_buttons() {
        use gameinput::*;
        let cases = [
            (28, A),
            (57, A),
            (1, B),
            (14, B),
            (45, X),
            (21, Y),
            (103, UP),
            (108, DOWN),
            (105, LEFT),
            (106, RIGHT),
            (15, VIEW),
            (50, MENU),
            (16, LEFT_SHOULDER),
            (18, RIGHT_SHOULDER),
            (30, 0),
            (0, 0),
            (999, 0),
        ];
        for (code, bit) in cases {
            assert_eq!(key_button(code), bit, "code {code}");
        }
    }

    #[test]
    fn pressed_set_folds_to_a_mask() {
        use gameinput::*;
        assert_eq!(keys_mask(&[]), 0);
        // Enter and Space both mean A: one bit; an unmapped key adds nothing.
        assert_eq!(keys_mask(&[28, 57, 30]), A);
        assert_eq!(keys_mask(&[103, 106, 28]), UP | RIGHT | A);
        let mut set = Vec::new();
        assert!(apply_key(&mut set, 28, true));
        assert!(!apply_key(&mut set, 28, true), "repeat changes nothing");
        assert!(apply_key(&mut set, 57, true));
        assert!(apply_key(&mut set, 28, false));
        assert_eq!(keys_mask(&set), A, "Space still holds A");
        assert!(!apply_key(&mut set, 28, false), "release of a key not held");
        assert!(apply_key(&mut set, 57, false));
        assert_eq!(keys_mask(&set), 0);
    }

    #[test]
    fn wait_readable_reports_data_and_times_out() {
        let mut fds = [0i32; 2];
        // SAFETY: a valid two-int array for pipe(2).
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        assert!(!wait_readable(fds[0], 0));
        // SAFETY: writing one byte from a valid buffer to the pipe's write end.
        assert_eq!(unsafe { libc::write(fds[1], b"x".as_ptr().cast(), 1) }, 1);
        assert!(wait_readable(fds[0], 0));
        // SAFETY: closing the two fds this test opened.
        unsafe {
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
    }

    #[test]
    fn ping_thread_stops_on_drop() {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        });
        // Dropping sets the flag and joins: it returns only once the thread has exited.
        drop(PingThread {
            stop: stop.clone(),
            handle: Some(handle),
        });
        assert!(stop.load(Ordering::Relaxed));
    }

    #[test]
    fn backend_is_send() {
        fn is_send<T: Send>() {}
        is_send::<WaylandBackend>();
    }

    #[test]
    fn no_compositor_is_an_error() {
        // Only meaningful when this process has no compositor of its own to talk to.
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            println!("skipped: a compositor is available (error path not testable here)");
            return;
        }
        assert!(WaylandBackend::new().is_err());
    }

    #[test]
    fn window_roundtrip_with_a_compositor() {
        let Ok(mut b) = WaylandBackend::new() else {
            println!("skipped: no Wayland compositor");
            return;
        };
        b.on_create(0x10000, 320, 200, "test");
        if b.live.is_none() {
            println!("skipped: compositor lacks xdg-shell");
            return;
        }
        assert!(matches!(
            b.surface(0x10000),
            Some(RawSurface::Wayland { .. })
        ));
        assert_eq!(b.client_size(0x10000), Some((320, 200)));
        let _ = b.poll_events();
        b.on_show(0x10000, false);
        b.on_destroy(0x10000);
        assert!(b.surface(0x10000).is_none());
    }
}
