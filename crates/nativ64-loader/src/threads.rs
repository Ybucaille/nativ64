//! Threads created by nativ64 (`CreateThread`, `_beginthreadex`): the hooks that give them a
//! TEB, static TLS and the `DLL_THREAD_ATTACH/DETACH` notifications of the loaded images.
//!
//! `Image::run_main` calls [`install`] with the images it ran; nativ64 then calls [`attach`] on
//! each new thread before its start routine and [`detach`] after it (also after
//! `_endthreadex`).

use crate::teb::{self, Teb};
use crate::tls::{self, ThreadTls, TlsInfo};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;

/// A loaded image that gets thread notifications: a package DLL, or the main image last.
#[derive(Clone)]
pub(crate) struct Module {
    pub base: u64,
    /// `DllMain` of a DLL; `None` for the exe and for a DLL without entry point.
    pub dll_main: Option<u64>,
    pub tls: Option<TlsInfo>,
}

/// Every image's static TLS (index, directory) and the modules in load order.
pub(crate) struct ThreadImages {
    /// The static TLS images, `(index, directory)`.
    pub tls_images: Vec<(usize, TlsInfo)>,
    /// Which image (base) owns each TLS index, so a rolled-back run-time load can remove its
    /// entry again.
    pub tls_bases: Vec<(u64, usize)>,
    pub modules: Vec<Module>,
}

static IMAGES: Mutex<Option<Arc<ThreadImages>>> = Mutex::new(None);

/// Makes `images` the set new threads attach to, and registers the hooks with nativ64.
pub(crate) fn install(images: ThreadImages) {
    *IMAGES.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(images));
    nativ64::process::set_thread_hooks(attach, detach);
}

/// Registers a package DLL mapped at run time with what new threads attach to (its `DllMain` and
/// TLS) before its `DllMain` runs: a thread created inside that `DllMain` then gets the image's
/// TLS slot and its `DLL_THREAD_ATTACH` notification (the thread blocks on the loader lock until
/// the load completes, as on Windows).
pub(crate) fn register_runtime_dll(module: Module, tls: Option<(usize, TlsInfo)>) {
    update_images(|images| {
        if let Some((index, info)) = tls {
            images.tls_images.push((index, info));
            images.tls_bases.push((module.base, index));
        }
        images.modules.push(module);
    });
}

/// Removes a run-time DLL whose load was rolled back: new threads no longer attach to it and its
/// TLS index is no longer part of their arrays (existing threads keep the slot value they got).
pub(crate) fn unregister_runtime_dll(base: u64) {
    update_images(|images| {
        images.modules.retain(|m| m.base != base);
        let index = images
            .tls_bases
            .iter()
            .position(|&(b, _)| b == base)
            .map(|p| images.tls_bases.remove(p).1);
        if let Some(index) = index {
            images.tls_images.retain(|&(i, _)| i != index);
        }
    });
}

fn update_images(f: impl FnOnce(&mut ThreadImages)) {
    let mut g = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(images) = g.as_mut() else { return };
    let mut new = ThreadImages {
        tls_images: images.tls_images.clone(),
        tls_bases: images.tls_bases.clone(),
        modules: images.modules.clone(),
    };
    f(&mut new);
    *images = Arc::new(new);
}

struct Guard {
    images: Arc<ThreadImages>,
    // Dropped in this order: the TLS blocks, then the TEB.
    _tls: Option<ThreadTls>,
    _teb: Teb,
}

fn notify(m: &Module, reason: u32) {
    if let Some(i) = &m.tls {
        // SAFETY: the TEB and TLS of this thread are installed; the callbacks are guest code.
        unsafe { tls::run_callbacks_reason(i, m.base, reason) };
    }
    if let Some(main) = m.dll_main {
        if !nativ64::process::thread_calls_disabled(m.base as usize) {
            // SAFETY: the entry point of a mapped DLL is a DllMain.
            let f: extern "win64" fn(u64, u32, usize) -> i32 =
                unsafe { std::mem::transmute(main as usize) };
            f(m.base, reason, 0);
        }
    }
}

/// Runs on a new thread: TEB, TLS, then each image's thread-attach notification in load order.
/// Returns an opaque guard for [`detach`], or null when nothing could be set up.
pub(crate) fn attach() -> *mut c_void {
    crate::fault::setup_thread();
    let Ok((lo, hi)) = crate::image::current_stack() else {
        return std::ptr::null_mut();
    };
    let Ok(teb) = teb::install_for_current_thread(hi, lo) else {
        return std::ptr::null_mut();
    };
    // A run-time load in progress (on another thread) must finish first: the new thread then
    // attaches to the image it added, and its `DLL_THREAD_ATTACH` runs after that image's
    // `DllMain`, like the loader lock on Windows.
    let _loader = crate::runtime::lock_loader();
    let Some(images) = IMAGES.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
        return std::ptr::null_mut();
    };
    // Every thread owns a slot array, even when no image has static TLS yet: a DLL loaded at run
    // time fills its slot here.
    let mut block = Some(unsafe { ThreadTls::new(&images.tls_images) });
    if let Some(b) = block.as_mut() {
        teb.set_tls_pointer(b.array());
    }
    let mut guard = Box::new(Guard {
        images,
        _tls: block,
        _teb: teb,
    });
    // Register the address of the ThreadTls at its final location (the boxed guard), not of a
    // stack value that is about to be moved into the box.
    if let Some(b) = guard._tls.as_mut() {
        unsafe { tls::register_thread(b as *mut ThreadTls) };
    }
    for m in &guard.images.modules {
        notify(m, DLL_THREAD_ATTACH);
    }
    Box::into_raw(guard).cast()
}

/// Runs on the thread after its start routine: thread-detach notifications in reverse order,
/// then the TLS blocks and the TEB are freed. A null guard does nothing.
pub(crate) fn detach(guard: *mut c_void) {
    if guard.is_null() {
        return;
    }
    // SAFETY: `guard` comes from `attach` on this thread and is released once.
    let mut g = unsafe { Box::from_raw(guard.cast::<Guard>()) };
    if let Some(b) = g._tls.as_mut() {
        // SAFETY: same address registered in `attach`; the ThreadTls is dropped just below.
        unsafe { tls::unregister_thread(b as *mut ThreadTls) };
    }
    for m in g.images.modules.iter().rev() {
        notify(m, DLL_THREAD_DETACH);
    }
    drop(g);
}
