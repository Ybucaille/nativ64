//! Package DLLs mapped at run time: the guest's `LoadLibrary` of a name nothing mapped at start.
//!
//! The base hands [`nativ64::process::load_module`] a request for a module that is not registered;
//! this module maps a DLL of the search directories, binds it to the modules already live,
//! registers it, and initialises it on the loading thread. Windows semantics are followed where
//! they matter:
//! - imports bind to the live modules (a second copy of an already mapped image is not made);
//!   the delay-load import directory is not bound yet (a separate item);
//! - the image's TLS callbacks run with `DLL_PROCESS_ATTACH` before its `DllMain`;
//! - `DllMain` answering FALSE fails the load: TLS callbacks get `DLL_PROCESS_DETACH`, the
//!   `DllMain`s that attached get their detach, the registrations are forgotten and the mapping
//!   is freed;
//! - a failed load answers NULL with the error, never an unwind into the guest, and leaves no
//!   state behind (a later request starts from scratch);
//! - the loader lock is re-entrant for its owner: a `LoadLibrary` from a `DllMain` runs (as on
//!   Windows); another thread waits for the loader to finish.
//!
//! Static TLS data gets a new slot in every live thread. An image with static TLS *callbacks* is
//! refused at run time: the threads that already run would have to execute guest code inside
//! themselves. The thread-attach notifications for the threads that already existed are not
//! issued (new threads attach to the image: it is registered before its `DllMain` runs).
//!
//! Not handled here (separate issues): `LOAD_LIBRARY_AS_DATAFILE`, `FreeLibrary` reference
//! counts (a mapped module stays for the process lifetime), and the delay-load failure hook.

use crate::image::{self, Ctx, Image, LoadOptions};
use crate::threads::{self, Module};
use crate::tls;
use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

/// The loader lock: one run-time load at a time, except that the owner may re-enter (a `DllMain`
/// calling `LoadLibrary`). A thread that is not the owner waits, as its thread-attach
/// notifications must follow the in-progress image's `DllMain`.
static LOADER_LOCK: Mutex<()> = Mutex::new(());

// The owner may re-enter while this thread is inside a load.
thread_local! {
    static IN_LOAD: Cell<bool> = const { Cell::new(false) };
}

/// The loader lock held (or re-entered) for the duration of a load.
pub(crate) struct LoaderLock {
    guard: Option<MutexGuard<'static, ()>>,
}

impl Drop for LoaderLock {
    fn drop(&mut self) {
        if self.guard.is_some() {
            IN_LOAD.with(|i| i.set(false));
        }
    }
}

/// Takes the loader lock, or re-enters it when this thread already holds it.
pub(crate) fn lock_loader() -> LoaderLock {
    if IN_LOAD.with(|i| i.get()) {
        return LoaderLock { guard: None };
    }
    let guard = LOADER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    IN_LOAD.with(|i| i.set(true));
    LoaderLock { guard: Some(guard) }
}

/// A registration made by a load in progress, for a rollback if the load fails or panics.
struct Pending {
    name: String,
    base: u64,
}

/// What a runtime load needs to remember between calls: the search directories, the modules
/// already handled, and the next free static TLS index.
struct Runtime {
    opts: LoadOptions,
    files: HashMap<String, PathBuf>,
    /// Lowercase module name to base (0 while it is being loaded).
    state: HashMap<String, usize>,
    next_tls: usize,
    /// The modules live in the process (lowercase file name to base): startup package DLLs and
    /// those this loader maps, so an import of one binds to it rather than mapping a second copy.
    mapped: HashMap<String, u64>,
    /// The mappings of successful loads: they stay for the process lifetime (`FreeLibrary`
    /// does not unmap), so the images are kept alive here.
    images: Vec<Image>,
    /// The mappings of loads in progress (nested loads too). They stay alive while their DllMains
    /// run and move to `images` when the outermost load succeeds; a failed outermost load drops
    /// them (and unmaps them).
    staged: Vec<Image>,
    /// Registrations made by the loads in progress (nested loads included), oldest first.
    pending: Vec<Pending>,
}

static RUNTIME: Mutex<Option<Runtime>> = Mutex::new(None);

// SAFETY: the images are only used behind `RUNTIME`/the loader lock; guest code runs on the
// thread that loads the image, and every access goes through the lock.
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

// The runtime of the load in progress on this thread; a re-entrant request uses it directly
// (the loader lock is not taken again).
thread_local! {
    static CURRENT: Cell<*mut Runtime> = const { Cell::new(std::ptr::null_mut()) };
}

/// Installs the runtime loader (called by [`crate::Image::run_main`] before the entry point) and
/// hands it to nativ64's `LoadLibrary`.
pub(crate) fn install(opts: &LoadOptions, next_tls: usize, mapped: &HashMap<String, u64>) {
    let rt = Runtime {
        opts: opts.clone(),
        files: image::scan_dll_files(opts),
        state: HashMap::new(),
        next_tls,
        mapped: mapped.clone(),
        images: Vec::new(),
        staged: Vec::new(),
        pending: Vec::new(),
    };
    *RUNTIME.lock().unwrap_or_else(|e| e.into_inner()) = Some(rt);
    nativ64::process::set_module_loader(request);
}

/// nativ64's loader hook: map, register and initialise `name` now. Called from a guest thread
/// inside `LoadLibrary`; `None` makes the caller answer a load failure (it never unwinds).
fn request(name: &str) -> Option<usize> {
    let _loader = lock_loader();
    let nested = CURRENT.with(|c| c.get());
    if !nested.is_null() {
        // SAFETY: this is the owner thread re-entering its own load (a DllMain calling
        // LoadLibrary). The outer frame is suspended inside `Runtime::map` and does not use its
        // reference while the nested call runs; the loader lock is held throughout.
        return unsafe { (*nested).load(name) };
    }
    let mut runtime = RUNTIME.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let ptr: *mut Runtime = &mut runtime;
    CURRENT.with(|c| c.set(ptr));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runtime.load(name)));
    CURRENT.with(|c| c.set(std::ptr::null_mut()));
    let out = match result {
        Ok(v) => {
            runtime.commit();
            v
        }
        Err(_) => {
            // The loader's own bug must not leave registrations or a half-mapped image behind.
            runtime.recover();
            None
        }
    };
    *RUNTIME.lock().unwrap_or_else(|e| e.into_inner()) = Some(runtime);
    out
}

impl Runtime {
    fn load(&mut self, name: &str) -> Option<usize> {
        let key = image::module_key(name);
        if let Some(&base) = self.state.get(&key) {
            // A module the base mapped earlier: its handle is its base (no reference counting
            // yet, see the module docs).
            return (base != 0).then_some(base);
        }
        if self
            .opts
            .native_modules
            .iter()
            .any(|n| image::module_key(n) == key)
        {
            // nativ64 provides this module itself; the caller's module lookup handles it.
            return None;
        }
        let Some(path) = self.files.get(&key).cloned() else {
            eprintln!("nativ64-loader: LoadLibrary of {name}: not a package DLL of the search directories");
            return None;
        };
        self.state.insert(key.clone(), 0);
        let r = self.map(&key, path);
        if r.is_none() {
            // a failed load is not remembered as loaded: a later call tries again
            self.state.remove(&key);
        }
        r
    }

    fn map(&mut self, key: &str, path: PathBuf) -> Option<usize> {
        let mark = self.pending.len();
        let data = match std::fs::read(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!(
                    "nativ64-loader: LoadLibrary of {key}: cannot read {}: {e}",
                    path.display()
                );
                return None;
            }
        };
        let mut ctx = Ctx::for_runtime(
            &self.opts,
            self.files.clone(),
            self.next_tls,
            self.mapped.clone(),
        );
        let requested = match Image::load_one(&data, &mut ctx, None, Some((key.to_string(), path)))
        {
            Ok(i) => i,
            Err(e) => {
                eprintln!("nativ64-loader: LoadLibrary of {key}: {e}");
                return None;
            }
        };
        // Dependencies first, the requested DLL last.
        let mut new: Vec<Image> = std::mem::take(&mut ctx.dlls);
        new.push(requested);
        for d in &new {
            if let Some((_, info)) = d.tls_info() {
                if !info.callbacks.is_empty() {
                    eprintln!(
                        "nativ64-loader: LoadLibrary of {key}: {} has TLS callbacks, which a \
                         DLL loaded at run time cannot have here",
                        d.name()
                    );
                    return None;
                }
            }
        }
        // Static TLS: the image gets a slot in every live thread (data only, see above).
        for d in &new {
            if let Some((index, info)) = d.tls_info() {
                // SAFETY: `info` comes from the mapped image's validated TLS directory.
                if !unsafe { tls::add_image_to_live_threads(*index, info) } {
                    eprintln!("nativ64-loader: LoadLibrary of {key}: out of static TLS slots");
                    return None;
                }
            }
        }
        // The indices are taken now, before any DllMain runs: a DllMain that loads another DLL
        // starts its own context above this one instead of handing out the same slots again.
        self.next_tls = self.next_tls.max(ctx.next_tls);
        // The new images are live before their DllMains run, so an import a nested load binds
        // finds them (a second copy would otherwise replace the by-name registration).
        for d in &new {
            if !d.name().is_empty() {
                self.mapped.insert(d.name().to_string(), d.base());
            }
        }
        for d in &new {
            d.register_self();
            self.pending.push(Pending {
                name: d.name().to_string(),
                base: d.base(),
            });
            // Register before the image's DllMain runs: a thread created inside it must attach to
            // the image (its TLS slot is part of the new thread's array) and run its thread-attach
            // notification after this load completes (the loader lock the new thread waits on).
            threads::register_runtime_dll(
                Module {
                    base: d.base(),
                    dll_main: (d.entry_rva != 0).then(|| d.entry_point()),
                    tls: d.tls_info().map(|t| t.1.clone()),
                },
                d.tls_info().cloned(),
            );
        }
        // Initialise in dependency order on the loading thread: TLS callbacks, then DllMain.
        let mut tls_ran: Vec<&Image> = Vec::new();
        let mut dlls_ok: Vec<&Image> = Vec::new();
        for d in &new {
            if let Some((_, info)) = d.tls_info() {
                // SAFETY: the loading thread has a TEB; the callbacks are guest code.
                unsafe {
                    tls::run_callbacks_reason(info, d.base(), 1 /* DLL_PROCESS_ATTACH */)
                };
                tls_ran.push(d);
            }
            if d.entry_rva != 0 {
                // SAFETY: the entry point of a mapped DLL is a DllMain.
                let f: extern "win64" fn(u64, u32, usize) -> i32 =
                    unsafe { std::mem::transmute(d.entry_point() as usize) };
                if f(d.base(), 1, 0) == 0 {
                    eprintln!(
                        "nativ64-loader: LoadLibrary of {key}: {} DllMain returned FALSE, \
                         rolling the load back",
                        d.name()
                    );
                    rollback(&tls_ran, &dlls_ok);
                    self.rollback(mark);
                    return None;
                }
                dlls_ok.push(d);
            }
        }
        for d in &new {
            if !d.name().is_empty() {
                self.state.insert(d.name().to_string(), d.base() as usize);
            }
        }
        let base = new.last().expect("the requested DLL").base() as usize;
        eprintln!(
            "nativ64-loader: mapped {key} on demand at {base:#x} ({} DLLs)",
            new.len()
        );
        // The mappings stay alive staged: if an outer DllMain fails, this load is undone with it
        // (a nested LoadLibrary success cannot leave a module importing unmapped images). The
        // outermost success moves them to `images`.
        self.staged.extend(new);
        Some(base)
    }

    /// Forgets every registration made since `mark` (a failed nested load rolls back its own
    /// images, not the caller's), and its module state.
    fn rollback(&mut self, mark: usize) {
        while self.pending.len() > mark {
            let p = self.pending.pop().expect("pending above mark");
            nativ64::process::unregister_module(&p.name);
            nativ64::process::unregister_image_range(p.base as usize);
            threads::unregister_runtime_dll(p.base);
            self.state.remove(&p.name);
            if self.mapped.get(&p.name) == Some(&p.base) {
                self.mapped.remove(&p.name);
            }
            if let Some(pos) = self.staged.iter().position(|d| d.base() == p.base) {
                // Dropping the staged image frees its mapping.
                self.staged.remove(pos);
            }
        }
    }

    /// A failed load that unwound (a bug in the loader): forget everything it did.
    fn recover(&mut self) {
        let mark = 0;
        self.rollback(mark);
        self.state.retain(|_, &mut base| base != 0);
        self.pending.clear();
        // Nothing may outlive a panic without a registration: the staged mappings were recorded
        // in `pending`; a leftover would be a half-mapped image.
        self.staged.clear();
    }

    /// The outermost load succeeded: its staged mappings become process-lifetime modules.
    fn commit(&mut self) {
        self.images.append(&mut self.staged);
        self.pending.clear();
    }
}

/// Runs the rollback of a failed runtime load: every image whose TLS attach callbacks ran gets
/// `DLL_PROCESS_DETACH`, every `DllMain` that answered TRUE gets its detach (the one that
/// answered FALSE is not called again).
fn rollback(tls_ran: &[&Image], dlls_ok: &[&Image]) {
    for d in tls_ran.iter().rev() {
        if let Some((_, info)) = d.tls_info() {
            // SAFETY: the loading thread has a TEB; the callbacks are guest code.
            unsafe {
                tls::run_callbacks_reason(info, d.base(), 0 /* DLL_PROCESS_DETACH */)
            };
        }
    }
    for d in dlls_ok.iter().rev() {
        if d.entry_rva != 0 {
            // SAFETY: the entry point of a mapped DLL is a DllMain.
            let f: extern "win64" fn(u64, u32, usize) -> i32 =
                unsafe { std::mem::transmute(d.entry_point() as usize) };
            f(d.base(), 0, 0);
        }
    }
}
