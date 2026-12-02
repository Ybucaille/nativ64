# nativ64-loader: the native PE loader

`crates/nativ64-loader` is the first chunk of nativ64's own base: it loads a PE32+ (x86-64)
executable without any compatibility layer, and runs its entry point.

## What it does

1. Parses the DOS/NT headers, sections and data directories, with bounds checks. Errors are
   `LoadError` values: bad magic, PE32 instead of PE32+, truncated file, section out of bounds.
2. Maps the image with `mmap`: the preferred ImageBase with `MAP_FIXED_NOREPLACE`, else any
   address. Copies headers and sections (the tail up to VirtualSize is zero), applies base
   relocations (`DIR64` and `ABSOLUTE`; anything else is an error) when it moved, then sets
   each section's protection (R/W/X) with `mprotect`.
3. Resolves the import table (names and ordinals) through `nativ64::lookup`, then `nativ64_gpu::lookup` and writes the
   address into the IAT. An unknown import gets the address of a per-import trap stub that
   prints `nativ64: unimplemented import MODULE!NAME` and aborts. The list of unresolved
   imports is kept in `Image::imports`.

4. Static TLS (`tls.rs`): the TLS directory is validated at load (every range must be inside the
   image, else `LoadError::BadTls`) and index 0 is written to `AddressOfIndex` before the final
   `mprotect`. Per thread, `ThreadTls` copies the raw data, zero-fills `SizeOfZeroFill` and builds
   the `ThreadLocalStoragePointer` array (slot 0 = block).
5. Fake TEB/PEB (`teb.rs`): one zeroed PEB per process (ImageBaseAddress 0x10, ProcessHeap 0x30:
   filled from nativ64's `GetProcessHeap` export when it exists, else 0) and a 0x2000-byte TEB per
   thread (ExceptionList 0x00 = -1, StackBase 0x08, StackLimit 0x10, Self 0x30, ClientId 0x40/0x48,
   TLS pointer 0x58, PEB 0x60, LastError 0x68), installed with `arch_prctl(ARCH_SET_GS)`. Rust and
   glibc use `fs` on x86-64 Linux, so `gs` is free. `teb::install_for_current_thread(stack_base,
   stack_limit)` is the entry point for any thread that runs guest code.
6. `Image::run_main()` starts a thread with a 64 MiB stack, installs the TEB and TLS with that
   thread's real stack bounds, calls each TLS callback `(base, DLL_PROCESS_ATTACH, 0)`, then calls
   the entry point as `extern "win64" fn() -> u32`; the return value is the result. An image
   with no entry point gives `LoadError::NoEntryPoint`.

7. Package DLLs (`image.rs`, `exports.rs`): `LoadOptions::search_dirs` is the list of directories
   searched for the DLLs the image imports (`nativ64-run` passes the exe's directory, then
   `--data DIR` (repeatable) and `NATIV64_PACKAGE_DIRS`). An import module that exists there as a
   file (name compared ignoring case) is mapped with the same loader, recursively, each DLL once
   (cycle-safe: a module still loading binds to nativ64), dependencies first. Its export
   directory is parsed (names, ordinals, forwarders `mod.func` / `mod.#n` resolved to another
   package DLL, else to nativ64; an unresolvable one is left out, so importers get a trap stub)
   with every array bounds-checked (`LoadError::BadExports`; a failing DLL is `LoadError::Dll`).
   An import binds to the shipped DLL's export first, then `nativ64::lookup` /
   `nativ64_gpu::lookup`, then a trap stub. `LoadOptions::native_modules` (env
   `NATIV64_NATIVE_MODULES`, comma-separated names) forces nativ64 for those modules. A
   package DLL also brings in every package DLL whose file name it contains (ASCII or UTF-16),
   since it may `LoadLibrary` it (a middleware loader picking its provider); one that fails to
   map is reported and left out. A name nothing maps at start is mapped on demand when the guest
   asks for it (`LoadLibrary*`, see `runtime.rs`). Each
   image with static TLS gets its own index (main image 0, DLLs 1, 2...; at most 64 images).
   `run_main` registers the DLLs with `nativ64::process::register_module` (so `GetModuleHandle*`
   returns the real base and `GetProcAddress` resolves their exports, by name or ordinal), then,
   on the guest thread with the TEB installed and before the exe's own TLS callbacks, runs for
   each DLL in dependency order its TLS callbacks and `DllMain(base, DLL_PROCESS_ATTACH, 0)`; a
   FALSE return is `LoadError::DllInitFailed`. `--trace-imports` also covers the DLLs' imports.

8. Guest threads (`threads.rs`): `run_main` registers thread hooks with nativ64
   (`nativ64::process::set_thread_hooks`) and the exe's `SizeOfStackReserve`. A thread made by
   `CreateThread` / `_beginthreadex` runs `attach` before its start routine: signal stack, TEB
   (`install_for_current_thread` with the real stack bounds), a `ThreadTls` for every image, then
   for each image in load order (DLLs, then the exe) its TLS callbacks and, for a DLL,
   `DllMain(base, DLL_THREAD_ATTACH, 0)` (skipped when the DLL called `DisableThreadLibraryCalls`,
   recorded in `nativ64::process`; TLS callbacks still run). After the routine returns, or the
   thread ended with `_endthreadex` (it jumps back to the same spot), `detach` runs
   `DLL_THREAD_DETACH` in reverse order, then frees the TLS blocks and the TEB. Without hooks
   (nativ64 alone) threads run as before. Stack size (`process::thread_stack_size`): the
   `stack` argument when `STACK_SIZE_PARAM_IS_A_RESERVATION` is set, otherwise the larger of it
   and the exe's `SizeOfStackReserve` (so 0 gives the default); at least 1 MiB, at most 1 GiB.

`nativ64-run <exe>` maps, binds and runs the image; the entry's return value is the exit code.
`--timeout SECONDS` (default 20, 0 = none) prints `nativ64: timeout` and exits 124. A
SIGSEGV/SIGILL/SIGBUS/SIGFPE/SIGTRAP (an `int3`) in guest code (handled on a sigaltstack, see `fault.rs`) prints the
signal, fault address, RIP and `image+0xOFFSET` when RIP is inside the image, then exits 139. In guest code (and `NATIV64_NO_SEH` unset) the fault first becomes a Windows exception
(docs/seh.md); only an unhandled one prints that report. An unhandled exception prints
`nativ64: backtrace ...` and `nativ64: fatal exception ...` and also exits 139 (a log filter must keep
`fatal`). `NATIV64_FATAL_CORE=1` ends either report with `abort` instead, so that the host keeps a
core dump of the faulting state. A
trap stub aborts (SIGABRT). Each guest thread, including its main thread, owns a 64 KiB
alternate signal stack through a TLS guard. At thread exit the guard disables the stack
before unmapping it; repeated setup calls reuse the same stack.
`nativ64-run --check <exe>` only maps and binds, printing the base,
entry point, section count and import statistics, the first 20 unresolved imports, the loaded
package DLLs (base, path, import and unresolved counts) and the unresolved imports per module
for the exe and each DLL.
`NATIV64_SAMPLE_THREADS=<secs>` (`fault.rs`): a host thread sends `SIGUSR2` to every guest thread
each `secs` seconds; each prints `nativ64: sample tid T rip R` (`image+0xOFF` or `dll+0xOFF` in guest
code, `(host)` in our code) followed by up to 8 guest return addresses found in the first 4 pages of its
stack. With it set, each `CreateThread` also prints `nativ64: thread TID start S param P [w0, w1]` (the
first two words of the parameter, which carry the real entry when the title uses a generic start
wrapper). Finds where a stuck thread sits; nothing runs when unset.
`NATIV64_SAMPLE_THREADS_AT=<secs>[,<secs>...]` samples once at each of these times after start instead
(the periodic signals perturb the run: the loading quit at ~570 s never happens with them).
`NATIV64_PEEK=addr[,addr>off,...]` (`fault.rs`, hex guest addresses): a host thread reads the qword at
each address every 100 ms and prints `nativ64: peek ADDR = VALUE at T s` on every change (`addr>off`
reads the qword at `addr`, adds `off`, and reads there; `None` = unmapped). Finds when a flag flips.
`NATIV64_TRACE_FAULTS=1` (`seh.rs`): one line per hardware fault dispatched to the title's handlers
(faults our runtime handles itself, such as emulated instructions, never reach them):
`nativ64: fault [TID] Ts code C rip image+0xOFF addr A -> OUTCOME`, where OUTCOME is `continue (vectored
H)`, `continue (handler H frame F)`, `caught: unwind to T (handler H frame F)` (an `__except` or `/EHa`
catch) or `unhandled`. Identical lines print the first 3 times, then at each power of two with `(xN)`.
Finds faults a title handler swallows silently.
`--trace-imports` lines carry the calling thread: `nativ64: [TID] SECONDSs call NAME(...)`.
`NATIV64_TRACE_TRIGGER=addr` (with `--trace-imports`, hex guest address): trace lines go to a ring of
the last 6000 until the byte at `addr` goes from non-zero to zero (polled every 2 ms); the ring is then
printed and tracing continues live. Shows what led up to a flag flip without logging hours of calls.
`--trace-imports` (`LoadOptions::trace_imports`) routes every resolved import through a
trampoline that logs `nativ64: call module!name(rcx, rdx, r8, r9)` on entry, followed by the
string at rcx when it reads as ASCII or UTF-16 (argument registers, xmm0-3 and stack arguments are
preserved; the return value is not logged). `NATIV64_TRACE_FILTER=sub1,sub2` keeps only the imports
whose `module!name` contains one of the substrings. Off by default. Imports by ordinal
resolve through `nativ64::lookup_ordinal` (only `ws2_32` has a table).

## CPU instructions the host may lack

The console CPU is an AMD Zen 2; the host may not be. `clzero` (zero the 64-byte line at `rax`) traps
as SIGILL on other CPUs, so the fault handler in `fault.rs` emulates it and resumes. The two loops
compilers build around it (`clzero; add rax,0x40; cmp rax,b; jb`, and `mov rax,a; add a,0x40; clzero;
cmp a,b; jb`) are done whole in one trap, leaving registers and flags as their last pass would.
The same handler emulates SSE4a `extrq` / `insertq` (register forms, immediate or fields in a register) on the
saved XMM registers; the title uses them unconditionally. `monitorx` / `mwaitx` are accepted as no-ops.
Other Zen-only instructions are reported as faults, not emulated, until a title needs them.

## Not done yet

- Structured exception handling is done (docs/seh.md); guard-page faults and stack overflow
  (`0xC00000FD`) are not raised, and the shipped vcruntime C++ exceptions were not run on the
  real title yet.
- Delay-load imports (data directory 13) are not bound: a call through a delay-load thunk
  reaches the loader's helper without a resolved pointer. Still to do: the descriptor loop
  (`grAttrs & dlattrRva` VA form included), the failure hook and ordinal imports (which resolve
  only against a package DLL; nativ64 has an ordinal table for `ws2_32` only).
- Run-time loading: `LoadLibrary*` of a package DLL the search directories hold, and that nothing
  mapped at start, maps, relocates, binds (to the modules already live), registers and
  initialises it on the spot (`runtime.rs`): its `DllMain(DLL_PROCESS_ATTACH)` runs in dependency
  order on the loading thread, a `DllMain` that returns FALSE rolls the whole load back, and a
  name that is not there answers NULL with the error (a plug-in loader that tolerates a missing
  backend keeps working). Static TLS data is added to every live thread; an image with TLS
  **callbacks** is refused at run time (running them inside the other threads would mean
  suspending them), and the thread-attach notifications for the threads that already run are not
  issued. Still open, as separate items: delay-load import directories, the
  `LOAD_LIBRARY_AS_DATAFILE` forms, and `FreeLibrary` reference counts (a mapped module stays for
  the process lifetime).
- Package DLLs: `DLL_PROCESS_DETACH`, `FreeLibrary` reference
  counts, forwarder cycles between DLLs (the module still loading binds to nativ64), the
  `image+0xOFF` fault report for DLL addresses.
- `ExitThread` is not implemented (only `_endthreadex`).
