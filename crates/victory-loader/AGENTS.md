# VICTORY-LOADER AGENTS.md

**Generated:** 2026-12-16
**Crate:** `victory-loader` — Runs title x86-64 code natively

## OVERVIEW
Loads Xbox Series x86-64 PE images (Zen 2) natively on Windows. Steps: 1) `prepare()` — patch PE (mark DLL, remove entry/imports, detach TLS), 2) load as real module (debuggers see it), 3) load title DLLs same way, 4) bind imports via `ImportResolver` (HLE, host, title DLLs, stub), 5) init DLLs, run TLS + entry point on title's stack size.

## STRUCTURE
```
victory-loader/src/
├── lib.rs                  # Re-exports, constants, public API
├── prepare.rs              # PE patching: PreparedImage, PrepareError
├── resolve.rs              # ImportResolver, Provenance, Resolution
├── windows.rs              # Windows loader: load(), load_title_dlls(), LoadedImage
├── publish.rs              # Export publishing for title DLLs
├── callhook.rs             # Call hooking / trampolines (Windows)
├── recomp/                 # Surgical recompilation (hot paths)
│   ├── mod.rs
│   ├── alloc.rs            # Heap allocation tracking
│   ├── lookup.rs           # Function lookup tables
│   ├── lod.rs              # Level of detail
│   ├── mem.rs              # Memory operations
│   ├── render.rs           # Render command recompilation
│   ├── ring.rs             # Ring buffer
│   ├── sync.rs             # Synchronization
│   └── tables.rs           # Recomp tables
├── thunks.rs               # Unimplemented import stubs (trap/zero)
├── threads.rs              # Thread start/end callbacks
├── tls.rs                  # TLS callback handling
├── descriptor_sites.rs     # Descriptor binding sites
├── write_sites.rs          # Memory write tracking
├── resolution.rs           # Resolution scaling (viewbox, UI plane)
├── frame_rate.rs           # Frame rate control
├── profile.rs              # Profiling (diagnostics)
├── stacks.rs               # Stack dumps (diagnostics)
├── crash.rs                # Crash location, logging, reporting
├── console_insn.rs         # Console instruction decoding
├── console_insn_decode.rs  # Instruction decoder
└── crash.rs                # Crash handling
```

## WHERE TO LOOK
| Task | Location |
|------|----------|
| PE preparation | `prepare.rs` → `prepare()` |
| Import resolution | `resolve.rs` → `ImportResolver` trait |
| Windows module load | `windows.rs` → `load()`, `load_title_dlls()` |
| Recompilation | `recomp/` (alloc, lookup, render, sync) |
| Unimplemented imports | `thunks.rs` → `UnimplementedPolicy` |
| Thread/TLS lifecycle | `threads.rs`, `tls.rs` |
| Crash reporting | `crash.rs` → `locate()`, `log_crash()`, `report_crashes()` |
| Frame rate control | `frame_rate.rs` |
| Resolution scaling | `resolution.rs` (viewbox, UI plane) |

## CONVENTIONS
- **`prepare()` is pure** — no I/O, portable, returns `PreparedImage`
- **Windows loading in `windows.rs`** — `#[cfg(windows)]`, uses `windows` crate
- **`ImportResolver` implemented by `victory-hle::HleResolver`** — HLE + host + title DLLs
- **Unimplemented policy**: `Trap` (int3) or `Zero` (return 0) — CLI arg
- **Diagnostics feature** gates: `profile`, `stacks`, `crash` save-on-crash
- **Call hooks** (`callhook.rs`) for intercepting title calls

## ANTI-PATTERNS
- **Never modify the original game files** — `prepare()` works on a copy
- **No blocking in import resolution** — must be fast (runs per-import)
- **Don't assume title's entry point runs** — we run it on our thread with title's stack size
- **Title DLLs loaded same as EXE** — patched, mapped, imports bound by us

## KEY TYPES
| Type | Purpose |
|------|---------|
| `PreparedImage` | Patched PE ready for Windows loader |
| `ImportResolver` | Trait: `resolve(dll, symbol) → Resolution` |
| `Resolution` | `Found { address, provenance }` / `Missing` |
| `Provenance` | `Hle` / `Host` / `TitleDll` / `Stub` |
| `LoadedImage` | Mapped module + bound imports |
| `UnimplementedPolicy` | `Trap` / `Zero` for missing imports |

## COMMANDS
```bash
# Build
cargo build -p victory-loader

# Build with diagnostics (profiling, stack dumps)
cargo build -p victory-loader --features diagnostics

# Test resolution logic
cargo test -p victory-loader --lib resolution

# Run a title (via CLI)
cargo run -p victory -- run D:\path\to\game_scarlett_master.exe --execute
```