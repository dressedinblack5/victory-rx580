# VICTORY-HLE AGENTS.md

**Generated:** 2026-12-16
**Crate:** `victory-hle` — Xbox system API implementation (HLE)

## OVERVIEW
Implements the Xbox Series console API surface that titles import. Three DLL categories: Windows API sets (host pass-through), console-only APIs (implemented here in `modules/`), everything else (stub). Resolution order: HLE module → host (if `HostPolicy` allows) → `Missing`.

## STRUCTURE
```
victory-hle/src/
├── lib.rs                  # HleResolver, HostPolicy, registry re-exports
├── host.rs                 # HostPolicy: which Windows DLLs pass through
├── registry.rs             # HleExport, HleModule, global registry
├── runtime.rs              # Title args, TLS, thread lifecycle
├── image_watch.rs          # Module load notifications
├── modules/
│   ├── mod.rs              # all() → Vec<HleModule> (24 modules)
│   ├── kernel.rs           # Kernel32 APIs (heap, thread, sync, time)
│   ├── xgameruntime.rs     # XGameRuntime init, capabilities
│   ├── gameinput.rs        # GameInput (controller, keyboard, mouse)
│   ├── d3d12x.rs           # D3D12.X device, command list, resources
│   ├── audio.rs            # XAudio2, APU, Opus decoding
│   ├── dsp.rs              # DSP (audio effects)
│   ├── xg.rs               # XG (Xbox graphics)
│   ├── xg.rs               # XG continued
│   ├── apu.rs              # Audio processing unit (Windows only)
│   ├── media.rs            # Media Foundation (Windows only)
│   ├── dstorage.rs         # DirectStorage (Windows only)
│   ├── files.rs            # File I/O, package paths (Windows only)
│   ├── lifecycle.rs        # App lifecycle, suspend/resume (Windows only)
│   ├── net.rs              # Networking (Windows only)
│   ├── xmem.rs             # XMem (console memory allocator)
│   ├── xsystem.rs          # XSystem (power, thermal, ID)
│   ├── rpcrt4.rs           # RPC runtime (UUID, string functions)
│   ├── fidelityfx.rs       # FidelityFX Super Resolution (Windows only)
│   ├── bink.rs             # Bink video playback
│   ├── cheat.rs            # Cheat detection stubs
│   ├── display.rs          # Display configuration
│   ├── xasync.rs           # XAsync (async operations)
│   ├── xgame.rs            # XGame (title storage, save)
│   ├── xgamesave.rs        # XGameSave
│   ├── xgameui.rs          # XGameUI
│   ├── xnetworking.rs      # XNetworking
│   ├── xpackage.rs         # XPackage
│   ├── xstore.rs           # XStore
│   ├── xuser.rs            # XUser (sign-in, tokens)
│   ├── speech.rs           # Speech recognition
│   └── storage.rs          # Storage device access
```

## WHERE TO LOOK
| Task | Location |
|------|----------|
| Import resolution entry | `lib.rs` → `HleResolver::resolve()` |
| Host pass-through policy | `host.rs` → `HostPolicy` |
| Module registry | `registry.rs` → `registry()`, `lookup()` |
| All HLE modules | `modules/mod.rs` → `all()` |
| D3D12.X implementation | `modules/d3d12x.rs` (delegates to victory-gpu) |
| XMem (console allocator) | `modules/xmem.rs` |
| XGameRuntime | `modules/xgameruntime.rs` |
| Audio/APU | `modules/audio.rs`, `modules/apu.rs` |
| File/package paths | `modules/files.rs` |
| RPC UUID functions | `modules/rpcrt4.rs` |

## CONVENTIONS
- **Add an API**: write `extern "system"` fn with exact import name, list in `hle_export!` in module's `module()`
- **Run `victory census`** to find missing imports in a title
- **`#[cfg(windows)]`** on modules needing host interop (D3D12, DirectStorage, Media Foundation)
- **Pure modules** (kernel, xgameruntime, rpcrt4, etc.) compile on all targets
- **Registry is code-only** — `Missing` outcome testable on any host
- **`HleResolver` implements `ImportResolver`** from `victory-loader`

## ANTI-PATTERNS
- **Never pass console-only DLLs to host** — `xmem.dll`, `xgameruntime.dll`, `d3d12_xs.dll` must be HLE
- **Never implement Windows API sets here** — use `HostPolicy` pass-through (e.g., `api-ms-win-core-synch-*`)
- **No `unsafe` without SAFETY comment** — FFI boundaries only
- **Don't block in HLE calls** — title runs on same thread; async via `xasync` if needed

## KEY TYPES
| Type | Purpose |
|------|---------|
| `HleResolver` | Resolves imports: registry → host → `Missing` |
| `HostPolicy` | Which Windows DLLs allow pass-through |
| `HleModule` | Trait: `name()`, `exports()` → `Vec<HleExport>` |
| `HleExport` | `(dll, symbol) → address` mapping |
| `Provenance` | `Hle` / `Host` / `TitleDll` / `Stub` |
| `Resolution` | `Found { address, provenance }` / `Missing` |

## COMMANDS
```bash
# Build
cargo build -p victory-hle

# Build with diagnostics (scripted keys, audio capture)
cargo build -p victory-hle --features diagnostics

# Test import resolution
cargo test -p victory-hle --lib

# Census: find missing imports in a title
cargo run -p victory -- census D:\path\to\game
```