# PROJECT KNOWLEDGE BASE

**Generated:** 2026-12-16
**Commit:** simo-rx580 fork
**Branch:** main

## OVERVIEW
Old Wolf / victory-rx580: A Windows launcher and runtime that runs the Xbox Series version of GTA VI natively on PC, tuned for AMD Radeon RX 580 8 GB. Built on Simo's fork of VIctory (Xbox Series runtime by Marvisak). Rust workspace with 10 crates, Windows-only, GPL-3.0-or-later.

## STRUCTURE
```
victory-rx580/
├── crates/
│   ├── victory-core/       # Shared plumbing: config, policy, logging, pad
│   ├── victory-pe/         # Read-only PE32+/COFF analysis
│   ├── victory-loader/     # Runs title x86-64 code natively (prepare, map, bind, run)
│   ├── victory-hle/        # Xbox system API implementation (HLE modules)
│   ├── victory-gpu/        # D3D12.X on host D3D12 (largest crate)
│   ├── victory-shader/     # Xbox Series shaders → host shaders (DXBC/DXIL/GFX10)
│   ├── victory-formats/    # Platform data formats (texture, BCn, XMA, Opus)
│   ├── victory-pipeline/   # Offline game-data conversion (cache + converters)
│   └── victory-game/       # Game-specific logic
├── apps/victory/           # CLI front end: inspect, census, translate, run, warm
├── xtask/                  # Repo maintenance (policy check, git hooks)
├── rx580/                  # RX 580 settings, skip lists, mod menu (.NET), run script
├── shaders/replace/        # Shader replacement data
├── docs/                   # IGPU.md (Intel iGPU frame gen)
└── tests/fixtures/         # Test crates (hle-probe)
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Runtime entry point | `apps/victory/src/main.rs` | `victory run --execute` starts the title |
| Import resolution | `crates/victory-hle/src/lib.rs` | `HleResolver` → registry → host pass-through |
| GPU command translation | `crates/victory-gpu/src/lib.rs` | 140+ modules, every D3D12.X call handled |
| Shader translation | `crates/victory-shader/src/lib.rs` | DXBC → DXIL → GFX10 → host DXIL |
| Loader (prepare/map/bind) | `crates/victory-loader/src/lib.rs` | `prepare()` → `load()` → `ImportResolver` |
| Configuration | `crates/victory-core/src/config.rs` | `Config::load()`, paths outside repo |
| Asset policy | `crates/victory-core/src/policy.rs` | `ensure_outside_repo()` - enforced by xtask |
| RX 580 tuning | `rx580/NOTES.md` | Switches, skip lists, measured settings |
| Mod menu | `rx580/modmenu/` | .NET 8, runs alongside game |

## CODE MAP
| Symbol | Type | Location | Refs | Role |
|--------|------|----------|------|------|
| `HleResolver` | struct | `victory-hle/src/lib.rs` | high | Resolves imports: HLE modules → host → stub |
| `HleModule` | trait | `victory-hle/src/modules/mod.rs` | 24 impls | One per console API area (d3d12x, audio, xmem...) |
| `Device` | struct | `victory-gpu/src/device.rs` | high | Host D3D12 device wrapper, command entry |
| `CommandList` | struct | `victory-gpu/src/list.rs` | high | Records D3D12.X calls, executes on host |
| `PreparedImage` | struct | `victory-loader/src/prepare.rs` | med | Patched PE image ready for Windows loader |
| `ImportResolver` | trait | `victory-loader/src/resolve.rs` | high | Binds imports: HLE, host, title DLLs, stub |
| `Translator` | fn | `victory-shader/src/emit/mod.rs` | med | GFX10 → host DXIL, versioned cache key |
| `Converter` | trait | `victory-pipeline/src/lib.rs` | low | Bytes-in/bytes-out, content-addressed cache |
| `Config` | struct | `victory-core/src/config.rs` | med | Paths (game_dir, cache_dir, data_dir) |

## CONVENTIONS
- **Windows-only code**: `#[cfg(windows)]` on modules, not individual fns
- **Diagnostics features**: `diagnostics` feature per crate (frame capture, stack dumps, debug layer)
- **Error types**: `thiserror` with `#[error("...")]`, no `anyhow` in public APIs
- **Logging**: `tracing` initialized via `victory_core::logging::init()`
- **No repo writes**: `ensure_outside_repo()` guards all output paths (enforced by `cargo xtask policy`)
- **Edition 2024**, rust-version 1.88, MSVC target (`x86_64-pc-windows-msvc`)
- **Max line width**: 100 (rustfmt.toml)
- **Clippy**: `all = warn`, some allowed (type_complexity, needless_range_loop, undocumented_unsafe_blocks)

## ANTI-PATTERNS (THIS PROJECT)
- **Never write into the repository** — all derived data goes to user cache (%LOCALAPPDATA%)
- **No `unsafe` without SAFETY comment** — `undocumented_unsafe_blocks = allow` is temporary
- **No host pass-through for console-only DLLs** — `xmem.dll`, `xgameruntime.dll` must be HLE
- **No `as any` / `@ts-ignore` equivalents** — fix types, don't suppress
- **No blocking in hot paths** — GPU work uses fence/queue async, not `wait()`

## UNIQUE STYLES
- **Switch system**: `VICTORY_AB` runtime toggles (`switch::LiveFlag`) for live A/B testing
- **Skip file format**: `VICTORY_SKIP_FILE` with `@pass=0|2|4`, `@ambient=`, `@texmax=`, `@audio=` lines
- **Shader cache key**: `TRANSLATOR_VERSION` (bump on translation changes) + content hash
- **Content-addressed pipeline cache**: `victory-gpu::pipeline::Cache` keyed by converter id/version/input

## COMMANDS
```bash
# Build release (Windows)
cargo build --release -p victory

# Run with diagnostics (frame capture, stack dumps)
cargo build --profile diag -p victory --features diagnostics

# Policy check (run before commit)
cargo xtask policy

# Install git hooks (runs policy on staged)
cargo xtask install-hooks

# Test key crates
cargo test -p victory-loader --lib resolution
cargo test -p victory-gpu --lib igpu_fg::tests
cargo test -p victory-hle --lib lifecycle
```

## NOTES
- Target: Windows only (MSVC). Linux via Proton has community guide (`LINUX_GUIDE.md`)
- 32 GB RAM minimum, page file on SSD (32 GB+ commit)
- First run: shader precompile (`victory shaders`) takes minutes
- GPU hangs possible (driver reset) — save work before playing
- Mod menu keys: Numpad 0 / top-row 0 / F8 / Insert to toggle
- Environment variables override `victory.toml`: `VICTORY_GAME_DIR`, `VICTORY_CACHE_DIR`, `VICTORY_AUDIO=off`, `VICTORY_SKIP_FILE`, etc.

## Agent skills

### Issue tracker

GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context (one `CONTEXT.md` + `docs/adr/` at the root). See `docs/agents/domain.md`.