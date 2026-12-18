# VICTORY-CORE AGENTS.md

**Generated:** 2026-12-16
**Crate:** `victory-core` — Shared plumbing (config, policy, logging, pad)

## OVERVIEW
Minimal shared crate used by every other crate and tool. Configuration (user paths outside repo), asset policy guard (refuses writes into repo), logging setup, gamepad constants.

## STRUCTURE
```
victory-core/src/
├── lib.rs          # Re-exports: Config, PolicyError, ensure_outside_repo
├── config.rs       # Config: game_dir, cache_dir, data_dir, test_titles
├── policy.rs       # ensure_outside_repo() — enforces asset policy
├── logging.rs      # tracing init: victory_core::logging::init(level)
└── pad.rs          # Gamepad constants (XINPUT buttons, sticks)
```

## WHERE TO LOOK
| Task | Location |
|------|----------|
| Load configuration | `config.rs` → `Config::load()` |
| Path validation | `policy.rs` → `ensure_outside_repo(path)` |
| Logging setup | `logging.rs` → `init("info" \| "debug" \| "trace")` |
| Gamepad buttons | `pad.rs` → `XINPUT_*` constants |

## CONVENTIONS
- **All paths outside repo** — `Config::load()` reads `victory.toml` + env vars (`VICTORY_GAME_DIR`, `VICTORY_CACHE_DIR`, `VICTORY_DATA_DIR`, `VICTORY_TEST_TITLES`)
- **`ensure_outside_repo()` called on every output path** — enforced by `cargo xtask policy`
- **Config file git-ignored** — copy `victory.example.toml` to `victory.toml`
- **`diagnostics` feature** enables debug/trace via `VICTORY_LOG`

## ANTI-PATTERNS
- **Never write into the repository** — `ensure_outside_repo()` panics if violated
- **No hardcoded paths** — always via `Config`
- **No direct `std::env::var` for config** — use `Config::load()`

## KEY TYPES
| Type | Purpose |
|------|---------|
| `Config` | `game_dir`, `cache_dir`, `data_dir`, `test_titles`, `source` |
| `PolicyError` | `InsideRepo`, `NotAbsolute` |
| `ensure_outside_repo(path)` | Returns `Result<(), PolicyError>` |

## COMMANDS
```bash
# Build
cargo build -p victory-core

# Policy check (run before commit)
cargo xtask policy
```