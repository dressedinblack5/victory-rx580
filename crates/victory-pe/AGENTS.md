# VICTORY-PE AGENTS.md

**Generated:** 2026-12-16
**Crate:** `victory-pe` — Read-only PE32+/COFF analysis

## OVERVIEW
Parses x86-64 PE32+ images (Xbox Series titles, console DLLs, host binaries). Never modifies — patching lives in `victory-loader`. Uses `object` crate internally.

## STRUCTURE
```
victory-pe/src/
├── lib.rs          # Re-exports, PeError, MACHINE_AMD64
├── layout.rs       # Raw offsets: sections, imports, exports, TLS, CodeView
├── image.rs        # Parsed info: ImageInfo, ImportEntry, ExportInfo, TlsInfo
└── implib.rs       # COFF import library parsing
```

## WHERE TO LOOK
| Task | Location |
|------|----------|
| Parse PE image | `image.rs` → `ImageInfo::parse(bytes)` |
| Import directory | `layout.rs` → `ImportModule`, `ImportSymbol` |
| Export directory | `image.rs` → `ExportInfo` |
| TLS callbacks | `layout.rs` → `TlsInfo` |
| CodeView debug info | `image.rs` → `CodeViewInfo` |
| Import libraries | `implib.rs` |

## CONVENTIONS
- **Read-only** — no modification APIs
- **`PeError::Unsupported`** for 32-bit/ARM64, **`PeError::Malformed`** for corrupt
- **`MACHINE_AMD64 = 0x8664`** constant
- **Used by `victory-loader::prepare`** for raw offsets

## ANTI-PATTERNS
- **Never write PE modifications here** — that's `victory-loader::prepare`
- **Don't assume all PEs are valid** — handle `PeError`

## KEY TYPES
| Type | Purpose |
|------|---------|
| `ImageInfo` | Full parsed image (headers, sections, imports, exports, TLS, CodeView) |
| `ImportModule` | One DLL import: name, entries (name/ordinal, hint, IAT offset) |
| `ImportSymbol` | `Name { hint, name }` / `Ordinal { ordinal }` |
| `ExportInfo` | Exported functions: name, ordinal, RVA |
| `TlsInfo` | TLS directory: callbacks, index, size |

## COMMANDS
```bash
# Build
cargo build -p victory-pe

# Inspect a PE (via CLI)
cargo run -p victory -- inspect D:\path\to\file.exe --imports --exports
```