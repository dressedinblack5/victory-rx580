# VICTORY-SHADER AGENTS.md

**Generated:** 2026-12-16
**Crate:** `victory-shader` — Xbox Series shaders → host shaders

## OVERVIEW
Translates Xbox Series DXBC containers (DXIL + GFX10 code) into host DXIL. Xbox shaders may carry `XDAT` tables, `xbop` options, zlib-compressed GFX10 ISA. Console-only intrinsics require translation. Versioned cache key: `TRANSLATOR_VERSION` (bump on translation changes).

## STRUCTURE
```
victory-shader/src/
├── lib.rs                  # Re-exports, TRANSLATOR_VERSION, ShaderError
├── dxbc.rs                 # DXBC container parsing (FourCC, Part, Container)
├── dxil.rs                 # DXIL program, ShaderKind, XboxExtras (XDAT, xbop)
├── ir.rs                   # Intermediate representation (SSA, types, ops)
├── native.rs               # NativeProgram: HwStage, ResourceType, RootParam
├── gfx10/
│   ├── mod.rs              # GFX10 ISA decoder
│   ├── fields.rs           # Instruction field extraction
│   ├── opcodes.rs          # Opcode definitions
│   └── sp3.rs              # SP3 (shader profile 3) handling
├── emit/
│   ├── mod.rs              # emit::translate() entry point
│   ├── host.rs             # Host DXIL emission (RDNA float settings)
│   ├── bitcode.rs          # LLVM bitcode handling
│   └── host_wave.rs        # Host wave width selection (VICTORY_HOST_WAVE)
├── resource.rs             # Resource binding layout (CBV/SRV/UAV/sampler)
├── structure.rs            # Shader structure analysis
├── spill.rs                # Register spill handling
├── fold.rs                 # IR optimization passes (private)
├── io.rs                   # Shader I/O (input/output signatures)
├── bvh.rs                  # BVH/ray tracing shader handling
└── dxil/                   # DXIL validator integration (feature: host)
```

## WHERE TO LOOK
| Task | Location |
|------|----------|
| Translation entry | `emit/mod.rs` → `translate()` |
| DXBC parsing | `dxbc.rs` → `Container::parse()` |
| DXIL + Xbox extras | `dxil.rs` → `DxilProgram`, `XboxExtras` |
| GFX10 decode | `gfx10/mod.rs` → `Gfx10Program::decode()` |
| Host DXIL emit | `emit/host.rs` → `emit_host_dxil()` |
| Wave width config | `emit/host_wave.rs` → `host_wave::select()` |
| Native program | `native.rs` → `NativeProgram`, `native_programs()` |
| Cache key version | `lib.rs` → `TRANSLATOR_VERSION` (currently 3) |
| Shader kinds | `dxil.rs` → `ShaderKind` (VS, PS, CS, GS, HS, DS, MS, AS) |

## CONVENTIONS
- **`TRANSLATOR_VERSION` bump** = any change altering translation output (DXIL or host bindings)
- **Unsupported GFX10** → `ShaderError::Unsupported { offset, what }` (not a panic)
- **Malformed shader** → `ShaderError::Malformed` / `Isa` with offset
- **Host feature**: `features = ["host"]` enables DXIL validator (`dxil.dll`)
- **RDNA float settings**: `VICTORY_HOST_RDNA=1` selects RDNA emit path
- **Wave width**: `VICTORY_HOST_WAVE` / `VICTORY_HOST_MAX_WAVE` env vars
- **View heap limit**: `VICTORY_VIEW_LIMIT` caps descriptor heap slots

## ANTI-PATTERNS
- **Never change `TRANSLATOR_VERSION` without reason** — invalidates all cached shaders
- **Never panic on unsupported opcode** — return `ShaderError::Unsupported`
- **No host-only code in core modules** — `emit/host.rs` is feature-gated
- **Don't assume GFX10 = RDNA** — Xbox GFX10 has console-specific instructions

## KEY TYPES
| Type | Purpose |
|------|---------|
| `Container` | Parsed DXBC (parts: DXIL, XDAT, xbop, GFX10, etc.) |
| `DxilProgram` | Parsed DXIL + `XboxExtras` (XDAT, xbop, bitcode) |
| `Gfx10Program` | Decoded GFX10 ISA (instructions, registers, control flow) |
| `NativeProgram` | Translated host representation (stage, resources, root params) |
| `ShaderError` | `NotDxbc`, `Malformed`, `Isa`, `Unsupported` |
| `TRANSLATOR_VERSION` | Cache key component — **bump on translation changes** |

## COMMANDS
```bash
# Build
cargo build -p victory-shader

# Build with host DXIL validator (needs dxil.dll)
cargo build -p victory-shader --features host

# Translate shaders (CLI)
cargo run -p victory -- translate D:\path\to\game --validate --pipelines

# Precompile shader cache (once per translator version)
cargo run -p victory -- shaders D:\path\to\game

# Warm cache from run log hashes
cargo run -p victory -- translate D:\path\to\game --warm hashes.txt
```