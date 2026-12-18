# VICTORY-GPU AGENTS.md

**Generated:** 2026-12-16
**Crate:** `victory-gpu` — D3D12.X on host D3D12

## OVERVIEW
Translates every D3D12.X command (from title's inlined code) into host D3D12 calls. Title GPU addresses = CPU addresses (unified console memory). 140+ modules, Windows-only. Largest crate (~123 .rs files).

## STRUCTURE
```
victory-gpu/src/
├── lib.rs                  # Re-exports, switch system, public fns
├── device.rs               # Device creation, adapter, feature levels
├── dxgi.rs                 # Adapter, factory, swap chain (planned: present)
├── resource/               # Heaps, buffers, textures, views
├── descriptor/             # Descriptor heaps (CBV/SRV/UAV, sampler, RTV/DSV)
├── list.rs                 # Command allocators + lists (record → execute)
├── queue.rs                # Command queues, fence signaling
├── fence.rs                # Fence wrapper, GPU wait
├── pipeline/               # Pipeline state objects (graphics, compute, RT)
├── root.rs                 # Root signatures
├── signature.rs            # Command signatures (execute indirect)
├── query.rs                # Query heaps (occlusion, timestamp, pipeline stats)
├── frame.rs                # Frame pacing, dt clamp, presentation
├── object.rs               # Base for all console graphics objects
├── console.rs              # Console model (Series X/S, memory layout)
├── shader_cache.rs         # Content-addressed shader + pipeline cache
├── recomp_mem.rs           # Heap 0/2 allocation tracker, readback filter
├── port_descriptors.rs     # Renderer port #2 switch/marks for launcher
├── title_tune.rs           # Per-title quality patches (shadows, LOD, etc.)
├── timeline.rs             # Timeline semaphores for cross-queue sync
├── host/                   # Host D3D12 interop (device, lists, resources)
├── draw/                   # Draw call translation, vertex/index buffers
├── draw_map.rs             # Per-draw recording (VICTORY_DRAW_MAP)
├── port/                   # Port 0/1/2 command translation
├── port_cbv.rs             # CBV porting
├── port_descriptors.rs     # Descriptor porting
├── port_journal.rs         # Port command journaling
├── copy_census.rs          # Copy operation statistics
├── residency.rs            # Resource residency management
├── memory.rs               # GPU memory allocation, mapping
├── texture.rs              # Texture creation, layout, copies
├── tiles.rs                # Tiled resource support
├── upload.rs               # Upload heap management
├── watch.rs                # Memory access tracking (read/write/remap)
├── hang_guard.rs           # TDR detection, device removed reporting
├── tdr.rs                  # Timeout detection and recovery
├── igpu_fg.rs              # Intel iGPU frame generation (experimental)
├── lightprobe.rs           # Light probe handling
├── texlate.rs              # Texture translation
├── texstore.rs             # Texture storage
├── compose.rs              # Composition passes
├── shadow.rs               # Shadow map handling
├── skip_clear.rs           # Clear optimization
├── safecopy.rs             # Safe copy operations
├── inplace.rs              # In-place resource updates
├── masked.rs               # Masked operations
├── indirect.rs             # Indirect draw/dispatch
├── primitive.rs            # Primitive topology, index buffers
├── pool.rs                 # Resource pools
├── prep_parts.rs           # Pipeline preparation
├── thread_cpu.rs           # CPU thread affinity
├── cores.rs                # Core assignment, priority
├── allocwatch.rs           # Allocation tracking
├── ambient.rs              # Ambient light
├── land.rs                 # Terrain/landscape
├── picked.rs               # Picked resources
├── switch.rs               # VICTORY_AB runtime toggles
├── ab.rs                   # A/B test framework
├── copystat.rs             # Copy phase sampling
├── popwatch.rs             # Population watch
├── book.rs                 # Pipeline book (recorded pipelines)
├── capture.rs              # Frame capture (diagnostics)
├── faultbook.rs            # Fault recording
└── replay/                 # Frame replay (diagnostics)
    ├── mod.rs
    ├── play.rs
    └── record.rs
```

## WHERE TO LOOK
| Task | Location |
|------|----------|
| Device creation | `device.rs` → `Device::new()` |
| Command list recording | `list.rs` → `CommandList` |
| Resource creation | `resource/` (heap, buffer, texture, views) |
| Descriptor heaps | `descriptor/` (CBV/SRV/UAV, sampler, RTV/DSV) |
| Pipeline states | `pipeline/` (graphics, compute, library, RT) |
| Shader cache | `shader_cache.rs` + `victory-shader` crate |
| Recomp memory | `recomp_mem.rs` (heap 0/2 tracker) |
| Skip/quality switches | `title_tune.rs`, `switch.rs`, `ab.rs` |
| Frame pacing | `frame.rs` (`max_frame_dt_ms`, `frames_begun`) |
| GPU hang detection | `hang_guard.rs`, `tdr.rs` |
| Diagnostics (capture/replay) | `capture.rs`, `replay/`, `copystat.rs` |

## CONVENTIONS
- **All modules `#[cfg(windows)]`** unless pure (console.rs, resource.rs, object.rs, etc.)
- **Public re-exports in lib.rs** — internal modules stay private
- **Host interop in `host/`** — `host::Device`, `host::CommandList` wrap raw D3D12
- **No blocking waits** — use fence + queue async; `queue::wait()` only in shutdown
- **Shader cache key**: `TRANSLATOR_VERSION` (from victory-shader) + content hash
- **Diagnostics feature** gates: `capture`, `replay`, `copystat`, `book`, `faultbook`, `popwatch`, `ab`

## ANTI-PATTERNS
- **Never call `ID3D12Device::Create*` directly** — go through `host::Device` wrappers
- **Never assume host GPU address = title GPU address** — use `resource::GpuVa` mapping
- **No `unsafe` without SAFETY comment** — several blocks still lack one (tracked)
- **No synchronous readback in hot path** — `recomp_mem` uses async readback filter

## KEY TYPES
| Type | Purpose |
|------|---------|
| `Device` | Main device, owns queues, heaps, cache |
| `CommandList` | Records commands, submits to queue |
| `Resource` | Buffer/texture + GPU VA + host mapping |
| `DescriptorHeap` | Typed heap (CBV/SRV/UAV, sampler, RTV, DSV) |
| `PipelineState` | Graphics/compute/RT pipeline + root signature |
| `Fence` | GPU sync, `wait()` / `signal()` |
| `ShaderCache` | Content-addressed shader + pipeline cache |
| `RecompMem` | Heap 0/2 allocation tracker for surgical recomp |

## COMMANDS
```bash
# Build
cargo build -p victory-gpu

# Build with diagnostics (frame capture, replay, stack dumps)
cargo build -p victory-gpu --features diagnostics

# Test
cargo test -p victory-gpu --lib igpu_fg::tests
cargo test -p victory-gpu --lib panel::tests
```