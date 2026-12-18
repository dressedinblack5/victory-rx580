//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU16, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

/// Maximum number of concurrent CS->GFX emulated mesh slots in the Polaris
/// batch ring (`VICTORY_MESH_BATCH`, default 8, clamped `1..=16`).
pub(crate) const MESH_EMU_MAX_SLOTS: usize = 16;

/// Number of emulated indirect mesh draws batched together (CS0..CSn -> 1
/// batched UAV->SRV barrier -> GFX0..GFXn) before flushing (`VICTORY_MESH_BATCH`,
/// default 8; set `1` to disable batching and allocate a single 32 MiB slot).
pub(crate) fn mesh_batch_limit() -> usize {
    match MESH_BATCH_LIVE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => mesh_batch_slots(),
        live => live.min(mesh_batch_slots()),
    }
}

/// Slots made at the start: `VICTORY_MESH_BATCH` (default 8, `1..=16`).
fn mesh_batch_slots() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_MESH_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, MESH_EMU_MAX_SLOTS)
    })
}

/// A batch size set while the title runs: the line `@mesh_batch=<2..16>` of
/// the skip file (0 or none: `VICTORY_MESH_BATCH`), at most the slots made
/// at the start. With more slots made than used, the batches are shorter.
static MESH_BATCH_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Takes the line `@mesh_batch=<n>` of the skip file.
pub(crate) fn read_live_mesh_batch(text: &str) {
    let n = text
        .lines()
        .find_map(|l| {
            l.trim()
                .strip_prefix("@mesh_batch=")?
                .trim()
                .parse::<usize>()
                .ok()
        })
        .filter(|n| (2..=MESH_EMU_MAX_SLOTS).contains(n))
        .unwrap_or(0);
    if MESH_BATCH_LIVE.swap(n, std::sync::atomic::Ordering::Relaxed) != n {
        tracing::info!(
            live = n,
            slots = mesh_batch_slots(),
            "emulated mesh batch (@mesh_batch; 0: VICTORY_MESH_BATCH)"
        );
    }
}

/// Bytes of one emulated mesh slot: `VICTORY_MESH_SLOT_MB=<8..64>` (default
/// 8, or 32 where there is one slot). A draw's groups past what its slot
/// holds are dropped without a word: whole models vanish where the count of
/// the groups a draw asks for goes over it and back (container stacks in
/// the port, 2026-11-29: up to 1,248 asked for in a frame line, about 170 to
/// 340 fit).
fn mesh_slot_bytes(slots: usize) -> u64 {
    static MB: OnceLock<Option<u64>> = OnceLock::new();
    let set = *MB.get_or_init(|| {
        std::env::var("VICTORY_MESH_SLOT_MB")
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    });
    match set {
        Some(mb) => mb.clamp(8, 64) << 20,
        None if slots <= 1 => 32 << 20,
        None => 8 << 20,
    }
}

/// One line a second of what holds the card's memory (`VRAM census`), for
/// small cards: the budget and use the system reports, the title textures'
/// host copies (alive, bytes, let go as idle since the start), the texture
/// pool's blocks and what of them textures hold, textures taken level by
/// level (tiles given, their heaps), render targets and twins, card copies
/// of title buffers, and whether new textures have room.
#[cfg(windows)]
fn vram_census() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(host) = host() else {
        return;
    };
    let mb = |b: u64| b >> 20;
    let [budget, used, shared_budget, shared] = host.video_memory().unwrap_or_default();
    let k = |i: usize| crate::resource::KINDS[i].load(Relaxed);
    let all_tex = crate::resource::HOST_TEXTURES[1].load(Relaxed);
    let pool_blocks = crate::pool::memory()[0] << 20;
    let pool_free = crate::pool::texture_room();
    let t = |i: usize| crate::tiles::STATS[i].load(Relaxed);
    let [buf, bvh] = crate::shadow::vram_breakdown();
    let over_line =
        crate::resource::over_vram_line(budget, used, crate::resource::vram_margin_bytes());
    let mem = Some([budget, used, shared_budget, shared]);
    tracing::info!(
        "VRAM census: budget {} MB, in use {} MB (shared {} MB, over the line by {} MB); title textures {} alive {} MB ({} let go as idle so far, {} MB; {} made again); \
         texture pool {} MB in blocks, {} MB free in them; level by level {} textures, {} MB given of {} MB in heaps (whole {} MB); \
         host textures in all {} {} MB (targets and twins {} MB); card buffer copies {} MB, by address {} MB; \
         room for new textures {} (dedicated {})",
        mb(budget),
        mb(used),
        mb(shared),
        mb(over_line),
        k(0),
        mb(k(1)),
        k(2),
        mb(k(3)),
        k(4),
        mb(pool_blocks),
        mb(pool_free),
        t(0),
        mb(t(2)),
        mb(t(3)),
        mb(t(1)),
        crate::resource::HOST_TEXTURES[0].load(Relaxed),
        mb(all_tex),
        mb(all_tex.saturating_sub(k(1))),
        mb(buf),
        mb(bvh),
        // (With the shared budget: 0 there always said no, L0 overflow or not.)
        crate::resource::room(mem),
        crate::resource::dedicated_room(mem),
    );
    // Once a minute (the census comes every five seconds): what the card's
    // written textures are, for 4 GB testers' logs.
    static CENSUS_N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if CENSUS_N.fetch_add(1, Relaxed) % 12 == 0 {
        tracing::info!(
            "VRAM census of the card's written textures: {}",
            crate::resource::written_shapes_line()
        );
    }
    if crate::ledger::on() {
        crate::ledger::log(used);
    }
}

/// The most of the card's memory taken as this process's budget, in bytes,
/// whatever the system gives (`VICTORY_VRAM_BUDGET_MB=<n>`, 2048 at least;
/// not given: the system's budget). Textures, card copies of title buffers
/// and the room kept for render targets are sized from the budget, so a
/// smaller one keeps a 4 GB card from filling to the point where the system
/// moves its memory into the PC's; on a bigger card it stands in for a small
/// one in tests. (From readmet3xt-lab/foxhound, GPL-3.0-or-later.)
pub(crate) fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB")
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;
        let mb = mb.max(2048);
        tracing::info!(
            mb,
            "the card's memory: no more than this is taken as the budget (VICTORY_VRAM_BUDGET_MB)"
        );
        Some(mb << 20)
    })
}

/// The state mesh emulation slots are read in by draws: shader resource,
/// and with `VICTORY_EMU_INDEXED=1` index buffer too.
pub(crate) fn emu_read_state() -> D3D12_RESOURCE_STATES {
    if victory_shader::emit::emu_indexed_on() {
        D3D12_RESOURCE_STATES(
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_INDEX_BUFFER.0,
        )
    } else {
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
    }
}

/// Maximum draws queued in one Ping-Pong mesh emulation bank for legacy
/// CPU-sub-allocated batches (`VICTORY_MESH_PINGPONG=0` disables).
pub(crate) const EMU_PINGPONG_LEGACY_MAX_SLOTS: usize = 64;

/// Maximum draws queued in one Ping-Pong mesh emulation bank when GPU
/// exact-size bump-packing (`@mesh_packed_idx=1`) is active (matches
/// `crate::indirect::batch::JOBS`).
pub(crate) const EMU_PINGPONG_MAX_SLOTS: usize = 256;

/// Whether emulated mesh batching uses two single-resource Ping-Pong banks
/// (`2 × 128 MB = 256 MB` on 8 GB cards) with dynamic per-pipeline sub-slot
/// sizing, 1 barrier per bank, and CS/GFX overlap (`VICTORY_MESH_PINGPONG=0`
/// disables; default ON when `VICTORY_MESH_BATCH > 1`).
pub(crate) fn mesh_pingpong_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mesh_batch_slots() > 1 && std::env::var_os("VICTORY_MESH_PINGPONG").is_none_or(|v| v != "0")
    })
}

/// Live `@mesh_batch` override (0 if unset).
pub(crate) fn mesh_batch_live() -> usize {
    MESH_BATCH_LIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Byte stride per batch slot in `MeshEmuBuffers::meta_buf` for wave-compacted
/// indexed draws (`VICTORY_EMU_COMPACT`). Each slot holds 16 bytes of legacy
/// multi-record metadata followed by a 20-byte `D3D12_DRAW_INDEXED_ARGUMENTS`
/// record at [`EMU_META_DRAW_OFFSET`].
pub(crate) const EMU_META_STRIDE: u64 = 64;
/// Byte offset of `D3D12_DRAW_INDEXED_ARGUMENTS` inside each `meta_buf` slot.
pub(crate) const EMU_META_DRAW_OFFSET: u64 = 16;

/// Whether emulated indexed mesh draws compact surviving primitives via wave
/// ballot into `MeshEmuBuffers::meta_buf` (`VICTORY_EMU_COMPACT=0` disables;
/// default ON when `VICTORY_EMU_INDEXED=1` and `VICTORY_EMU_FAST!=0`).
pub(crate) fn emu_compact_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        victory_shader::emit::emu_indexed_on()
            && victory_shader::emit::emu_fast_on()
            && std::env::var_os("VICTORY_EMU_COMPACT").is_none_or(|v| v != "0")
    })
}

/// `VICTORY_EMU_VRAM_META=0` keeps `meta_init` in UPLOAD heap instead of
/// uploading it once to resident DEFAULT VRAM (default ON).
pub(crate) fn emu_vram_meta_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EMU_VRAM_META").is_none_or(|v| v != "0"))
}

/// `VICTORY_EMU_TIGHT_SLOTS=0` reverts Ping-Pong indirect slot tiers to the
/// Round 3 thresholds (default ON: 700-group safe tiers -> 2x more draws/bank).
pub(crate) fn emu_tight_slots_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EMU_TIGHT_SLOTS").is_none_or(|v| v != "0"))
}

/// `VICTORY_EMU_DIRECT_BATCH=0` disables batching + wave-compacting direct
/// `draw_mesh(x)` calls into the Ping-Pong bank (default ON when Ping-Pong is ON).
pub(crate) fn emu_direct_batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mesh_pingpong_on() && std::env::var_os("VICTORY_EMU_DIRECT_BATCH").is_none_or(|v| v != "0")
    })
}

pub(crate) struct MeshEmuPingPong {
    pub(crate) banks: [(ID3D12Resource, u64); 2],
    pub(crate) bank_bytes: u64,
    pub(crate) metas: [(ID3D12Resource, u64); 2],
    pub(crate) meta_bytes: u64,
    pub(crate) meta_init: ID3D12Resource,
    /// Dedicated indirect-argument + compaction meta buffers for
    /// `@mesh_packed_idx=1` (`256` slots × 64 B + trailing stride guard =
    /// 16,640 B per bank). Kept separate from `metas` so direct `draw_mesh`
    /// `CopyBufferRegion` resets never overwrite pre-initialized packed slots.
    pub(crate) packed_metas: [(ID3D12Resource, u64); 2],
    pub(crate) packed_meta_bytes: u64,
}

impl MeshEmuPingPong {
    /// Picks a dynamic sub-slot size inside one Ping-Pong bank for a pipeline
    /// whose meshlet groups take `group_bytes` bytes each.
    /// With `VICTORY_EMU_TIGHT_SLOTS=1` (default ON), guarantees >= 710 groups
    /// per indirect draw (> 657 max observed in GTA 6) across 2/4/8/16/32 MiB tiers.
    pub(crate) fn slot_bytes_for(&self, group_bytes: u64) -> u64 {
        let cap = self.bank_bytes;
        let pick: u64 = if emu_tight_slots_on() {
            if group_bytes <= 2_800 {
                2 << 20
            } else if group_bytes <= 5_800 {
                4 << 20
            } else if group_bytes <= 11_800 {
                8 << 20
            } else if group_bytes <= 23_600 {
                16 << 20
            } else {
                32 << 20
            }
        } else if group_bytes <= 4_096 {
            4 << 20
        } else if group_bytes <= 10_240 {
            8 << 20
        } else if group_bytes <= 22_528 {
            16 << 20
        } else {
            32 << 20
        };
        pick.min(cap)
    }
}

pub(crate) struct MeshEmuBuffers {
    pub(crate) slots: Vec<(ID3D12Resource, u64)>,
    pub(crate) out_buf: ID3D12Resource,
    pub(crate) out_gpu: u64,
    pub(crate) out_size: u64,
    pub(crate) meta_buf: ID3D12Resource,
    pub(crate) meta_gpu: u64,
    pub(crate) meta_init_buf: ID3D12Resource,
    pub(crate) meta_bytes: u64,
    pub(crate) pingpong: Option<MeshEmuPingPong>,
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// Shader-visible heaps of one slot, bound where a list sets no view or
    /// no sampler heap ([`fallback_heaps`]).
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    mesh_emu: OnceLock<Option<MeshEmuBuffers>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
/// In parts, a thread always in the same one: the list threads and those of
/// the heaps' records retire some 10,000 views a frame, and stood 12 ms a frame
/// for one lock of them all (run city1).
static RETIRED: [Mutex<std::collections::VecDeque<(u64, Retired)>>; 16] =
    [const { Mutex::new(std::collections::VecDeque::new()) }; 16];

/// The calling thread's part of [`RETIRED`].
fn retired() -> std::sync::MutexGuard<'static, std::collections::VecDeque<(u64, Retired)>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static PART: usize = NEXT.fetch_add(1, Ordering::Relaxed) % RETIRED.len();
    }
    // (A thread that ends may come here after its locals are gone.)
    let part = PART.try_with(|p| *p).unwrap_or(0);
    RETIRED[part].lock().unwrap_or_else(|e| e.into_inner())
}

/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
    /// Batched resources retired once per translated list chunk (`VICTORY_KEEP_REF_LOCAL=1`,
    /// from larpxiaohu/victory-xiaohu v2.2 (b4a59d300), GPL-3.0).
    Resources(Vec<ID3D12Resource>),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 3_000;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let share = |percent: u64| budget / 100 * percent;
    if used < share(85) {
        (KEPT_MS, u64::MAX)
    } else if used < share(93) {
        (IDLE_MS, used - share(80))
    } else {
        (SHORT_MS, used - share(84))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep =
        *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else if !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() {
        D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

/// Whether `Host::upload_buffer` and `HostList::upload` staging buffers are
/// created resident directly (`D3D12_HEAP_FLAG_NONE`) without the
/// `CREATE_NOT_RESIDENT` + `MakeResident()` kernel stall
/// (`VICTORY_UPLOAD_RESIDENT=1`; off by default).
fn upload_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_UPLOAD_RESIDENT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("upload and list staging buffers created resident directly (VICTORY_UPLOAD_RESIDENT=1)");
        }
        on
    })
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some.
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain object creation; the objects the list names are kept.
    unsafe {
        if aside.is_none() {
            let buffer = |kind: D3D12_HEAP_TYPE,
                          state: D3D12_RESOURCE_STATES|
             -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: kind,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })?;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let Some(a) = aside.as_mut() else {
            return Ok(());
        };
        a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        if a.fence.GetCompletedValue() < a.value {
            a.fence.SetEventOnCompletion(a.value, a.event)?;
            WaitForSingleObject(a.event, INFINITE);
        }
    }
    let us = started.elapsed().as_micros() as u64;
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    Ok(())
}

/// Maximum wave lane count reported by the host GPU (`D3D12_OPTIONS1::WaveLaneCountMax`).
/// 32 on NVIDIA, 64 on AMD.
static HOST_MAX_WAVE: AtomicU32 = AtomicU32::new(0);

/// Actual PCI vendor ID of the host adapter (not wave width, since other
/// vendors can be wave32). Used for capped-heap NVIDIA view guard (by Taliban).
static HOST_VENDOR: AtomicU32 = AtomicU32::new(0);

/// Whether the host D3D12 adapter is NVIDIA (`0x10de`).
pub(crate) fn is_nvidia_adapter() -> bool {
    HOST_VENDOR.load(Ordering::Relaxed) == 0x10de
}

/// Hardware Variable Rate Shading tier (`D3D12_OPTIONS6::VariableShadingRateTier`,
/// 0 = unsupported, 1 = Tier 1, 2 = Tier 2). Used to gate `@vrs_tier1`.
static HOST_VRS_TIER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
pub(crate) fn host_vrs_tier() -> u8 {
    HOST_VRS_TIER.load(Ordering::Relaxed)
}

/// Whether the host GPU has a max wave size of 32 (NVIDIA).
#[inline]
pub(crate) fn is_wave32_host() -> bool {
    HOST_MAX_WAVE.load(Ordering::Relaxed) == 32
}

/// Times, microseconds and the longest of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// New memory (made with [`not_resident`]) is resident when this returns.
pub(crate) fn resident(
    device: &ID3D12Device,
    object: &impl Interface,
) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
/// Whether a list always has a view heap and a sampler heap bound, ours of
/// one slot for one the title did not set (, from
/// upstream 641835a4; off by default).
pub(crate) fn fallback_heaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FALLBACK_HEAPS").is_some_and(|v| v == "1"))
}

pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    // (`VICTORY_RESIDENCY=1`: the smaller of free RAM and free commit.)
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    ram_idle_for(
        effective,
        keep_freed() && !crate::residency::limited_host_ram(),
    )
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// System-RAM pressure band for optional caches. Resident working set and
/// private bytes describe this process; free physical and commit headroom
/// guard the PC and other processes. Windows API queries never change the
/// pagefile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RamBand {
    Calm,
    Watch,
    High,
}

/// Band for one sample. Entering Watch or High needs a higher watermark than
/// leaving it, so a value near a threshold does not toggle the policy every
/// sample.
pub(crate) fn ram_band(
    previous: RamBand,
    working: u64,
    private: u64,
    free_physical: u64,
    commit_headroom: u64,
    total_physical: u64,
    commit_limit: u64,
) -> RamBand {
    const GIB: u64 = 1024 * 1024 * 1024;
    // Fractions of the machine, so a 64 GB host is not treated like the
    // 32 GB one. The free and headroom floors stay absolute: pressure is
    // pressure however big the machine is.
    let high = private * 5 >= commit_limit * 4
        || working * 2 >= total_physical
        || free_physical < 2 * GIB
        || commit_headroom < GIB;
    let watch = private * 10 >= commit_limit * 7
        || working * 4 >= total_physical
        || free_physical < 4 * GIB
        || commit_headroom < 2 * GIB;
    let wanted = if high {
        RamBand::High
    } else if watch {
        RamBand::Watch
    } else {
        RamBand::Calm
    };
    let safe_high = private * 20 <= commit_limit * 13
        && working * 4 <= total_physical
        && free_physical >= 4 * GIB
        && commit_headroom >= 3 * GIB;
    let safe_watch = private * 5 <= commit_limit * 3
        && working * 5 <= total_physical
        && free_physical >= 6 * GIB
        && commit_headroom >= 3 * GIB;
    match (previous, wanted) {
        (RamBand::High, RamBand::Calm) if !safe_high => RamBand::Watch,
        (RamBand::Watch, RamBand::Calm) if !safe_watch => RamBand::Watch,
        _ => wanted,
    }
}

/// The six numbers [`ram_band`] needs, from Windows. `None` if a query fails,
/// so a caller can keep its old band instead of guessing.
#[cfg(windows)]
pub(crate) fn ram_sample() -> Option<(u64, u64, u64, u64, u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: plain data the call fills in.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return None;
    }
    Some((
        c.WorkingSetSize as u64,
        c.PagefileUsage as u64,
        m.ullAvailPhys,
        m.ullAvailPageFile,
        m.ullTotalPhys,
        m.ullTotalPageFile,
    ))
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    crate::descriptor::flush_deferred_nulls();
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    // Back off futile pressure trim storms for 10 s when shared GPU memory
    // stays high and trimming freed nothing (`@trim_backoff=0` or
    // `VICTORY_TRIM_BACKOFF=0` restores legacy every-second trimming; default ON).
    // Never suppresses trims when `critical_commit()` is true.
    // CREDITS: xSavunBeyHD/Nextena commit b0c73bd (GPL-3).
    let trim_backoff =
        crate::live_on!(crate::switch::LiveFlag::TrimBackoff, "VICTORY_TRIM_BACKOFF");
    static FUTILE_TRIM_UNTIL_MS: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);
    const FUTILE_BACKOFF_MS: u64 = 10_000;
    const FUTILE_MIN_FREED_BYTES: u64 = 32 << 20;
    let critical = crate::residency::critical_commit();
    let backed_off =
        trim_backoff && !critical && now < FUTILE_TRIM_UNTIL_MS.load(Ordering::Relaxed);
    if crate::residency::pressured() && !backed_off {
        let before_shared = host()
            .and_then(|h| h.video_memory())
            .map_or(0, |[_, _, _, s]| s);
        trim_spare_chunks();
        crate::texback::trim_spare();
        if trim_backoff && !critical && crate::residency::shared_pressured() {
            let after_shared = host()
                .and_then(|h| h.video_memory())
                .map_or(before_shared, |[_, _, _, s]| s);
            if before_shared.saturating_sub(after_shared) < FUTILE_MIN_FREED_BYTES {
                let was = FUTILE_TRIM_UNTIL_MS.swap(now + FUTILE_BACKOFF_MS, Ordering::Relaxed);
                if was <= now {
                    tracing::info!(
                        shared_mib = after_shared >> 20,
                        "pressure trim freed <32 MiB shared GPU memory: backing off for 10 s (@trim_backoff=0 disables)"
                    );
                }
            }
        }
    }
    crate::pool::room(host().and_then(|h| h.video_memory()));
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    let res_went = crate::resource::let_go_idle();
    let res_moved = crate::resource::compact();
    // Under `@tables_fast=1`, `shadow::let_go_idle` already bumps epoch when `n > 0`
    // and `resource::let_go_idle` already bumps per-resource `RES_GEN`, so only
    // bump the global epoch if compaction moved textures (avoids wiping all 4
    // recording threads' persistent `ListViews` caches every 1.0 s when idle!).
    if !crate::descriptor::host::tables_fast_on() || res_moved {
        let _ = res_went;
        crate::descriptor::host::bump_view_cache_epoch();
    }
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (
        STARTED.load(Ordering::Acquire),
        FINISHED.load(Ordering::Acquire),
    )
}

/// Approximate count of objects waiting in `RETIRED` across all shards so
/// async `bury()` can fall back to synchronous draining if a burst piles up.
static RETIRED_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED_PENDING.fetch_add(1, Ordering::Relaxed);
    retired().push_back((started, Retired::Any(Box::new(object))));
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED_PENDING.fetch_add(1, Ordering::Relaxed);
    retired().push_back((started, Retired::Resource(object)));
}

/// [`retire_resource`] of several at once (`VICTORY_KEEP_REF_LOCAL=1`,
/// from larpxiaohu/victory-xiaohu v2.2 (b4a59d300), GPL-3.0).
pub(crate) fn retire_resources(objects: Vec<ID3D12Resource>) {
    if objects.is_empty() {
        return;
    }
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    let n = objects.len() as u64;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(n, Ordering::Relaxed);
        drop(objects);
        return;
    }
    RETIREMENTS[1].fetch_add(n, Ordering::Relaxed);
    RETIRED_PENDING.fetch_add(1, Ordering::Relaxed);
    if crate::descriptor::host::keep_ref_local_on() {
        retired().push_back((started, Retired::Resources(objects)));
    } else {
        let mut r = retired();
        r.extend(
            objects
                .into_iter()
                .map(|object| (started, Retired::Resource(object))),
        );
    }
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
pub(crate) fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() {
            16
        } else {
            64
        };
        std::env::var("VICTORY_BURY_LAG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    })
}

/// Whether retired D3D12 resources are dropped asynchronously on a bounded
/// background reaper thread (default ON; `VICTORY_BURY_ASYNC=0` keeps them
/// on landing). Wakes `victory-bury` every ~16 ms and still drains
/// synchronously immediately on `critical_commit()` or when > 256 objects are
/// pending.
fn bury_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BURY_ASYNC").is_none_or(|v| v != "0");
        if on {
            tracing::info!(
                "bounded async bury reaper active (VICTORY_BURY_ASYNC=0: drop on landing)"
            );
        }
        on
    })
}

fn bury_now(finished: u64) {
    let finished = finished.saturating_sub(bury_lag());
    let mut done: Vec<(u64, Retired)> = Vec::new();
    for part in &RETIRED {
        let mut retired = part.lock().unwrap_or_else(|e| e.into_inner());
        let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
        if n > 0 {
            done.extend(retired.drain(..n));
        }
    }
    if !done.is_empty() {
        let _ = RETIRED_PENDING.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(cur.saturating_sub(done.len()))
        });
    }
    drop(done);
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be.
fn bury(finished: u64) {
    if !bury_async()
        || crate::residency::critical_commit()
        || RETIRED_PENDING.load(Ordering::Relaxed) > 256
    {
        bury_now(finished);
        return;
    }
    static TARGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static LAST_WAKE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static WAKE: OnceLock<std::sync::Arc<(Mutex<u64>, std::sync::Condvar)>> = OnceLock::new();
    TARGET.fetch_max(finished, Ordering::Release);
    let now = coarse_ms();
    let last = LAST_WAKE.load(Ordering::Relaxed);
    if now < last + 16
        || LAST_WAKE
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let pair = WAKE.get_or_init(|| {
        let pair = std::sync::Arc::new((Mutex::new(0u64), std::sync::Condvar::new()));
        let worker_pair = std::sync::Arc::clone(&pair);
        let _ = std::thread::Builder::new()
            .name("victory-bury".into())
            .spawn(move || {
                let (lock, cv) = &*worker_pair;
                let mut seen = 0u64;
                loop {
                    let target = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while *guard <= seen {
                            guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        seen = *guard;
                        seen
                    };
                    let _ = std::panic::catch_unwind(|| bury_now(target));
                }
            });
        pair
    });
    let target = TARGET.load(Ordering::Acquire);
    if let Ok(mut guard) = pair.0.try_lock()
        && target > *guard
    {
        *guard = target;
        pair.1.notify_one();
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> =
    Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(
            text,
            "\n  {:.1} ms before, thread {thread}: {what}",
            ms(*at)
        );
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    if let Some(host) = made_host() {
        crate::hang_guard::device_removed(&host.device);
    }
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !(trail_on() || dred_any()) || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if dred_any() {
        let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
        tracing::error!(
            "device-removed data{}",
            if data.is_empty() { "; none" } else { &data }
        );
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Times the frame-rate line took (swapped to 0) the counters above: the
/// slow-frame line ([`Meter::slow_frame`]) reads them whole after that.
static LINE_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_SLOW_FRAME_MS=<ms>` (off without it): one line for each frame at
/// least that long between presents and well over the frames before it.
fn slow_frame_ms() -> f64 {
    static MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_SLOW_FRAME_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|ms| *ms > 0.0)
            .unwrap_or(0.0)
    })
}

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 {
        (now_us() + 1).saturating_sub(since)
    } else {
        0
    };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] =
        [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 {
            (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0)
        } else {
            0.0
        }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => {
                text.push_str("; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command")
            }
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn conservative_raster_tier(device: &ID3D12Device) -> i32 {
    let mut opt = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: queries D3D12_FEATURE_D3D12_OPTIONS into `opt`.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut opt).cast(),
            size_of_val(&opt) as u32,
        )
    }
    .map_or(0, |()| opt.ConservativeRasterizationTier.0)
}

fn create() -> windows::core::Result<Host> {
    crate::switch::log_startup_defaults();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!(
                    "crash tracing asked for and not there: no device-removed data settings"
                );
            }
        } else if crate::hang_guard::on() {
            // The hang guard: breadcrumbs only (which list a hung card
            // stopped in), no names, markers or page faults.
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    "hang guard on: the card's breadcrumbs name what a hang stopped in (VICTORY_HANG_GUARD=0: off)"
                );
            } else {
                tracing::warn!("hang guard: no device-removed data settings on this system");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            device = Some(victory_shader::emit::host::create_preferred_device()?);
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // Static samplers in the cache's order, before any pipeline has one.
        crate::pipeline::samplers::prime(&device);
        crate::allocwatch::install(windows::core::Interface::as_raw(&device));
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(
                ok = set.is_ok(),
                "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)"
            );
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut o1).cast(),
                size_of_val(&o1) as u32,
            )
            .is_ok()
        {
            let int64_supported = o1.Int64ShaderOps.as_bool();
            tracing::info!(
                min = o1.WaveLaneCountMin,
                max = o1.WaveLaneCountMax,
                int64_supported,
                "host wave lanes"
            );
            HOST_MAX_WAVE.store(o1.WaveLaneCountMax, Ordering::Relaxed);
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            victory_shader::emit::set_host_min_wave(o1.WaveLaneCountMin);
            victory_shader::emit::set_host_int64(int64_supported);
            if !victory_shader::emit::host_int64() {
                tracing::info!(
                    int64_supported,
                    "emulating 64-bit integer shader ops in 32-bit arithmetic (VICTORY_EMULATE_INT64)"
                );
            }
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            let amd = crate::indirect::amd(&device);
            victory_shader::emit::set_host_rdna(
                amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64,
            );
        }
        // Query hardware VRS tier for opt-in Tier-1 VRS (`@vrs_tier1` / `VICTORY_VRS`).
        let mut o6 = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
        if device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS6,
                (&raw mut o6).cast(),
                size_of_val(&o6) as u32,
            )
            .is_ok()
        {
            let tier = o6.VariableShadingRateTier.0 as u8;
            HOST_VRS_TIER.store(tier, Ordering::Relaxed);
            tracing::info!(tier, "host Variable Rate Shading tier");
        }
        let mut opt7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        let mesh_supported = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut opt7).cast(),
                size_of_val(&opt7) as u32,
            )
            .is_ok()
            && device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut model).cast(),
                    size_of_val(&model) as u32,
                )
                .is_ok()
            && opt7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
        let mut opt3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        let barycentrics_supported = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS3,
                (&raw mut opt3).cast(),
                size_of_val(&opt3) as u32,
            )
            .is_ok()
            && opt3.BarycentricsSupported.as_bool();
        victory_shader::emit::set_barycentrics_supported(barycentrics_supported);
        victory_shader::emit::set_emulate_mesh(!mesh_supported);
        tracing::info!(
            min = o1.WaveLaneCountMin,
            max = o1.WaveLaneCountMax,
            wave32_on_wave64 = o1.WaveLaneCountMin >= 64,
            mesh_supported,
            emulate_mesh = !mesh_supported,
            barycentrics_supported,
            conservative_raster_tier = conservative_raster_tier(&device),
            "host GPU feature targets"
        );
        if o1.WaveLaneCountMax == 32 {
            let cache_tag = if !mesh_supported {
                "WAVE32_CS_V4+WAVE32_MS_V2"
            } else {
                "WAVE32_CS_V4"
            };
            tracing::info!(
                cache_tag,
                wave32_ms_emu = !mesh_supported,
                mesh_fast = victory_shader::emit::mesh_fast_on(),
                mesh_full = victory_shader::emit::mesh_full_on(),
                mesh_oob_cull = victory_shader::emit::mesh_oob_cull_on(),
                pascal_bary = victory_shader::emit::pascal_bary_on(),
                pair_meet = victory_shader::emit::pair_meetings(),
                lds_lockstep = victory_shader::emit::lds_lockstep_enabled(),
                exact64 = victory_shader::emit::exact64_default_on(),
                wave_folded = victory_shader::emit::wave_folded_on(),
                single_wave = victory_shader::emit::single_wave_enabled(),
                lds_regions = victory_shader::emit::lds_regions_enabled(),
                local_any = victory_shader::emit::local_any_enabled(),
                wave_retire = std::env::var_os("VICTORY_WAVE_RETIRE").is_none_or(|v| v != "0"),
                wave_wide =
                    std::env::var("VICTORY_WAVE_WIDE").unwrap_or_else(|_| "last".to_owned()),
                "wave32 compute/emulated-mesh lowering active for console wave64 shaders (WaveLaneCountMax=32)"
            );
        }
        if crate::shadow::exact_pool_on() || crate::descriptor::host::skip_unused_twins_on() {
            tracing::info!(
                exact_pool = crate::shadow::exact_pool_on(),
                skip_unused_twins = crate::descriptor::host::skip_unused_twins_on(),
                max_wave = o1.WaveLaneCountMax,
                "NVIDIA / wave32 exact-view pool switches active (VICTORY_EXACT_POOL, VICTORY_SKIP_UNUSED_TWINS)"
            );
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        if let Some(desc) = adapter.as_ref().and_then(|a| a.GetDesc1().ok()) {
            HOST_VENDOR.store(desc.VendorId, Ordering::Relaxed);
            let name = String::from_utf16_lossy(&desc.Description);
            tracing::info!(
                adapter = name.trim_end_matches('\0'),
                vendor = format_args!("{:#06x}", desc.VendorId),
                device = format_args!("{:#06x}", desc.DeviceId),
                vram_mb = desc.DedicatedVideoMemory >> 20,
                "host D3D12 adapter"
            );
        }
        tracing::info!("host D3D12 device ready");
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            mesh_emu: OnceLock::new(),
        })
    }
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| {
            unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0)
        })
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(
            super::list_number("victory host list 158 (debug layer indirect)"),
            Some(158)
        );
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(
                    !VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null()
                );
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(
                super::read_there(at.add(0x300), &mut out),
                0x1_1000 - 0x300 + 0x1_0000
            );
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at =
                VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(
                    VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE),
                    at.cast()
                );
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(
                        VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old),
                        0
                    );
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(
                        VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE),
                        at.cast()
                    );
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 32;

/// Whether indirect clamp & batch buffers stay under AMD's 64 KiB -> 256 KiB
/// committed-buffer cliff (56 KiB = 7 batches) and pool `indirect_args` across
/// lists (`VICTORY_CLAMP_POOL=1`; env-only, default OFF).
fn clamp_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_POOL").is_some_and(|v| v == "1"))
}

fn batches_a_buffer() -> u32 {
    if clamp_pool() { 7 } else { BATCHES }
}

fn clamp_bytes() -> u64 {
    if clamp_pool() {
        use crate::indirect::batch::{JOBS, SLOT};
        u64::from(7 * JOBS * SLOT)
    } else {
        64 << 10
    }
}

/// Pooled indirect-batch UAV buffer in `D3D12_RESOURCE_STATE_COMMON`, shared
/// across all `HostList`s so idle lists never retain duplicate VRAM buffers.
struct BatchBuf(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; buffers enter the pool only after
// their owning list's last GPU submission has completed and transitioned them
// back to COMMON.
unsafe impl Send for BatchBuf {}

static SPARE_BATCH: Mutex<Vec<BatchBuf>> = Mutex::new(Vec::new());
const SPARE_BATCH_MAX: usize = 64;
const SPARE_CLAMP_MAX: usize = 1024;

fn take_batch_buffer(size: u64) -> Option<ID3D12Resource> {
    if let Some(BatchBuf(buf)) = SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        return Some(buf);
    }
    // 256 bytes past the batches: an indexed emulated mesh draw of a
    // record's last argument slot reads 4 bytes past it (`VICTORY_EMU_INDEXED`).
    let made = host()?.uav_buffer(size + 256)?;
    name(&made, || format!("indirect batches {size:#x}"));
    Some(made)
}

fn give_batch_buffers(buffers: Vec<ID3D12Resource>) {
    if buffers.is_empty() {
        return;
    }
    let limit = if clamp_pool() {
        SPARE_CLAMP_MAX
    } else if keep_freed() {
        SPARE_BATCH_MAX
    } else {
        16
    };
    let mut overflow = Vec::new();
    {
        let mut spare = SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner());
        for buf in buffers {
            if spare.len() < limit {
                spare.push(BatchBuf(buf));
            } else {
                overflow.push(buf);
            }
        }
    }
    drop(overflow);
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// The allocator its recording is in: from [`take_allocator`] at its
    /// reset, back to the pool when it is parked ([`HostList::park`]); none
    /// while parked.
    allocator: Mutex<Option<std::sync::Arc<Slot>>>,
    /// The allocator its prelude was last recorded in, given back with the
    /// list's own ([`allocator_pool`]).
    prelude_allocator: Mutex<Option<std::sync::Arc<Slot>>>,
    /// With barriers held and joined (`rec`).
    pub(crate) list: rec::Rec,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]). Its
    /// allocator is `prelude_allocator`, taken when it is recorded.
    prelude: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Bitmask of `MeshEmuBuffers::slots` (or Ping-Pong banks `0..2`) currently
    /// left in `emu_read_state()` on this list; all cleared back to
    /// `UNORDERED_ACCESS` before reuse or on `close()`.
    emu_in_srv: AtomicU16,
    /// Bitmask of `meta_buf` (bit 0) / Ping-Pong `metas[0..2]` (bits 0..2)
    /// currently left in `INDIRECT_ARGUMENT` state; restored to
    /// `UNORDERED_ACCESS` before reuse or on `close()`.
    emu_meta_indirect: std::sync::atomic::AtomicU8,
    /// Current hardware VRS shading rate mirrored on this list (`D3D12_SHADING_RATE.0 as u8`).
    vrs_rate: std::sync::atomic::AtomicU8,
    /// Whether a shader/UAV write occurred since the last global UAV barrier (`VICTORY_PRECISE_BARRIERS`).
    uav_dirty: std::sync::atomic::AtomicBool,
    /// Whether any GPU work (including read-only draws/copies/clears) occurred since the last global UAV barrier.
    work_dirty: std::sync::atomic::AtomicBool,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// Another number each time this list records a write to title memory
    /// (`defer_copy`, `defer`, `place_copy`, or `forget`), excluding texture
    /// state transitions/twins so `@cbv_dedup=1` and `@table_content_dedup=1`
    /// do not falsely invalidate on texture transitions.
    title_epoch: std::sync::atomic::AtomicU64,
    /// Unique identifier for the current recording of this list (bumped on `forget`).
    use_id: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// With `VICTORY_EMU_HISTOGRAM=1`: one-frame GPU readback buffer of
    /// `(clamped_gx: u32, index_count: u32)` for indirect emulated mesh draws.
    #[cfg(feature = "diagnostics")]
    emu_hist: OnceLock<Option<ID3D12Resource>>,
    #[cfg(feature = "diagnostics")]
    emu_hist_compact: Mutex<Vec<bool>>,
    /// With `VICTORY_PIPE_STATS=1` (timing on): the card's pipeline counters
    /// around each noted draw; per query its note, and whether one is open.
    #[cfg(feature = "diagnostics")]
    pstats: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    #[cfg(feature = "diagnostics")]
    pstat_notes: Mutex<(Vec<u32>, bool)>,
}

/// Pipeline statistics queries a list holds (`VICTORY_PIPE_STATS=1`).
#[cfg(feature = "diagnostics")]
const PSTATS: u32 = 4096;

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// What a list's prelude does ([`HostList::prelude_work`]), decided at
/// submission and recorded before the list is sent: into the list's own
/// prelude (allocator, list), the transitions to the copy states, the copies
/// between depth textures and their twins (depth texture, twin, whether into
/// the twin), and the transitions to the states the list starts with.
struct PreludeWork {
    allocator: std::sync::Arc<Slot>,
    list: ID3D12GraphicsCommandList,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    syncs: Vec<(
        std::sync::Arc<crate::resource::HostTexture>,
        std::sync::Arc<crate::resource::Twin>,
        bool,
    )>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

impl PreludeWork {
    /// Records and closes the prelude. Its host list is not executing: a
    /// title list's host side comes back to be recorded only after the flight
    /// that ran it landed ([`crate::list::recycle`]), and this one is sent
    /// after this. The textures are the list's, which holds them until then.
    fn record(self) {
        let PreludeWork {
            allocator,
            list,
            to_copy,
            syncs,
            barriers,
        } = self;
        // SAFETY: as above.
        let recorded = unsafe {
            (|| {
                list.Reset(&allocator.allocator, None)?;
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(&list, &depth.texture, twin, *colour);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })()
        };
        allocator.closed();
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
    }
}

/// Whether the preludes of a submission that the sending thread sends
/// ([`split_send`]) are recorded by that thread, before it sends the lists
/// (`VICTORY_PRELUDE_OFF_LINE=0`: by the submitting thread, as before).
/// What they do is still decided by the submitting thread, in the order of
/// the submissions: the textures' states and the twins' sides.
///
/// Their allocators' and lists' resets, the barriers, the twins' copies and
/// the closes were 6.6 % of the submitting thread's samples in the Series S
/// cell (noop-mc3-prof2), some 2.3 ms a frame, with the sender idle for 20 ms
/// and more.
fn prelude_off_line() -> bool {
    crate::toggled!("VICTORY_PRELUDE_OFF_LINE")
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Whether each submission's preludes are recorded into a single pooled
/// submission-scoped `ID3D12CommandAllocator` (`VICTORY_PRELUDE_BATCH=1`;
/// off by default so `VICTORY_LAZY_PRELUDE`, `VICTORY_PRELUDE_OFF_LINE`, and
/// `VICTORY_ALLOCATOR_POOL` remain unchanged). Also lowers the minimum send
/// buffer allocation from 8 MiB to 512 KiB unless `VICTORY_SEND_MIN_KB` is set.
pub(super) fn prelude_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PRELUDE_BATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!("submission-scoped PreludeBatch pool active (VICTORY_PRELUDE_BATCH=1)");
        }
        on
    })
}

/// Unifies `VICTORY_PRELUDE_BATCH=1` with `VICTORY_PRELUDE_OFF_LINE`: when on
/// (`VICTORY_PRELUDE_OFFLINE_BATCH=1` or live `@prelude_offline_batch=1`,
/// default OFF), batched prelude command lists are planned on the submitting
/// thread in submission order, then recorded/closed on `victory-send` using
/// the pooled `PreludeBatch` allocator.
fn prelude_offline_batch() -> bool {
    crate::live_off!(
        crate::switch::LiveFlag::PreludeOfflineBatch,
        "VICTORY_PRELUDE_OFFLINE_BATCH"
    )
}

/// A list's planned prelude work, computed sequentially in submission order.
struct PreludePlan {
    aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    syncs: Vec<(
        std::sync::Arc<crate::resource::HostTexture>,
        std::sync::Arc<crate::resource::Twin>,
        bool,
    )>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

// SAFETY: `D3D12_RESOURCE_BARRIER` borrows `ID3D12Resource` pointers kept alive
// by `HostList::states`, `syncs`, and `uploads` for the duration of `Host::submit`
// (and until the flight lands and recycles its lists for off-line recording).
unsafe impl Send for PreludePlan {}
unsafe impl Sync for PreludePlan {}

/// A submission-scoped prelude command allocator shared across all prelude
/// command lists of one submission (recorded sequentially so at most one list
/// is open on `allocator` at any instant), recycled after `bury_lag()`
/// submissions complete.
struct PreludeBatch {
    allocator: ID3D12CommandAllocator,
    lists: Vec<ID3D12GraphicsCommandList>,
    kept: Vec<ID3D12Resource>,
}

// SAFETY: D3D12 command allocators and command lists are free-threaded;
// returned batches are gated by `bury_lag()` before reuse.
unsafe impl Send for PreludeBatch {}

const PRELUDE_BATCH_MOST: usize = 48;
static PRELUDE_BATCHES: Mutex<std::collections::VecDeque<(u64, PreludeBatch)>> =
    Mutex::new(std::collections::VecDeque::new());

fn take_prelude_batch() -> Option<PreludeBatch> {
    let safe = FINISHED.load(Ordering::Acquire).saturating_sub(bury_lag());
    let mut spare = PRELUDE_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if spare.front().is_some_and(|(at, _)| *at <= safe) {
        let (_, batch) = spare.pop_front()?;
        return Some(batch);
    }
    None
}

fn give_prelude_batch(at: u64, batch: PreludeBatch) {
    let mut spare = PRELUDE_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if spare.len() < PRELUDE_BATCH_MOST {
        spare.push_back((at, batch));
    } else {
        drop(spare);
        retire(batch);
    }
}

/// Whether host lists share their command allocators (by default;
/// `VICTORY_ALLOCATOR_POOL=0`: each list and prelude keeps its own, as
/// before). On the RX 580 driver every allocator that recorded holds
/// at least about 1 MB of write-combined memory shared with the card, and
/// keeps what it grew to over its resets (measured, scratchpad wctest: 1000
/// lists of 10 copies, one allocator each, 1062 MB; 3000 such lists recorded
/// one after another on 4 allocators, some 250 MB; a released allocator's
/// memory is taken by the next ones made). Every host list and prelude kept
/// its own: 1419 lists and 951 preludes after ten minutes of play (simo35),
/// beside some 3-4 GB of 32 MB write-combined blocks. With the pool lists
/// record one after another into shared allocators ([`Slot`]): a closed
/// list's allocator goes on to the next list without a reset, and is reset
/// once no list recorded in it is held any more.
fn allocator_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // On by default (`VICTORY_ALLOCATOR_POOL=0`: each list its own, as
    // before): same flags, 2.5 min of play, simo45 against simo44: private
    // memory 20.0 -> 16.3 GB, memory shared with the card 7.3 -> 4.3 GB (the
    // system's budget for it on a 16 GB PC is about 7.7 GB). simo45, without
    // the pool, hung like the runs with it: the hangs are older.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALLOCATOR_POOL").is_none_or(|v| v != "0"))
}

/// The most lists recorded into one allocator between its resets
/// (`VICTORY_ALLOCATOR_APPENDS`): an allocator grows by what its lists
/// recorded and keeps that size, so one that is never free long enough to
/// be reset is not given more.
fn allocator_appends() -> u32 {
    static MOST: OnceLock<u32> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_ALLOCATOR_APPENDS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(32)
            .max(1)
    })
}

/// A direct command allocator lists record into, one at a time. Each list
/// recorded in it holds it (an `Arc`) until the list is reset, parked or
/// dropped, all after its submissions ran; with the pool the pool holds it
/// too ([`SLOTS`]), so a count of one means nothing recorded in it is held
/// and it may be reset.
pub(crate) struct Slot {
    allocator: ID3D12CommandAllocator,
    /// A list is recording into it now (from its reset to its close).
    recording: std::sync::atomic::AtomicBool,
    /// Lists recorded into it since its last reset.
    appends: std::sync::atomic::AtomicU32,
    /// The host fence value the card must have passed before a reset, set
    /// when it was first seen free (0: not seen free since taken).
    free_after: std::sync::atomic::AtomicU64,
}

/// The highest host fence value signalled so far ([`signaled`]).
static SIGNALED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The host queue was asked to signal its fence with `value`, after the
/// lists before it.
pub(crate) fn signaled(value: u64) {
    SIGNALED.fetch_max(value, Ordering::Release);
}

impl Slot {
    fn made(device: &ID3D12Device) -> windows::core::Result<Self> {
        ALLOCATOR_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        // SAFETY: plain object creation.
        let allocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
        Ok(Slot {
            allocator,
            recording: std::sync::atomic::AtomicBool::new(true),
            appends: std::sync::atomic::AtomicU32::new(1),
            free_after: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// The list recording into it was closed: the next list may record here.
    fn closed(&self) {
        self.recording.store(false, Ordering::Release);
    }
}

/// Every shared allocator ([`allocator_pool`]).
static SLOTS: Mutex<Vec<std::sync::Arc<Slot>>> = Mutex::new(Vec::new());

/// Allocators made; reset for reuse once free; given to a list after another
/// without a reset.
pub(crate) static ALLOCATOR_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// An allocator to record a new list into, marked as recording: without the
/// pool a new one; with it one no list holds (reset), else one whose last
/// list was closed and that took fewer than [`allocator_appends`] lists,
/// else a new one.
fn take_allocator(device: &ID3D12Device) -> windows::core::Result<std::sync::Arc<Slot>> {
    if !allocator_pool() {
        return Slot::made(device).map(std::sync::Arc::new);
    }
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    // Only the pool holds it: nothing can name it but through the pool (whose
    // lock this is). Its lists were let go after their runs, but as a guard
    // against one let go early it is reset only once the card has passed a
    // fence signalled after it was first seen free (two ahead: one may be
    // between its lists and its signal).
    let done = host().map_or(0, |h| unsafe { h.fence.GetCompletedValue() });
    let ahead = SIGNALED.load(Ordering::Acquire) + 2;
    let mut free = None;
    for slot in slots
        .iter()
        .filter(|s| std::sync::Arc::strong_count(s) == 1)
    {
        match slot.free_after.load(Ordering::Relaxed) {
            0 => slot.free_after.store(ahead, Ordering::Relaxed),
            after if done >= after && free.is_none() => free = Some(slot),
            _ => {}
        }
    }
    if let Some(slot) = free {
        // SAFETY: no list records into it and what was recorded has run.
        if unsafe { slot.allocator.Reset() }.is_ok() {
            slot.recording.store(true, Ordering::Relaxed);
            slot.appends.store(1, Ordering::Relaxed);
            slot.free_after.store(0, Ordering::Relaxed);
            ALLOCATOR_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            return Ok(slot.clone());
        }
    }
    let most = allocator_appends();
    if let Some(slot) = slots
        .iter()
        .find(|s| !s.recording.load(Ordering::Acquire) && s.appends.load(Ordering::Relaxed) < most)
    {
        slot.recording.store(true, Ordering::Relaxed);
        slot.appends.fetch_add(1, Ordering::Relaxed);
        slot.free_after.store(0, Ordering::Relaxed);
        ALLOCATOR_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return Ok(slot.clone());
    }
    let slot = std::sync::Arc::new(Slot::made(device)?);
    slots.push(slot.clone());
    Ok(slot)
}

/// Shared allocators there are, and of them free now (no list holds one).
pub(crate) fn pooled_allocators() -> (usize, usize) {
    let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    (
        slots.len(),
        slots
            .iter()
            .filter(|s| std::sync::Arc::strong_count(s) == 1)
            .count(),
    )
}

pub(crate) fn send_ram_census_stats() -> (usize, u64, u64) {
    send::ram_census_stats()
}

pub(crate) fn panel_forgotten_stats() -> [u64; 2] {
    panel::forgotten_stats()
}

/// Starts a recording in `held`'s allocator: without the pool the list's own,
/// reset (made the first time); with it the one held so far is let go (its
/// recording has run) and another taken. The allocator to reset the list
/// with; the caller closes the list and then [`Slot::closed`].
fn begin_recording(
    device: &ID3D12Device,
    held: &Mutex<Option<std::sync::Arc<Slot>>>,
) -> windows::core::Result<std::sync::Arc<Slot>> {
    let mut held = held.lock().unwrap_or_else(|e| e.into_inner());
    if !allocator_pool()
        && let Some(slot) = held.as_ref()
    {
        // SAFETY: the list's last submission ran; only its list records here.
        unsafe { slot.allocator.Reset() }?;
        return Ok(slot.clone());
    }
    *held = None;
    let slot = crate::prep_parts::rec_wait(crate::prep_parts::Part::RecWaitAlloc, || {
        take_allocator(device)
    })?;
    *held = Some(slot.clone());
    Ok(slot)
}

/// A closed prelude list; its allocator goes to `slot`.
fn make_prelude_list(
    device: &ID3D12Device,
    slot: &Mutex<Option<std::sync::Arc<Slot>>>,
) -> Option<ID3D12GraphicsCommandList> {
    // SAFETY: plain object creation; the allocator records nothing else now
    // (a list's prelude is made and recorded at its submission).
    let made: windows::core::Result<ID3D12GraphicsCommandList> = (|| unsafe {
        let s = begin_recording(device, slot)?;
        let list: windows::core::Result<ID3D12GraphicsCommandList> =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &s.allocator, None);
        let list = list.and_then(|l| l.Close().map(|()| l));
        s.closed();
        list
    })();
    LISTS[1].fetch_add(1, Ordering::Relaxed);
    match made {
        Ok(list) => Some(list),
        Err(e) => {
            tracing::warn!(error = %e, "no host list for a prelude");
            None
        }
    }
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 8192;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States =
    std::collections::HashMap<usize, (u32, u32, std::sync::Arc<crate::resource::HostTexture>)>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics")
            && crate::switch::on("VICTORY_D3D12_DRED")
            && !dred_faults()
            && !dred_light()
    })
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light"))
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics")
            && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" ("))
        .then(|| digits.parse().ok())
        .flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
pub(crate) fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// `VICTORY_EMU_HISTOGRAM=1` (diagnostics): captures ONE steady-state world
/// frame of exact GPU-readback `(clamped_gx, index_count)` for every indirect
/// emulated mesh draw, then turns off so timing frames are unaffected.
#[cfg(feature = "diagnostics")]
fn emu_hist_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_EMU_HISTOGRAM"))
}

#[cfg(feature = "diagnostics")]
static EMU_HIST_STATE: AtomicU32 = AtomicU32::new(0); // 0=idle, 1=capturing, 2=cooldown
#[cfg(feature = "diagnostics")]
static EMU_HIST_COOLDOWN: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "diagnostics")]
static EMU_HIST_WORLD_SECS: AtomicU32 = AtomicU32::new(0);
#[cfg(feature = "diagnostics")]
static EMU_HIST_ACC: Mutex<Vec<(u32, Option<u32>)>> = Mutex::new(Vec::new());

#[cfg(feature = "diagnostics")]
pub(crate) fn emu_hist_capturing() -> bool {
    emu_hist_enabled() && EMU_HIST_STATE.load(Ordering::Relaxed) == 1
}

#[cfg(feature = "diagnostics")]
fn emu_hist_note_draws(draws_per_frame: f64) {
    if !emu_hist_enabled() {
        return;
    }
    if draws_per_frame >= 4000.0 {
        EMU_HIST_WORLD_SECS.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
fn emu_hist_on_present() {
    if !emu_hist_enabled() {
        return;
    }
    let st = EMU_HIST_STATE.load(Ordering::Relaxed);
    if st == 1 {
        EMU_HIST_STATE.store(2, Ordering::Relaxed);
        EMU_HIST_COOLDOWN.store(60, Ordering::Relaxed);
        let samples = std::mem::take(&mut *EMU_HIST_ACC.lock().unwrap_or_else(|e| e.into_inner()));
        if !samples.is_empty() {
            let n = samples.len();
            let mut gx0 = 0usize;
            let mut gx_pos_idx0 = 0usize;
            let mut gx1_2 = 0usize;
            let mut gx3_16 = 0usize;
            let mut gx_gt16 = 0usize;
            let mut compact_n = 0usize;
            let mut idx0_total = 0usize;
            let mut gx_sum = 0u64;
            let mut gx_max = 0u32;
            let mut gxs: Vec<u32> = Vec::with_capacity(n);
            for (gx, idx) in samples {
                gxs.push(gx);
                gx_sum += u64::from(gx);
                gx_max = gx_max.max(gx);
                match gx {
                    0 => gx0 += 1,
                    1..=2 => gx1_2 += 1,
                    3..=16 => gx3_16 += 1,
                    _ => gx_gt16 += 1,
                }
                if let Some(ic) = idx {
                    compact_n += 1;
                    if ic == 0 {
                        idx0_total += 1;
                        if gx > 0 {
                            gx_pos_idx0 += 1;
                        }
                    }
                }
            }
            gxs.sort_unstable();
            let p50 = gxs[n / 2];
            let p90 = gxs[(n * 9) / 10];
            let pct = |k: usize, d: usize| 100.0 * k as f64 / d.max(1) as f64;
            tracing::info!(
                "emu mesh indirect histogram (1 frame, N={n}, compact={compact_n}): \
                 gx==0: {gx0} ({:.1}%), gx>0 & idx==0: {gx_pos_idx0} ({:.1}% of all, {:.1}% of compact), \
                 idx==0 total: {idx0_total} ({:.1}% of compact) | \
                 gx==1..2: {gx1_2} ({:.1}%), gx==3..16: {gx3_16} ({:.1}%), gx>16: {gx_gt16} ({:.1}%) | \
                 gx mean={:.2}, p50={p50}, p90={p90}, max={gx_max}",
                pct(gx0, n),
                pct(gx_pos_idx0, n),
                pct(gx_pos_idx0, compact_n),
                pct(idx0_total, compact_n),
                pct(gx1_2, n),
                pct(gx3_16, n),
                pct(gx_gt16, n),
                gx_sum as f64 / n as f64,
            );
        }
        return;
    }
    if st == 2 {
        let left = EMU_HIST_COOLDOWN.load(Ordering::Relaxed);
        if left > 1 {
            EMU_HIST_COOLDOWN.store(left - 1, Ordering::Relaxed);
        } else {
            EMU_HIST_STATE.store(0, Ordering::Relaxed);
        }
        return;
    }
    // Wait until world has been running at >=4000 draws/frame for at least 5 seconds
    if EMU_HIST_WORLD_SECS.load(Ordering::Relaxed) >= 5 {
        EMU_HIST_ACC
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        EMU_HIST_STATE.store(1, Ordering::Relaxed);
    }
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if crate::ledger::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::ledger::add(&resource, &text);
        return name_known(object, move || text);
    }
    name_known(object, text);
}

/// [`name`] after the ledger.
fn name_known(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if dred_any()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare {
            kept: Vec::new(),
            bytes: 0,
        }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "list scratch".into());
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                let limit = if keep_freed() && !crate::residency::limited_host_ram() {
                    SPARE_KEPT
                } else {
                    SPARE_MOST
                };
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Lets go of the scratch chunks kept idle, when the system is short of
/// memory (`VICTORY_RESIDENCY=1`, [`crate::residency::pressured`]).
fn trim_spare_chunks() {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            return;
        }
        spare.bytes = 0;
        std::mem::take(&mut spare.kept)
    };
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(freed);
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// Whether `Host::card_take` checks `Host::card_ready` instead of locking
/// `CARD_WORK` (`VICTORY_TAKE_UNLOCKED=1` or live `@take_unlocked=1`, default OFF).
/// Ported from VIctory-reloaded `4d3eae21`.
fn take_unlocked() -> bool {
    crate::live_off!(
        crate::switch::LiveFlag::TakeUnlocked,
        "VICTORY_TAKE_UNLOCKED"
    )
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(
    list: &ID3D12GraphicsCommandList,
    span: &crate::shadow::CardSpan,
    size: u32,
    at: u32,
    mode: u32,
) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
}

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| {
                differs
                    .get((r.at + p) as usize)
                    .is_some_and(|&d| torn::flagged(d))
            });
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Memory>,
    /// With [`upq`]: the copy list and buffer what went up came through.
    up: Option<upq::Slot>,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date and uploads it on the
    /// list's prelude when changed: once per submission, whichever lists
    /// sample it, until a `Copy` or `Run` intervenes.
    Texture(crate::texture::PreludeUpload),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Deduplication set for [`HostList::keep`] when `VICTORY_KEEP_DEDUP` /
    /// `@keep_dedup=1` is active (keyed by COM interface pointer).
    kept_seen: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<
        (usize, usize, usize),
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<
        (usize, usize, usize),
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled:
        std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Aliased dynamic CBV slots (`@cbv_dedup=1`): primary `(heap, slot)` ->
    /// additional `(heap, slot)`s sharing the same `Step::Fill` upload bytes so
    /// `card_steps` redirects every alias slot if a GPU flight wrote the source.
    cbv_aliases: std::collections::HashMap<
        (usize, u32),
        Vec<(usize, u32)>,
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// Clears all collections in place (preserving heap capacities across list
    /// resets) when `VICTORY_RESET_REUSE` / `@reset_reuse=1` is active.
    fn clear_reuse(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        self.copies.clear();
        self.uploads.clear();
        self.upload_bytes = 0;
        self.kept.clear();
        self.kept_seen.clear();
        self.bound.clear();
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
        self.cbv_aliases.clear();
        self.textures.clear();
        self.writes.clear();
        self.backs.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
/// Which queue the relay uses to fetch pieces from the card's memory
/// (`VICTORY_RELAY_COPY`):
/// - unset or `0`: the drawing queue (Direct; default, unchanged).
/// - `1`: the card's Copy queue (`D3D12_COMMAND_LIST_TYPE_COPY`).
/// - `2` (or `compute`): an async Compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`),
///   bypassing Direct-queue waits without using the SDMA Copy engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RelayCopyQueue {
    Direct,
    Copy,
    Compute,
}

fn parse_relay_copy_mode(raw: Option<&str>) -> RelayCopyQueue {
    match raw.map(str::trim) {
        Some("1") => RelayCopyQueue::Copy,
        Some("2") | Some("compute") => RelayCopyQueue::Compute,
        _ => RelayCopyQueue::Direct,
    }
}

fn relay_copy_mode() -> RelayCopyQueue {
    static MODE: OnceLock<RelayCopyQueue> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_relay_copy_mode(std::env::var("VICTORY_RELAY_COPY").ok().as_deref());
        if mode == RelayCopyQueue::Compute {
            tracing::info!(
                "relay card readbacks use an async compute queue (VICTORY_RELAY_COPY=2)"
            );
        }
        mode
    })
}

fn relay_copy() -> bool {
    relay_copy_mode() != RelayCopyQueue::Direct
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Waits for landings given up with the line empty ([`relay_wait`]), since
/// the start.
static RELAY_IDLE_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter()
        .position(|f| f.is_some_and(|f| f > completed))
        .unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

#[cfg(test)]
mod relay_tests {
    use super::{RelayCopyQueue, flagged_pieces, landable, parse_relay_copy_mode};

    #[test]
    fn relay_copy_mode_parses_direct_copy_and_compute() {
        assert_eq!(parse_relay_copy_mode(None), RelayCopyQueue::Direct);
        assert_eq!(parse_relay_copy_mode(Some("")), RelayCopyQueue::Direct);
        assert_eq!(parse_relay_copy_mode(Some("0")), RelayCopyQueue::Direct);
        assert_eq!(parse_relay_copy_mode(Some("1")), RelayCopyQueue::Copy);
        assert_eq!(parse_relay_copy_mode(Some("2")), RelayCopyQueue::Compute);
        assert_eq!(parse_relay_copy_mode(Some(" 2 ")), RelayCopyQueue::Compute);
        assert_eq!(
            parse_relay_copy_mode(Some("compute")),
            RelayCopyQueue::Compute
        );
    }

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [
            (a, 3, true),
            (a, 4, false),
            (a, 3, false),
            (b, 3, false),
            (b, 9, true),
        ];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
/// Default in-flight list ceiling (`late_most`) when `VICTORY_FLIGHT_PACE=1`
/// and `VICTORY_LATE_WAIT_LISTS` is unset (from larpxiaohu/victory-xiaohu v2.2 (b4a59d300), GPL-3.0).
const FLIGHT_PACE_LISTS: usize = 512;

/// Whether flight-pipeline pacing fixes are enabled (`VICTORY_FLIGHT_PACE=1`,
/// off by default; from larpxiaohu/victory-xiaohu v2.2 (b4a59d300), GPL-3.0):
/// 1. Raises default `late_most()` from 256 to 512 lists (unless explicitly
///    overridden via `VICTORY_LATE_WAIT_LISTS`) and drops `host.submitted`
///    before waiting in `WHY_MOST`.
/// 2. In `settle_now(WHY_FENCE | WHY_VALUE)` with `relay()` on, snapshots the
///    currently queued/settling item watermark under `host.submitted` + `LINE`,
///    releases `host.submitted` immediately, and waits in `relay_wait` for
///    `landed_items >= want` so blocking fence/value waits never hold
///    `host.submitted` across GPU waits.
fn flight_pace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FLIGHT_PACE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("flight pacing enabled (VICTORY_FLIGHT_PACE=1)");
        }
        on
    })
}

fn resolve_late_most(explicit: Option<usize>, pace: bool) -> usize {
    explicit
        .unwrap_or(if pace { FLIGHT_PACE_LISTS } else { 256 })
        .max(1)
}

fn settle_now_releases_submit_lock(why: usize, relay_on: bool, pace: bool) -> bool {
    pace && relay_on && (why == WHY_FENCE || why == WHY_VALUE)
}

fn settle_snapshot_target(taken: u64, queued: usize) -> u64 {
    taken.saturating_add(queued as u64)
}

fn settle_target_reached(landed_items: u64, want: u64) -> bool {
    landed_items >= want
}

fn late_most() -> usize {
    if let Some(live) = crate::switch::live_late_wait_lists() {
        return live;
    }
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        resolve_late_most(
            std::env::var("VICTORY_LATE_WAIT_LISTS")
                .ok()
                .and_then(|v| v.trim().parse().ok()),
            flight_pace(),
        )
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Shared prelude allocator/lists for this submission (`VICTORY_PRELUDE_BATCH=1`).
    prelude_batch: Option<PreludeBatch>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Published ([`split_send`]): what the thread that sends it does.
    handoff: Option<Box<Handoff>>,
}

/// Whether more of a published submission is left to others than the line's
/// thread (on by default with [`split_send`]; `VICTORY_OFF_LINE=0`: as
/// before; switched by `VICTORY_AB` too): the slots its steps on the card
/// fill ([`card_steps::Slots`]) are written by [`sender`], and host lists
/// are closed when they are reset after running (`crate::list::recycle`),
/// not when one is taken for a title's list (`crate::list::detach`).
///
/// Why: the line's thread was 37 of a 39 ms frame (split-now-tl-3): 1.9 ms
/// of it the slots (11,000 a frame, 7 ms on all threads), 1.1 ms closing 127
/// new host lists a frame, each empty. The sender was idle 30 ms. Frames
/// 1.7 ms shorter (split-now-off2-1..3).
///
/// The slots, published: the sender writes them after the submission's
/// heaps' records and before its lists go to the queue, in the order
/// submissions were published, as the slots that wait for textures.
/// - Nothing of the preparing reads host heap slots (what a draw reads
///   through a table it made itself, when recorded), so the next
///   submission's preparing does not wait for them.
/// - Records the title copied before the submission are made first, and
///   the slot after them, as the card's fill comes after them on the
///   console. (Before, the line's thread wrote the slot first and the
///   records' round after it.) In the cell, no slot such a step fills had
///   its title record changed at all (`VICTORY_SLOT_ORDER_COUNT=1`,
///   split-now-cnt-1): the order changed nothing there.
/// - The title writes such a slot again only once the submission ran (its
///   fence), so no later record of its is written over.
/// - A slot two submissions fill is written in their order: both by the
///   sender, or the later one by the line's thread once every published
///   one was sent ([`wait_sent`]).
///
/// The lists: a list taken for a title's list is closed (its next call is a
/// reset). Reset and closed when it is given back, it is taken closed; one
/// taken open (new, or given back with this off) is closed as before, and
/// one taken closed to record into is reset again.
pub(crate) fn off_line() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_OFF_LINE") {
        return on && split_send();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OFF_LINE").is_none_or(|v| v != "0"))
        && split_send()
}

/// Whether a submission's preparing and its sending are done by two threads
/// in a row (on by default; `VICTORY_SUBMIT_SPLIT=0`: one thread does both,
/// as before): the line's thread prepares the next submission while
/// [`sender`] sends this one. Only with the relay's second stage, its
/// fetches on the copy queue and the sends taken at preparing
/// (`relay_exact`, `relay_copy`, `send::own`).
///
/// One thread did both, 45 of a 47 ms frame (timeline split-tl-1), some 7 ms
/// of it after the submission was prepared: the lists that send to copies
/// in the card's memory and the compare, the wait for the heaps' records,
/// the slots that wait for textures, the lists' sending. Nothing of the next
/// submission's preparing needs those.
///
/// The line's thread prepares as before, takes what goes up to copies in the
/// card's memory (`card_take`, numbered in the queue's order) and puts the
/// placed copies' bytes into their references. Then it *publishes* the
/// submission under the submission lock: its fence value, and its flight,
/// bottom-of-pipe writes and declared ranges in [`LINE`]; the rest goes to
/// [`SENDS`]. The sender takes them in that order, records what was taken
/// (`card_record`), gives the flight its compare plan, waits for the heaps'
/// records, sends the lists and signals the fence value.
///
/// What the next submission's preparing may assume of a published one:
/// - It is in the air. Whatever asks what flights write (the line's ranges,
///   the copies done on the card, bottom-of-pipe writes, `writes_pending`)
///   sees it, so the next one waits for it to land where it would have, or
///   has the card read behind it. Such a wait ends: the relay lands it once
///   the card reached its fence, and the sender needs nothing the waiter
///   holds (below).
/// - Its CPU work is done: title memory its steps wrote, its declared ranges
///   and snapshots, its bytes for copies in the card's memory (taken, so the
///   next one's refreshes of those CPU sides do not reach it), its placed
///   copies' references.
/// - Not done: nothing of it is on the queue, its compare plan is not made
///   (only [`Host::relay_land`] reads it, once the card ran it), its slots
///   that wait for textures are not made, nor (with [`off_line`]) the slots
///   its steps on the card fill.
///
/// Order: no submission of ours goes to the queue ahead of a published one.
/// Every other one (waited for, the present's copy) first waits, under the
/// submission lock, until every one published was sent ([`wait_sent`]), and
/// gets a higher fence value. The relay's fetches go to the copy queue and
/// know their order from their plans' numbers, not from the drawing queue.
///
/// Locks: the sender never takes the submission lock nor waits for the
/// line's thread, only for landings of flights it sent (`card_results_low`)
/// and for the heaps' records' thread. So a holder of the submission lock
/// may wait for published flights to land (a title's thread at a blocking
/// fence wait, a submission that is waited for, the line's thread).
///
/// A published submission is sent or the host fails: the sender alone takes
/// from [`SENDS`] and does every one; a failed send or signal, a lost card or
/// a panic on it is [`fail`], as on the one thread before.
fn split_send() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`); a
    // submission sent here first waits for those published.
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SUBMIT_SPLIT") {
        return on && relay_exact() && relay_copy() && send::own();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SUBMIT_SPLIT").is_none_or(|v| v != "0")
            && relay_exact()
            && relay_copy()
            && send::own()
    })
}

/// What [`Host::submit`] took for copies in the card's memory, for
/// [`Host::card_record`].
struct CardTake {
    declared: Vec<Declared>,
    looked: Vec<crate::picked::Range>,
    sent_as: u64,
    dirty: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    /// For each of `dirty`, its masks ([`crate::masked`]).
    masked: Vec<Vec<crate::masked::Masked>>,
    whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    own: Option<send::Own>,
}

/// A published submission ([`split_send`]), for [`sender`].
struct Handoff {
    /// Its number among the submissions started, and its fence value.
    number: u64,
    fence: u64,
    lists: Vec<Option<ID3D12CommandList>>,
    /// Where each run's lists begin in `lists`, and the runs at which
    /// another part begins.
    firsts: Vec<usize>,
    parts: Vec<usize>,
    take: Option<CardTake>,
    flown: bool,
    heaps: crate::descriptor::SyncedHeaps,
    /// The slots its steps on the card fill ([`off_line`]).
    slots: Option<card_steps::Slots>,
    /// Its lists' preludes, recorded by the sender ([`prelude_off_line`]).
    preludes: Vec<PreludeWork>,
    /// Batched prelude plans to record on the sender into a pooled
    /// `PreludeBatch` ([`prelude_offline_batch`]): `(slot_in_lists, plan, uploads)`.
    prelude_batch_work: Vec<(usize, PreludePlan, Vec<crate::texture::PreludeUpload>)>,
    /// The swap chain the sender presents behind it ([`present_off_line`]).
    present: Option<IDXGISwapChain3>,
}

// SAFETY: D3D12 objects are free-threaded; a handoff is touched by the
// thread that publishes it and then by the sender alone.
unsafe impl Send for Handoff {}

/// With [`split_send`]: the submissions published and not taken by [`sender`]
/// yet, oldest first; how many were published, and how many sent.
static SENDS: Mutex<(std::collections::VecDeque<Box<Handoff>>, u64, u64)> =
    Mutex::new((std::collections::VecDeque::new(), 0, 0));
static SENDS_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// The fence value of the last submission [`sender`] sent.
static SENT_FENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the last frame-rate line, of [`sender`]: submissions sent,
/// microseconds it worked, of them waiting for landings; microseconds other
/// submissions waited for it ([`wait_sent`]).
static SEND_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A submission is published ([`split_send`]): the sender sends it.
fn publish(handoff: Box<Handoff>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-send".into()).spawn(sender) {
            fail(format_args!("no thread to send prepared submissions (VICTORY_SUBMIT_SPLIT): {e}"));
        }
        tracing::info!("submissions are sent by a thread of their own, the next one prepared meanwhile (VICTORY_SUBMIT_SPLIT=0: not)");
    });
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    sends.0.push_back(handoff);
    sends.1 += 1;
    drop(sends);
    SENDS_MOVED.notify_all();
}

/// Waits until [`sender`] has sent every submission published so far.
fn wait_sent() {
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    if sends.1 == sends.2 {
        return;
    }
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for published submissions to be sent");
    while sends.1 != sends.2 {
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
    SEND_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Whether the present's copy into the back buffer is published, and
/// [`sender`] makes the swap chain's Present behind it (on by default with
/// [`split_send`] and presents sent ahead, [`late_free_present`];
/// `VICTORY_PRESENT_OFF_LINE=0`: the present's thread sends the copy and
/// presents, as before).
///
/// Why: a submission that thread sends itself goes behind every one
/// published, so it waited for the sender ([`wait_sent`]): at the present,
/// 0.9 times and 1.42 ms a frame in the Series S cell (noop-mc3-tl), the
/// only such wait there; 1.0 to 1.35 ms with the preludes recorded by the
/// sender (noop-prel-ab1, noop-prel-ab2).
///
/// Who presents: the sender, behind the copy's lists and the signal of its
/// fence value, so the Present is behind the copy on the queue as before.
/// - The swap chain is called by one thread at a time. The sender calls
///   only Present. Every other call (`GetCurrentBackBufferIndex`,
///   `GetBuffer`, `ResizeBuffers`; the overlay and the panel make none, and
///   a window resized by the title keeps its buffers) is made under the
///   presenter's lock by a thread that first waited until every present
///   published was made ([`wait_presented`]).
/// - The back buffer a copy is recorded into is the current one, which
///   moves at a Present: that same wait.
/// - At most one present is published and not made: the next one waits for
///   it. That and the Present itself, which blocks the sender at DXGI's
///   frame latency as it blocked the present's thread, hold that thread
///   back: it runs ahead at most one present past where the Present held it
///   before. The flights in the air are held to [`late_most`] as before.
/// - The window: the title's, made and pumped by the title's thread that
///   called `CreateWindowExW` (victory-hle's `lifecycle`), or ours, made and
///   pumped by "victory-window", which waits for nothing. The swap chain is
///   windowed (DXGI's Alt+Enter off; full screen is the title's window
///   restyled by its own thread), so a Present makes no mode change. The
///   title's threads waited for the present's thread at presents and for
///   the sender at fences of published flights before this as well.
fn present_off_line() -> bool {
    crate::toggled!("VICTORY_PRESENT_OFF_LINE") && split_send()
}

/// Presents [`sender`] made ([`present_off_line`]).
static PRESENTS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Waits until [`sender`] has made `n` presents ([`present_off_line`]).
fn wait_presented(n: u64) {
    if PRESENTS_MADE.load(Ordering::Acquire) >= n {
        return;
    }
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for the last present to be made");
    // The sender counts a present before it counts its submission sent,
    // which it does under this lock.
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    while PRESENTS_MADE.load(Ordering::Acquire) < n {
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
    SEND_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// The thread that sends published submissions ([`split_send`]), in order.
fn sender() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    crate::cores::keep_on_fast_cores("victory-send");
    // It does work the line of the title's submissions waits for.
    crate::queue::no_drain_here();
    let Some(host) = host() else {
        return;
    };
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let handoff = {
                let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(handoff) = sends.0.pop_front() {
                        break handoff;
                    }
                    sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
                }
            };
            host.send_published(*handoff);
            SENDS.lock().unwrap_or_else(|e| e.into_inner()).2 += 1;
            SENDS_MOVED.notify_all();
        }
    }));
    if ended.is_err() {
        // Nothing published would ever be sent, nor land.
        fail(format_args!(
            "the thread that sends prepared submissions panicked (VICTORY_SUBMIT_SPLIT)"
        ));
    }
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    prelude_batch: Option<PreludeBatch>,
    texture_back_ranges: Vec<(usize, usize)>,
}

/// One thing in the line of what waits for the card, in order.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
    /// With [`relay`]: items ever drained from `line` by the relay thread, and
    /// items whose landing is complete (`VICTORY_FLIGHT_PACE=1`,
    /// from larpxiaohu/victory-xiaohu v2.2 (b4a59d300), GPL-3.0).
    taken: u64,
    landed_items: u64,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
    taken: 0,
    landed_items: 0,
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    ranges.dedup_by(|next, previous| {
        if next.0 <= previous.1 {
            previous.1 = previous.1.max(next.1);
            return true;
        }
        false
    });
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    blocked_by(&written, runs, true)
        .or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`), or only for the second reason below (`=2`); off
/// by default.
///
/// Measured (`=2` against off, A/B by 10 s): with the title's threads
/// submitting (run fills-ab3, standing) mean 88.8 ms a frame against 100.5;
/// with submissions on our thread (`VICTORY_THIN=1`, run fills-ab4, walking)
/// 60-71 against 64-65: about one submission a frame then waits 8-15 ms for
/// landings, "what a copy at its place writes" ([`place::read_by`]), which
/// with the fills blocked the card's steps took instead.
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static MODE: OnceLock<u32> = OnceLock::new();
    let mode = *MODE.get_or_init(
        || match std::env::var("VICTORY_FILL_TITLE").ok().as_deref() {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        },
    );
    #[cfg(feature = "diagnostics")]
    let mode = crate::ab::pick("VICTORY_FILL_TITLE").map_or(mode, |on| if on { 2 } else { 0 });
    if mode == 0 || len > SMALL || place::left_lately(src, len) {
        return false;
    }
    !crate::watch::landed_lately(src, len, 600)
        || mode == 1 && crate::watch::written_since_taken(src, len)
}

/// Whether a small placed copy (<= 64 KiB) into bytes that flights in the air
/// may write is taken for the title's own (`VICTORY_PLACED_TITLE=1` or live
/// `@placed_title=1`, default OFF): title memory takes it at submission so
/// CPU fills reading its destination do not stall waiting for every flight.
/// `VICTORY_PLACED_UNDECLARED=0` disables the undeclared-destination shortcut.
fn placed_is_titles(dst: usize, len: usize, declared: bool) -> bool {
    crate::live_off!(crate::switch::LiveFlag::PlacedTitle, "VICTORY_PLACED_TITLE")
        && placed_is_titles_rule(
            len,
            declared,
            || crate::toggled!("VICTORY_PLACED_UNDECLARED"),
            || crate::watch::landed_lately(dst, len, 600),
        )
}

/// Destination rule of [`placed_is_titles`], evaluating predicates lazily.
fn placed_is_titles_rule(
    len: usize,
    declared: bool,
    undeclared: impl FnOnce() -> bool,
    landed_lately: impl FnOnce() -> bool,
) -> bool {
    const SMALL: usize = 64 << 10;
    len <= SMALL && ((!declared && undeclared()) || !landed_lately())
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> =
    Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> =
    Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(
                    String::new,
                    |p| {
                        p.stages
                            .iter()
                            .map(|s| s.shader.hash.to_string())
                            .collect::<Vec<_>>()
                            .join("+")
                    },
                ),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = (
            "title memory changed under shader writes",
            crate::shadow::stale_why(),
            0,
            start as usize,
            len as usize,
        );
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (
            (
                "a host copy of what a copy done on the card wrote",
                refused,
                0,
                0,
                0,
            ),
            0,
        ),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_RUN => "a step of ours",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry(key)
        .or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    let wide = WIDE_WRITES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> = passes
            .into_iter()
            .take(5)
            .map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames))
            .collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len) && !fill_is_titles(src, len)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
/// View-memory refresh ranges in `runs` for [`crate::watch::guard_ahead`]
/// (`VICTORY_GUARD_BATCH` / `@guard_batch=1`).
fn guarded_refreshes(runs: &[&HostList]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, at, len) = step
                && shadow.guarded_copy()
                && out.last() != Some(&(*at, *at + *len))
            {
                out.push((*at, *at + *len));
            }
        }
    }
    out
}

fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    // Whether a copy at its place waits for flights if a step reads it.
    let mut placed = false;
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if read_blocked(written, src, len) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(upload) => {
                    let (at, len) = upload.staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => return Some(WHY_RUN),
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed = true,
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) => {}
            }
        }
    }
    if placed && place::read_by(runs, written) {
        #[cfg(feature = "diagnostics")]
        if count {
            blame("what a copy at its place writes", &[], 0, 0);
        }
        Some(WHY_READ)
    } else {
        None
    }
}

/// Since the last frame-rate line, ns of [`stale_under_flights`] looking
/// through the lists' refreshes for copies shaders may be writing.
static UNDER_SCAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(
    runs: &[&HostList],
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    let scanning = std::time::Instant::now();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step {
                let place = places
                    .entry(Arc::as_ptr(shadow) as usize)
                    .or_insert_with(|| {
                        shadow.writes_pending().then(|| {
                            spans.push((shadow.clone(), *address, *address + *len));
                            spans.len() - 1
                        })
                    });
                if let Some(i) = *place {
                    let s = &mut spans[i];
                    (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len));
                }
            }
        }
    }
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        UNDER_SCAN.fetch_add(scanning.elapsed().as_nanos() as u64, Ordering::Relaxed);
        spans.retain(|(shadow, from, to)| {
            shadow.merge_under_writes(*from, *to - *from, &mut runs_left)
        });
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is upstream's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() {
        joins_asked()
    } else {
        (1, 1)
    }
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    };
    let (parts, lists) = *MOST.get_or_init(|| {
        (
            of("VICTORY_JOIN_PARTS").unwrap_or(1).max(1),
            of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1),
        )
    });
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    if parts == 1
        && crate::live_off!(
            crate::switch::LiveFlag::SubmitCoalesce,
            "VICTORY_SUBMIT_COALESCE"
        )
    {
        return (8, lists);
    }
    (parts, lists)
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    // (Their steps whole first: `@coming_at_submit=1`.)
    for list in next {
        list.coming_for_submit();
    }
    if next.iter().any(|l| {
        l.deferred()
            .copies
            .iter()
            .any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))
    }) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead)
        .into_iter()
        .flat_map(|(_, ranges)| ranges)
        .collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(
            deferred
                .writes
                .iter()
                .map(|&(at, _, bytes)| (at, at + bytes)),
        );
        written.extend(
            deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| {
                (at, at + rows.saturating_sub(1) * pitch + row)
            }),
        );
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred
        .writes
        .iter()
        .rev()
        .find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// Whether exact per-fence / per-value waits are active (`@exact_fence_wait=1`
/// or `VICTORY_EXACT_FENCE_WAIT=1`, default OFF; credit Wyrchik).
///
/// When ON (with `relay()`), blocking fence waits (`SetEventOnCompletion(v, NULL)`),
/// memory-value waits (`late_met`), and `VICTORY_BVH_SIZES_WAIT=1` waits wake as
/// soon as the target fence/value/submission lands instead of draining all newer
/// unrelated GPU flights behind `host.submitted.lock()`.
#[inline(always)]
pub(crate) fn exact_fence_wait_on() -> bool {
    crate::live_off!(
        crate::switch::LiveFlag::ExactFenceWait,
        "VICTORY_EXACT_FENCE_WAIT"
    )
}

/// Exact wait counters since the last frame-rate line:
/// `[0]` fence early wakeups, `[1]` value early wakeups, `[2]` newer flights skipped.
static EXACT_WAIT_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether any in-flight landing or queued item in `line` may write `[addr, end)`.
fn line_may_write(line: &Line, addr: usize, end: usize) -> bool {
    if touches(&line.written, addr, end) {
        return true;
    }
    line.in_hand
        .iter()
        .map(|&(at, _, n)| (at, n))
        .chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, _, n) => Some((*at, *n)),
            _ => None,
        }))
        .any(|(at, n)| at < end && addr < at.saturating_add(n))
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    if exact_fence_wait_on() && late() && relay() {
        let (addr, bytes) = wait.place();
        let end = addr.saturating_add(bytes);
        let early = std::cell::Cell::new(false);
        let skipped = std::cell::Cell::new(0usize);
        relay_wait(WHY_VALUE, |line| {
            let drained = line.line.is_empty() && !line.settling;
            if drained {
                return true;
            }
            if wait.met() || !line_may_write(line, addr, end) {
                let rem = line
                    .line
                    .iter()
                    .filter(|l| matches!(l, Late::Run(_)))
                    .count();
                if rem > 0 || line.settling {
                    early.set(true);
                    skipped.set(rem);
                }
                return true;
            }
            false
        });
        if early.get() {
            EXACT_WAIT_STATS[1].fetch_add(1, Ordering::Relaxed);
            EXACT_WAIT_STATS[2].fetch_add(skipped.get() as u64, Ordering::Relaxed);
        }
        return wait.met();
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line
            .in_hand
            .iter()
            .map(|(at, what, n)| (at, what, n))
            .chain(line.line.iter().filter_map(|item| match item {
                Late::Write(at, what, n) => Some((at, what, n)),
                _ => None,
            }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    // `VICTORY_FLIGHT_PACE=1` (from larpxiaohu/victory-xiaohu v2.2 (b4a59d300), GPL-3.0):
    // snapshot queued/settling item watermark and release `host.submitted` before waiting.
    if settle_now_releases_submit_lock(why, relay(), flight_pace()) {
        let want = {
            let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let l = line();
            settle_snapshot_target(l.taken, l.line.len())
        };
        relay_wait(why, |l| settle_target_reached(l.landed_items, want));
        return;
    }
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
#[allow(dead_code)]
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Waits for `fence` to reach `value` (blocking `SetEventOnCompletion(value, NULL)`).
/// With `@exact_fence_wait=1` and `relay()`, wakes as soon as `fence >= value`
/// without holding `host.submitted` or draining newer unrelated GPU flights.
pub(crate) fn settle_for_fence_value(fence: crate::object::This, value: u64) {
    if exact_fence_wait_on() && late() && relay() {
        let early = std::cell::Cell::new(false);
        let skipped = std::cell::Cell::new(0usize);
        relay_wait(WHY_FENCE, |line| {
            let drained = line.line.is_empty() && !line.settling;
            if drained {
                return true;
            }
            if crate::fence::completed(fence) >= value {
                let rem = line
                    .line
                    .iter()
                    .filter(|l| matches!(l, Late::Run(_)))
                    .count();
                if rem > 0 || line.settling {
                    early.set(true);
                    skipped.set(rem);
                }
                return true;
            }
            false
        });
        if early.get() {
            EXACT_WAIT_STATS[0].fetch_add(1, Ordering::Relaxed);
            EXACT_WAIT_STATS[2].fetch_add(skipped.get() as u64, Ordering::Relaxed);
        }
        return;
    }
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        line.landed.drain(..n).collect()
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        // SAFETY: our fence and event.
        unsafe {
            if host.fence.SetEventOnCompletion(target, event).is_ok() {
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                WaitForSingleObject(event, INFINITE);
            }
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    while !done(&line) {
        // Nothing left to land: no landing would wake this again (a range
        // still pending that no flight in the line holds). The caller
        // falls back to its own settle.
        if line.line.is_empty() && !line.settling {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            RELAY_IDLE_WAITS.fetch_add(1, Ordering::Relaxed);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    why,
                    "a wait for landings found the line empty and its wait not met; given up (counted in idle waits)"
                );
            }
            break;
        }
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::keep_on_fast_cores("victory-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!(
            "no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"
        ));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or(0));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.taken += n as u64;
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err(target) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                let waited = unsafe {
                    host.fence.SetEventOnCompletion(target, event).map(|()| {
                        WaitForSingleObject(event, INFINITE);
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        // Write-combined title memory (`crate::wc`): counted, and left out if
        // asked.
        let base = shadow.span().0 as usize;
        spans.retain(|&(from, to)| {
            let wc = crate::wc::overlap(base + from, to - from);
            crate::wc::count(crate::wc::SCAN, (to - from) as u64);
            crate::wc::count(crate::wc::SCAN_WC, wc as u64);
            if crate::wc::skip_on() && wc == to - from && wc > 0 {
                crate::wc::count(crate::wc::SKIPPED_SCAN, wc as u64);
                return false;
            }
            true
        });
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(
            spans
                .into_iter()
                .map(|(from, to)| (shadow.clone(), from, to)),
        );
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::BackScanUs,
            scanning.elapsed().as_micros() as u64,
        );
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> = found
                .iter()
                .enumerate()
                .flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n)))
                .collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order
                .iter()
                .map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2))
                .collect();
            let jobs = land::jobs(&cut);
            let put: Vec<std::sync::atomic::AtomicU64> =
                self.work.iter().map(|_| Default::default()).collect();
            if land::coalesce_on() {
                if !jobs.is_empty() {
                    let mut unique: Vec<(usize, &crate::shadow::Shadow, usize, usize)> = Vec::new();
                    for &(i, at, n) in &pieces {
                        let s = self.work[i].0.as_ref();
                        let ptr = std::sync::Arc::as_ptr(&self.work[i].0) as usize;
                        let end = at.saturating_add(n);
                        if let Some(entry) = unique.iter_mut().find(|e| e.0 == ptr) {
                            entry.2 = entry.2.min(at);
                            entry.3 = entry.3.max(end);
                        } else {
                            unique.push((ptr, s, at, end));
                        }
                    }
                    unique.sort_unstable_by_key(|&(ptr, ..)| ptr);
                    let prepared: Vec<(usize, Option<crate::shadow::BackLanding<'_>>)> = unique
                        .into_iter()
                        .map(|(ptr, s, lo, hi)| {
                            (ptr, crate::shadow::BackLanding::prepare(s, lo, hi))
                        })
                        .collect();
                    land::each(jobs.len(), &|j| {
                        let working = std::time::Instant::now();
                        thread_local! {
                            static BATCH: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
                        }
                        land::Notes::with_reused(|notes| {
                            BATCH.with(|cell| {
                                let mut batch = cell.borrow_mut();
                                for run in order[jobs[j].clone()]
                                    .chunk_by(|&a, &b| pieces[a].0 == pieces[b].0)
                                {
                                    let i = pieces[run[0]].0;
                                    let ptr = std::sync::Arc::as_ptr(&self.work[i].0) as usize;
                                    let Ok(pos) = prepared.binary_search_by_key(&ptr, |&(p, _)| p)
                                    else {
                                        continue;
                                    };
                                    let Some(landing) = prepared[pos].1.as_ref() else {
                                        continue;
                                    };
                                    batch.clear();
                                    batch.extend(run.iter().map(|&p| (pieces[p].1, pieces[p].2)));
                                    put[i].fetch_add(
                                        landing.land_pieces(&batch, notes),
                                        Ordering::Relaxed,
                                    );
                                }
                                batch.clear();
                            });
                            notes.flush();
                        });
                        land::spent(land::stat::BACK_ALL, working);
                    });
                    drop(prepared);
                }
            } else {
                land::each(jobs.len(), &|j| {
                    let working = std::time::Instant::now();
                    let mut notes = land::Notes::default();
                    for &p in &order[jobs[j].clone()] {
                        let (i, at, n) = pieces[p];
                        put[i].fetch_add(
                            self.work[i].0.land_back(at, n, &mut notes),
                            Ordering::Relaxed,
                        );
                    }
                    notes.flush();
                    land::spent(land::stat::BACK_ALL, working);
                });
            }
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let sends: Vec<f64> = SEND_STATS
        .iter()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    if sends[0] > 0.0 || split_send() {
        tracing::info!(
            "the thread that sends prepared submissions, per frame (VICTORY_SUBMIT_SPLIT): {:.1} sent, it worked {:.1} ms, \
             {:.1} of them waiting for landings; other submissions waited {:.1} ms for it",
            sends[0],
            sends[1] / 1000.0,
            sends[2] / 1000.0,
            sends[3] / 1000.0
        );
    }
    let s: Vec<f64> = LATE_STATS
        .iter()
        .map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED
            .iter()
            .map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames)
            .collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS
            .iter()
            .map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames)
            .collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if exact_fence_wait_on() {
            let ef = EXACT_WAIT_STATS[0].swap(0, Ordering::Relaxed);
            let ev = EXACT_WAIT_STATS[1].swap(0, Ordering::Relaxed);
            let skipped = EXACT_WAIT_STATS[2].swap(0, Ordering::Relaxed);
            if ef > 0 || ev > 0 {
                tracing::info!(
                    "exact_fence_wait (@exact_fence_wait=1): {ef} fence + {ev} value early wakeups ({skipped} newer flights skipped)"
                );
            }
        }
        let idle = RELAY_IDLE_WAITS.load(Ordering::Relaxed);
        if idle > 0 {
            tracing::info!(
                "waits for landings given up with nothing left to land: {idle} since the start"
            );
        }
        if send::own() {
            let t: Vec<f64> = send::STATS
                .iter()
                .map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames)
                .collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters, {:.0} \
                 masked pages with {:.0} words; {:.2} ms taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[4],
                t[5],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS
            .iter()
            .map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames)
            .collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    crate::land::coalesce_line(frames);
    crate::copy_census::log(frames);
    crate::ram_census::log(frames);
    crate::texture::fill_ahead_line(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS
            .iter()
            .map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames)
            .collect();
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out              of what shaders wrote; {:.2} copies into textures out of what shaders wrote",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
        );
    }
    card_steps::log(frames);
    crate::port::log(frames);
    crate::port_cbv::log(frames);
    crate::watch::port_guard_line(frames);
    if crate::watch::guard_batch() {
        let n = crate::watch::guard_ahead_counts(frames);
        tracing::info!(
            "view memory guarded ahead per frame (VICTORY_GUARD_BATCH): {:.1} batches, {:.1} ranges, {:.1} blocks written, {:.2} ms",
            n[0],
            n[1],
            n[2],
            n[3] / 1e6,
        );
    }
    crate::port_journal::line(frames);
    crate::picked::log(frames);
    crate::recomp_mem::log_five_seconds(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    if late_exact() {
        let [pages, runs, bytes, masked, words] =
            crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB; {masked:.0} masks of 4 KiB with {words:.0} words (VICTORY_UNDER_MASKS={})",
            bytes / (1 << 20) as f64,
            u8::from(crate::masked::on())
        );
        let u = crate::shadow::under_stats().map(|n| n as f64 / frames);
        let ms = |i: usize| u[i] / 1e6;
        tracing::info!(
            "of those, ms a frame: {:.2} finding copies in the lists' refreshes, {:.0} calls: {:.2} asking what was written, {:.2} finding the pages, {:.2} waiting for the locks, {:.2} comparing pages (threads together: {:.2} reading title memory, {:.2} comparing and putting in), {:.2} noting the runs; {:.0} stale pages",
            UNDER_SCAN.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames,
            u[9],
            ms(0),
            ms(1),
            ms(2),
            ms(3),
            ms(5),
            ms(6),
            ms(4),
            u[8],
        );
    }
}

pub(crate) mod aside;
pub(crate) mod awake;
mod card_steps;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) mod indirects;
mod panel;
mod place;
pub(crate) mod rec;
mod send;
mod upq;
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
#[cfg(feature = "diagnostics")]
mod stamps;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod upcheck;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(
            &mut ranges,
            [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)],
        );
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s)
            || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    // Where each copy is in it, and the ranges seen: dispatches declare the
    // same ranges thousands of times a frame.
    let mut places: ByCopy<usize> = ByCopy::default();
    let mut seen = std::collections::HashSet::<
        (usize, usize, usize),
        std::hash::BuildHasherDefault<AddressHash>,
    >::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if !seen.insert((key, *address, *len)) {
                    continue;
                }
                let i = *places.entry(key).or_insert_with(|| {
                    back.push((shadow.clone(), Vec::new()));
                    back.len() - 1
                });
                back[i].1.push((*address, *address + *len));
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2")
    })
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    let deferred = list.deferred();
    if !deferred.texture_backs.is_empty() {
        if crate::texback::parallel() {
            let refs: Vec<&crate::texback::Back> = deferred.texture_backs.iter().collect();
            crate::texback::land_batch(&refs);
        } else {
            for back in &deferred.texture_backs {
                crate::texback::land(back);
            }
        }
    }
    read_backs_non_texture(&deferred);
}

/// Runs read-backs across all lists of a completed flight, batching texture
/// readbacks across `crate::texback::land_batch` when `VICTORY_TEXBACK_PARALLEL=1`.
fn read_backs_flight(lists: &[crate::list::Detached], order: &[usize]) {
    if !crate::texback::parallel() || order.len() <= 1 {
        for &i in order {
            read_backs(lists[i].host());
        }
        return;
    }
    let guards: Vec<_> = order.iter().map(|&i| lists[i].host().deferred()).collect();
    let mut tex_refs: Vec<&crate::texback::Back> = Vec::new();
    for g in &guards {
        read_backs_non_texture(g);
        tex_refs.extend(g.texture_backs.iter());
    }
    if !tex_refs.is_empty() {
        crate::texback::land_batch(&tex_refs);
    }
}

fn read_backs_non_texture(deferred: &Deferred) {
    for (buffer, at, [row, rows, pitch]) in &deferred.backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(
                        from.add(line * row.next_multiple_of(256)),
                        (*at as *mut u8).add(line * pitch),
                        *row,
                    );
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(
                        from,
                        values.as_mut_ptr().cast::<u8>(),
                        *row & !3,
                    );
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(
                spans
                    .into_iter()
                    .map(|(from, to)| (shadow.clone(), from, to)),
            );
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::BackScanUs,
            scanning.elapsed().as_micros() as u64,
        );
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Allocates device-local scratch buffers for software mesh emulation on first use.
    pub(crate) fn mesh_emu_buffers(&self) -> Option<&MeshEmuBuffers> {
        const META_SIZE: u64 = 256;
        self.mesh_emu
            .get_or_init(|| {
                let slot_count = mesh_batch_slots();
                let out_size: u64 = mesh_slot_bytes(slot_count);
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                let make = |bytes: u64, label: &str| -> windows::core::Result<ID3D12Resource> {
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    };
                    let mut res: Option<ID3D12Resource> = None;
                    // SAFETY: valid D3D12 DEFAULT-heap buffer description and output pointer.
                    unsafe {
                        self.device.CreateCommittedResource(
                            &heap,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            None,
                            &mut res,
                        )?;
                    }
                    let res = res.ok_or_else(windows::core::Error::empty)?;
                    name(&res, || label.to_owned());
                    Ok(res)
                };
                let make_meta_init = |bytes: u64, slot_n: usize| -> windows::core::Result<ID3D12Resource> {
                    let up_heap = D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    };
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_NONE,
                        ..Default::default()
                    };
                    let mut res: Option<ID3D12Resource> = None;
                    // SAFETY: valid UPLOAD-heap buffer for zeroing `meta_buf` slots.
                    unsafe {
                        self.device.CreateCommittedResource(
                            &up_heap,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                            None,
                            &mut res,
                        )?;
                    }
                    let res = res.ok_or_else(windows::core::Error::empty)?;
                    name(&res, || "mesh_emu_meta_init_upload".to_owned());
                    let mut ptr = std::ptr::null_mut();
                    // SAFETY: mapping freshly created UPLOAD buffer to write initial draw args.
                    unsafe {
                        res.Map(0, None, Some(&mut ptr))?;
                        std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes as usize);
                        let words = std::slice::from_raw_parts_mut(ptr.cast::<u32>(), (bytes / 4) as usize);
                        for i in 0..slot_n {
                            // `D3D12_DRAW_INDEXED_ARGUMENTS` at `+16`: `{ IndexCount=0, InstanceCount=1, ... }`.
                            let base = (i * (EMU_META_STRIDE as usize / 4)) + (EMU_META_DRAW_OFFSET as usize / 4);
                            if base + 1 < words.len() {
                                words[base + 1] = 1;
                            }
                        }
                        res.Unmap(0, None);
                    }
                    if emu_vram_meta_on() {
                        // Upload once into a resident DEFAULT-VRAM `COPY_SOURCE` buffer so
                        // `emu_begin_bank` / `emu_begin_batch` never pulls across PCIe.
                        let vram_res: windows::core::Result<ID3D12Resource> = (|| unsafe {
                            let mut dst: Option<ID3D12Resource> = None;
                            self.device.CreateCommittedResource(
                                &heap,
                                D3D12_HEAP_FLAG_NONE,
                                &desc,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                None,
                                &mut dst,
                            )?;
                            let dst = dst.ok_or_else(windows::core::Error::empty)?;
                            name(&dst, || "mesh_emu_meta_init_vram".to_owned());
                            let q: ID3D12CommandQueue = self.device.CreateCommandQueue(
                                &D3D12_COMMAND_QUEUE_DESC {
                                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                                    ..Default::default()
                                },
                            )?;
                            let alloc: ID3D12CommandAllocator = self
                                .device
                                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                            let cmd: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                                0,
                                D3D12_COMMAND_LIST_TYPE_DIRECT,
                                &alloc,
                                None,
                            )?;
                            cmd.CopyBufferRegion(&dst, 0, &res, 0, bytes);
                            cmd.ResourceBarrier(&[transition(
                                &dst,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            )]);
                            cmd.Close()?;
                            let base_cmd: ID3D12CommandList = cmd.cast()?;
                            q.ExecuteCommandLists(&[Some(base_cmd)]);
                            let fence: ID3D12Fence =
                                self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                            q.Signal(&fence, 1)?;
                            if fence.GetCompletedValue() < 1 {
                                let ev = CreateEventW(None, false, false, None)?;
                                fence.SetEventOnCompletion(1, ev)?;
                                WaitForSingleObject(ev, INFINITE);
                                let _ = windows::Win32::Foundation::CloseHandle(ev);
                            }
                            Ok(dst)
                        })();
                        if let Ok(vram) = vram_res {
                            return Ok(vram);
                        }
                    }
                    Ok(res)
                };
                if mesh_pingpong_on() {
                    let total_bytes = out_size.saturating_mul(slot_count as u64);
                    let bank_bytes = (total_bytes / 2).max(out_size);
                    let pp_meta_bytes = (EMU_PINGPONG_LEGACY_MAX_SLOTS as u64 * EMU_META_STRIDE).max(META_SIZE);
                    // Trailing +1 slot guarantees `slot 255` at offset `255*64 + 8`
                    // with `ByteStride = 64` stays strictly within buffer bounds.
                    let packed_meta_bytes = ((EMU_PINGPONG_MAX_SLOTS as u64 + 1) * EMU_META_STRIDE)
                        .div_ceil(256)
                        * 256;
                    match (
                        make(bank_bytes, "mesh_emu_bank_0"),
                        make(bank_bytes, "mesh_emu_bank_1"),
                        make(pp_meta_bytes, "mesh_emu_meta_0"),
                        make(pp_meta_bytes, "mesh_emu_meta_1"),
                        make_meta_init(pp_meta_bytes, EMU_PINGPONG_LEGACY_MAX_SLOTS),
                        make(packed_meta_bytes, "mesh_emu_packed_meta_0"),
                        make(packed_meta_bytes, "mesh_emu_packed_meta_1"),
                    ) {
                        (Ok(b0), Ok(b1), Ok(m0), Ok(m1), Ok(m_init), Ok(pm0), Ok(pm1)) => {
                            // SAFETY: plain GPU virtual address queries on live buffers.
                            let (b0_gpu, b1_gpu, m0_gpu, m1_gpu, pm0_gpu, pm1_gpu) = unsafe {
                                (
                                    b0.GetGPUVirtualAddress(),
                                    b1.GetGPUVirtualAddress(),
                                    m0.GetGPUVirtualAddress(),
                                    m1.GetGPUVirtualAddress(),
                                    pm0.GetGPUVirtualAddress(),
                                    pm1.GetGPUVirtualAddress(),
                                )
                            };
                            let fallback_size = bank_bytes.min(32 << 20);
                            tracing::info!(
                                pingpong = true,
                                banks = 2,
                                bank_mb = bank_bytes >> 20,
                                total_mb = (bank_bytes * 2) >> 20,
                                max_slots = EMU_PINGPONG_MAX_SLOTS,
                                legacy_max_slots = EMU_PINGPONG_LEGACY_MAX_SLOTS,
                                meta_bytes = pp_meta_bytes,
                                packed_meta_bytes,
                                emu_fast = victory_shader::emit::emu_fast_on(),
                                emu_pack = victory_shader::emit::emu_pack_on(),
                                emu_compact = emu_compact_on(),
                                vram_meta = emu_vram_meta_on(),
                                tight_slots = emu_tight_slots_on(),
                                direct_batch = emu_direct_batch_on(),
                                "allocated Polaris mesh emulation ring"
                            );
                            return Some(MeshEmuBuffers {
                                slots: vec![(b0.clone(), b0_gpu)],
                                out_buf: b0.clone(),
                                out_gpu: b0_gpu,
                                out_size: fallback_size,
                                meta_buf: m0.clone(),
                                meta_gpu: m0_gpu,
                                meta_init_buf: m_init.clone(),
                                meta_bytes: pp_meta_bytes,
                                pingpong: Some(MeshEmuPingPong {
                                    banks: [(b0, b0_gpu), (b1, b1_gpu)],
                                    bank_bytes,
                                    metas: [(m0, m0_gpu), (m1, m1_gpu)],
                                    meta_bytes: pp_meta_bytes,
                                    meta_init: m_init,
                                    packed_metas: [(pm0, pm0_gpu), (pm1, pm1_gpu)],
                                    packed_meta_bytes,
                                }),
                            });
                        }
                        (Err(e), ..)
                        | (_, Err(e), ..)
                        | (_, _, Err(e), ..)
                        | (_, _, _, Err(e), ..)
                        | (_, _, _, _, Err(e), ..)
                        | (_, _, _, _, _, Err(e), ..)
                        | (_, _, _, _, _, _, Err(e)) => {
                            tracing::warn!(error = %e, bank_mb = bank_bytes >> 20, "Ping-Pong mesh ring failed; falling back to separate slots");
                        }
                    }
                }
                let mut slots = Vec::with_capacity(slot_count);
                for i in 0..slot_count {
                    match make(out_size, &format!("mesh_emu_out_{i}")) {
                        Ok(buf) => {
                            // SAFETY: plain GPU virtual address query on a live buffer.
                            let gpu = unsafe { buf.GetGPUVirtualAddress() };
                            slots.push((buf, gpu));
                        }
                        Err(e) => {
                            if slots.is_empty() {
                                tracing::warn!(error = %e, "no mesh emulation scratch buffers");
                                return None;
                            }
                            tracing::warn!(
                                error = %e,
                                allocated = slots.len(),
                                requested = slot_count,
                                "mesh emulation ring capped by VRAM"
                            );
                            break;
                        }
                    }
                }
                let meta_bytes = (slots.len() as u64 * EMU_META_STRIDE).max(META_SIZE);
                match (make(meta_bytes, "mesh_emu_meta"), make_meta_init(meta_bytes, slots.len())) {
                    (Ok(meta_buf), Ok(meta_init_buf)) => {
                        // SAFETY: plain GPU virtual address query on a live buffer.
                        let meta_gpu = unsafe { meta_buf.GetGPUVirtualAddress() };
                        let (out_buf, out_gpu) = (slots[0].0.clone(), slots[0].1);
                        tracing::info!(
                            pingpong = false,
                            slots = slots.len(),
                            slot_mb = out_size >> 20,
                            total_mb = (out_size * slots.len() as u64) >> 20,
                            meta_bytes,
                            emu_fast = victory_shader::emit::emu_fast_on(),
                            emu_pack = victory_shader::emit::emu_pack_on(),
                            emu_compact = emu_compact_on(),
                            "allocated Polaris mesh emulation ring"
                        );
                        Some(MeshEmuBuffers {
                            slots,
                            out_buf,
                            out_gpu,
                            out_size,
                            meta_buf,
                            meta_gpu,
                            meta_init_buf,
                            meta_bytes,
                            pingpong: None,
                        })
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        tracing::warn!(error = %e, "no mesh emulation meta buffer");
                        None
                    }
                }
            })
            .as_ref()
    }

    /// Whether the host supports conservative rasterization (`Tier > 0`); logged once.
    pub(crate) fn conservative_raster(&self) -> bool {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            let tier = conservative_raster_tier(&self.device);
            tracing::info!(
                tier,
                supported = tier > 0,
                "host conservative rasterization support"
            );
            tier > 0
        })
    }

    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    /// Records every non-empty `PreludePlan` of one submission sequentially into
    /// a single pooled `PreludeBatch` (one `ID3D12CommandAllocator` shared across
    /// all prelude command lists in the submission; at most one list is open at
    /// any instant). Enabled behind `VICTORY_PRELUDE_BATCH=1`.
    fn record_prelude_batch(
        &self,
        runs: &[&HostList],
        plans: &[(
            Option<PreludePlan>,
            Vec<(crate::texture::PreludeUpload, bool)>,
        )],
    ) -> Option<(PreludeBatch, Vec<Option<ID3D12CommandList>>)> {
        if plans.iter().all(|(p, _)| p.is_none()) {
            return None;
        }
        let mut batch = take_prelude_batch().unwrap_or_else(|| {
            // SAFETY: plain direct command allocator creation.
            let allocator: ID3D12CommandAllocator = unsafe {
                self.device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            }
            .unwrap_or_else(|e| {
                fail(format_args!(
                    "no host allocator for a state prelude batch ({e})"
                ))
            });
            LISTS[1].fetch_add(1, Ordering::Relaxed);
            PreludeBatch {
                allocator,
                lists: Vec::new(),
                kept: Vec::new(),
            }
        });
        let mut out: Vec<Option<ID3D12CommandList>> = vec![None; plans.len()];
        // SAFETY: `batch.allocator` completed at least `bury_lag()` submissions ago,
        // each list is closed before the next opens on `batch.allocator`, and every
        // referenced texture is kept alive by `HostList::states` / `plan.syncs` / `uploads`.
        let recorded: windows::core::Result<()> = unsafe {
            (|| {
                batch.allocator.Reset()?;
                batch.kept.clear();
                let mut used = 0usize;
                for (i, (plan, uploads)) in plans.iter().enumerate() {
                    let Some(plan) = plan else { continue };
                    let list: &ID3D12GraphicsCommandList = if used < batch.lists.len() {
                        let l = &batch.lists[used];
                        l.Reset(&batch.allocator, None)?;
                        l
                    } else {
                        let l: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                            0,
                            D3D12_COMMAND_LIST_TYPE_DIRECT,
                            &batch.allocator,
                            None,
                        )?;
                        batch.lists.push(l);
                        &batch.lists[used]
                    };
                    if !plan.aliasing.is_empty() {
                        list.ResourceBarrier(&plan.aliasing);
                    }
                    if !plan.to_copy.is_empty() {
                        list.ResourceBarrier(&plan.to_copy);
                    }
                    for (depth, twin, colour) in &plan.syncs {
                        record_twin_copy(list, &depth.texture, twin, *colour);
                    }
                    for (upload, _) in uploads {
                        upload.record(runs[i], list);
                    }
                    if !plan.barriers.is_empty() {
                        list.ResourceBarrier(&plan.barriers);
                    }
                    list.Close()?;
                    out[i] = list.cast().ok();
                    used += 1;
                }
                Ok(())
            })()
        };
        if let Err(e) = recorded {
            fail(format_args!(
                "a host state prelude batch did not record ({e})"
            ));
        }
        Some((batch, out))
    }

    /// Sender-thread counterpart of [`Self::record_prelude_batch`]: records
    /// pre-planned `(slot_in_lists, PreludePlan, uploads)` entries into a
    /// pooled `PreludeBatch` off the submitting thread (`@prelude_offline_batch=1`).
    fn record_prelude_batch_offline(
        &self,
        work: Vec<(usize, PreludePlan, Vec<crate::texture::PreludeUpload>)>,
    ) -> (PreludeBatch, Vec<(usize, Option<ID3D12CommandList>)>) {
        let mut batch = take_prelude_batch().unwrap_or_else(|| {
            // SAFETY: plain direct command allocator creation.
            let allocator: ID3D12CommandAllocator = unsafe {
                self.device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            }
            .unwrap_or_else(|e| {
                fail(format_args!(
                    "no host allocator for an off-line prelude batch ({e})"
                ))
            });
            LISTS[1].fetch_add(1, Ordering::Relaxed);
            PreludeBatch {
                allocator,
                lists: Vec::new(),
                kept: Vec::new(),
            }
        });
        let mut out: Vec<(usize, Option<ID3D12CommandList>)> = Vec::with_capacity(work.len());
        // SAFETY: `batch.allocator` completed at least `bury_lag()` submissions ago,
        // each list is closed before the next opens on `batch.allocator`, and every
        // referenced texture is kept alive by the flight's `HostList::states` /
        // `plan.syncs` / `uploads` (and any prefill upload buffer by `batch.kept`)
        // until after the flight lands.
        let recorded: windows::core::Result<()> = unsafe {
            (|| {
                batch.allocator.Reset()?;
                batch.kept.clear();
                for (used, (slot, plan, uploads)) in work.into_iter().enumerate() {
                    let list: &ID3D12GraphicsCommandList = if used < batch.lists.len() {
                        let l = &batch.lists[used];
                        l.Reset(&batch.allocator, None)?;
                        l
                    } else {
                        let l: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                            0,
                            D3D12_COMMAND_LIST_TYPE_DIRECT,
                            &batch.allocator,
                            None,
                        )?;
                        batch.lists.push(l);
                        &batch.lists[used]
                    };
                    if !plan.aliasing.is_empty() {
                        list.ResourceBarrier(&plan.aliasing);
                    }
                    if !plan.to_copy.is_empty() {
                        list.ResourceBarrier(&plan.to_copy);
                    }
                    for (depth, twin, colour) in &plan.syncs {
                        record_twin_copy(list, &depth.texture, twin, *colour);
                    }
                    for upload in &uploads {
                        upload.record_with_keep(list, |b| batch.kept.push(b.clone()));
                    }
                    if !plan.barriers.is_empty() {
                        list.ResourceBarrier(&plan.barriers);
                    }
                    list.Close()?;
                    out.push((slot, list.cast().ok()));
                }
                Ok(())
            })()
        };
        if let Err(e) = recorded {
            fail(format_args!(
                "an off-line host state prelude batch did not record ({e})"
            ));
        }
        (batch, out)
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator = take_allocator(&self.device)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator.allocator,
                None,
            )?;
            let prelude = OnceLock::new();
            let prelude_allocator = Mutex::new(None);
            if !lazy_prelude() {
                let _ = prelude.set(make_prelude_list(&self.device, &prelude_allocator));
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            crate::hang_guard::list_made(list.as_raw() as usize, &pipelines);
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            let out = HostList {
                allocator: Mutex::new(Some(allocator)),
                prelude_allocator,
                list: rec::Rec::new(list),
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                emu_in_srv: AtomicU16::new(0),
                emu_meta_indirect: std::sync::atomic::AtomicU8::new(0),
                vrs_rate: std::sync::atomic::AtomicU8::new(0),
                uav_dirty: std::sync::atomic::AtomicBool::new(true),
                work_dirty: std::sync::atomic::AtomicBool::new(true),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                title_epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                use_id: std::sync::atomic::AtomicU64::new(next_epoch()),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                emu_hist: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                emu_hist_compact: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                pstats: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                pstat_notes: Mutex::default(),
            };
            #[cfg(feature = "diagnostics")]
            out.note_timing(|| "list_prelude setup".to_owned());
            Ok(out)
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe {
                    self.device
                        .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                }
                .ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                CARD_COMPARE.as_ptr().cast(),
                CARD_COMPARE.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self
            .shared_buffer(RESULTS)
            .ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState =
                self.device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytes.as_ptr().cast(),
                            BytecodeLength: bytes.len(),
                        },
                        ..Default::default()
                    })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        flown: bool,
    ) -> Option<CardPlan> {
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let take = self.card_take(declared, picked, order.as_deref_mut())?;
        self.card_record(take, order, flown)
    }

    /// [`Host::card_before`]'s first half: what changed on the copies' CPU
    /// sides is taken, numbered with `order` (the order of the queue, which
    /// the caller holds), with its bytes as they are now ([`send`]); copies
    /// declared for the first time get the buffers of their hashes.
    fn card_take(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        order: Option<&mut u64>,
    ) -> Option<CardTake> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared
            .iter()
            .filter(|(shadow, _)| shadow.carded())
            .cloned()
            .collect();
        let mut declared = if crate::picked::lands() {
            crate::picked::with(declared, &picked.written)
        } else {
            declared
        };
        // Ranges whose 64 KiB pieces lie wholly in write-combined memory are left
        // out of landing by VICTORY_SKIP_WC_LAND=1, so skip GPU compare/before-hash
        // passes for them unless diagnostic upcheck needs them.
        if crate::wc::skip_compare() && !upcheck::on() {
            for (shadow, ranges) in &mut declared {
                let (copy_start, copy_len) = shadow.span();
                ranges.retain(|&(from, to)| {
                    if let Some(skipped) = crate::wc::skip_compare_span(
                        copy_start as usize,
                        copy_len as usize,
                        from,
                        to,
                    ) {
                        crate::wc::count(crate::wc::SKIPPED_COMPARE, skipped as u64);
                        false
                    } else {
                        true
                    }
                });
            }
            declared.retain(|(_, ranges)| !ranges.is_empty());
        }
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<crate::picked::Range> = picked
            .looked
            .iter()
            .filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0)))
            .cloned()
            .collect();
        let sent_as = match order {
            Some(order) => {
                *order += 1;
                *order
            }
            None => 0,
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let (mut dirty, mut masked) = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        if take_unlocked() {
            if !self.card_ready() {
                return None;
            }
        } else {
            CARD_WORK
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()?;
        }
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared
            .iter()
            .map(|d| &d.0)
            .chain(looked.iter().map(|l| &l.0))
        {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || {
                    "title buffer on the card, hashes of its pieces".into()
                });
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                    masked.push(Vec::new());
                }
            }
        }
        // The bytes as they are now, whatever later submissions put there.
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() {
            send::take(self, &dirty, &masked)
        } else {
            None
        };
        taking.end();
        Some(CardTake {
            declared,
            looked,
            sent_as,
            dirty,
            masked,
            whole,
            own,
        })
    }

    /// [`Host::card_before`]'s second half: the list that sends what was
    /// taken goes to the queue (`order`, if held, is let go once it is
    /// there), and the compare of the declared ranges is recorded.
    fn card_record(
        &self,
        take: CardTake,
        order: Option<std::sync::MutexGuard<'_, u64>>,
        flown: bool,
    ) -> Option<CardPlan> {
        use std::sync::Arc;
        let CardTake {
            declared,
            looked,
            sent_as,
            dirty,
            masked,
            whole,
            own,
        } = take;
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut up = None;
        if !dirty.is_empty() {
            // Read each copy's hash buffer once so a concurrent `card_take`
            // (with `take_unlocked()`) cannot split transitions and hash passes.
            let befores: Vec<Option<ID3D12Resource>> = dirty
                .iter()
                .map(|(shadow, _)| shadow.card_sides().and_then(|(_, before, _)| before))
                .collect();
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!(
                    "no host list to bring host copies in the card's memory up to date"
                ));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own) = &own {
                        // With `upq`: the submission's own memory (the PC's)
                        // comes whole into a buffer of ours in the card's on
                        // the copy queue; the sends come from there.
                        if looks.is_none() && upq::on() {
                            let (memory, used) = own.source();
                            up = upq::send(
                                self,
                                &self.queue,
                                &[(memory, 0, memory, used)],
                                |_, _, _| {},
                            );
                        }
                        let from = up.as_ref().and_then(upq::Slot::bounce);
                        own.record(
                            self,
                            list,
                            &dirty,
                            &befores,
                            |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)),
                            from,
                        );
                    }
                    // With `upq`: the PC's bytes come into a buffer of ours
                    // on the copy queue, and this list copies them from
                    // there (the card's memory), after a wait for that.
                    if own.is_none() && looks.is_none() && upq::on() {
                        let sides: Vec<_> = dirty
                            .iter()
                            .map(|(shadow, _)| shadow.card_sides())
                            .collect();
                        let mut ranges: Vec<upq::Range<'_>> = Vec::new();
                        for ((shadow, rs), side) in dirty.iter().zip(&sides) {
                            if let Some((staging, _, _)) = side {
                                ranges.extend(rs.iter().map(|&(a, b)| {
                                    (&shadow.buffer, a as u64, *staging, (b - a) as u64)
                                }));
                            }
                        }
                        up = upq::send(self, &self.queue, &ranges, |i, bounce, at| {
                            let (card, offset, _, bytes) = ranges[i];
                            list.CopyBufferRegion(card, offset, bounce, at, bytes);
                        });
                    }
                    for (((shadow, ranges), pages), before) in
                        dirty.iter().zip(&masked).zip(&befores)
                    {
                        let Some((staging, _, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() && up.is_none() {
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(
                                    &shadow.buffer,
                                    a as u64,
                                    staging,
                                    a as u64,
                                    (b - a) as u64,
                                );
                            }
                            let mut mask_runs = Vec::new();
                            for page in pages {
                                page.runs_in(0, usize::MAX, &mut mask_runs);
                            }
                            for (a, b) in mask_runs {
                                list.CopyBufferRegion(
                                    &shadow.buffer,
                                    a as u64,
                                    staging,
                                    a as u64,
                                    (b - a) as u64,
                                );
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>()
                            + pages.iter().map(|p| 4 * u64::from(p.count())).sum::<u64>();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1]
                            .fetch_add((ranges.len() + pages.len()) as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        // (Once for each buffer, however many copies lie in
                        // it: upstream 641835a4.)
                        if own.is_none()
                            && before.is_some()
                            && (!ranges.is_empty()
                                || !pages.is_empty()
                                || (crate::toggled!("VICTORY_COPY_DEST_FIX")
                                    && looks.as_ref().is_some_and(|l| l.hold(shadow))))
                        {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    if befores.iter().any(Option::is_some) {
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(
                            3,
                            work.differs.0.GetGPUVirtualAddress(),
                        );
                        for (((shadow, ranges), pages), before) in
                            dirty.iter().zip(&masked).zip(&befores)
                        {
                            let (Some(before), size) = (before, shadow.card_hash_size()) else {
                                continue;
                            };
                            // No twin (it cost the card the copy's size again,
                            // 399 MB in run 75): `before` holds a 128-bit hash
                            // of each 64 KiB piece. The pieces just sent up are
                            // hashed again, all of them the first time; the
                            // compare after the lists hashes the declared
                            // pieces and flags those whose hash is another.
                            list.SetComputeRootShaderResourceView(
                                1,
                                shadow.buffer.GetGPUVirtualAddress(),
                            );
                            list.SetComputeRootUnorderedAccessView(
                                2,
                                before.GetGPUVirtualAddress(),
                            );
                            let joins = rehash_runs() || own.is_some();
                            let runs: Vec<crate::shadow::CardSpan> =
                                if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                                    vec![shadow.card_run(0, usize::MAX)]
                                } else {
                                    // (In order: the next of the same piece, of the
                                    // tens of thousands there are, says nothing.)
                                    let mut runs: Vec<crate::shadow::CardSpan> = Vec::new();
                                    // (A masked page's pieces as those of a range.)
                                    let pages =
                                        pages.iter().map(|p| (p.at, p.at + 4 * p.words as usize));
                                    for run in ranges
                                        .iter()
                                        .copied()
                                        .chain(pages)
                                        .map(|(a, b)| shadow.card_run(a, b))
                                    {
                                        match runs.last_mut() {
                                            Some(last)
                                                if joins
                                                    && (last.first, last.pieces)
                                                        == (run.first, run.pieces) =>
                                            {
                                                last.to = last.to.max(run.to)
                                            }
                                            _ => runs.push(run),
                                        }
                                    }
                                    runs
                                };
                            // The same pieces in fewer passes (`rehash_runs`).
                            let runs = if joins {
                                crate::shadow::joined_piece_runs(runs)
                            } else {
                                runs
                            };
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(
                                runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(),
                                Ordering::Relaxed,
                            );
                            for run in runs {
                                card_pass(list, &run, size as u32, 0, 0);
                            }
                        }
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!(
                    "host copies in the card's memory could not be brought up to date ({e})"
                ));
            }
            used.push((false, sync));
        }
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            up,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow
                .card_sides()
                .is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                    picked: false,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        for (shadow, from, len) in &looked {
            let twin = shadow
                .card_sides()
                .is_some_and(|(_, before, _)| before.is_some());
            if let Some(span) = shadow.card_span(*from, from + len)
                && twin
                && u64::from(at + span.pieces) * 4 <= work.differs.2
            {
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at,
                    compared: true,
                    picked: true,
                });
                at += span.pieces;
            }
        }
        work.taken = at;
        if plan.ranges.iter().any(|r| r.compared) {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!(
                    "no host list for the compare of host copies in the card's memory"
                ));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(
                        3,
                        work.differs.0.GetGPUVirtualAddress(),
                    );
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let (Some((_, Some(before), _)), size) =
                            (r.shadow.card_sides(), r.shadow.card_hash_size())
                        else {
                            continue;
                        };
                        list.SetComputeRootShaderResourceView(
                            1,
                            r.shadow.buffer.GetGPUVirtualAddress(),
                        );
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        // (What is only looked at keeps its hashes: what
                        // changed there is the next declared range's to land.)
                        card_pass(
                            list,
                            &r.span,
                            size as u32,
                            r.at,
                            if flown && !r.picked { 2 } else { 1 },
                        );
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!(
                    "the compare of host copies in the card's memory could not be recorded ({e})"
                )),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        if let Some(slot) = plan.up {
            upq::give_back(slot);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check {
                work.check.push(list)
            } else {
                work.sync.push(list)
            }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = match relay_copy_mode() {
            RelayCopyQueue::Direct => None,
            mode => Some(unsafe {
                (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                    let (list_type, priority) = match mode {
                        RelayCopyQueue::Compute => (
                            D3D12_COMMAND_LIST_TYPE_COMPUTE,
                            D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                        ),
                        _ => (
                            D3D12_COMMAND_LIST_TYPE_COPY,
                            D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                        ),
                    };
                    let allocator: ID3D12CommandAllocator =
                        self.device.CreateCommandAllocator(list_type)?;
                    let list: ID3D12GraphicsCommandList = self
                        .device
                        .CreateCommandList(0, list_type, &allocator, None)?;
                    name(&list, || "victory card relay fetch".into());
                    list.Close()?;
                    let queue: ID3D12CommandQueue =
                        self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: list_type,
                            Priority: priority,
                            ..Default::default()
                        })?;
                    Ok(((allocator, list), queue))
                })()
            }),
        };
        let (list, queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no relay fetch queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(
        &self,
        plans: &[(&CardPlan, u64)],
        fetch: &mut Option<RelayFetch>,
        meanwhile: &mut dyn FnMut(),
    ) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref()
                .map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> =
            Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe {
            std::slice::from_raw_parts(differs as *const u32, dwords)
        });
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .filter(|r| !r.picked)
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared
                                || differs
                                    .get((r.at + p) as usize)
                                    .is_none_or(|&d| torn::flagged(d));
                            let wanted = suspects.map_or(flagged, |s| {
                                s.wanted((r.shadow.id(), r.span.first + p), flagged)
                            });
                            (
                                std::sync::Arc::as_ptr(&r.shadow) as usize,
                                r.span.first + p,
                                wanted,
                            )
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    for p in 0..r.span.pieces {
                        if fetched.binary_search(&(copy, r.span.first + p)).is_err() {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                            let title = r.shadow.span().0 as usize + lo;
                            let wc = crate::wc::overlap(title, hi - lo);
                            crate::wc::count(crate::wc::FETCH, (hi - lo) as u64);
                            crate::wc::count(crate::wc::FETCH_WC, wc as u64);
                            if crate::wc::skip_on() && wc == hi - lo {
                                crate::wc::count(crate::wc::SKIPPED_FETCH, wc as u64);
                                seen.insert((copy, lo, hi));
                                continue;
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2]
                        .fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> = pieces
                .iter()
                .map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo))
                .collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some())).then(|| {
            torn::Check::new(
                plans.iter().map(|p| p.0),
                differs.unwrap_or_default(),
                &mut pieces,
            )
        });
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!(
                "no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"
            ));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            // The old one, too small, is let go first: its memory may be
            // what the new one needs (the last fetch on it was waited for).
            f.buffer = None;
            f.buffer = self.fetch_buffer(total);
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            if !crate::fetchmem::on() {
                fail(format_args!(
                    "no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"
                ));
            }
            // Not fatal: the pieces stay as they
            // were in title memory until a later fetch of them, and the sends
            // so far are older than that fetch, as when there is nothing to
            // fetch.
            crate::fetchmem::skipped("relay", total, pieces.len());
            let after = match f.queue.is_some() {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) =
            (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target,
        };
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in check.as_ref().map_or(&pieces, |c| &c.copies) {
                    list.CopyBufferRegion(
                        &buffer,
                        *at,
                        &shadow.buffer,
                        *lo as u64,
                        (*hi - *lo) as u64,
                    );
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    meanwhile();
                    fence.SetEventOnCompletion(sent, event)?;
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    WaitForSingleObject(event, INFINITE);
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                meanwhile();
                fence.SetEventOnCompletion(sent, event)?;
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                WaitForSingleObject(event, INFINITE);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!(
                "what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)"
            )),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> = pieces
                .iter()
                .map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo))
                .collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            if land::coalesce_on() {
                let mut unique: Vec<(usize, &crate::shadow::Shadow, usize, usize)> = Vec::new();
                for (shadow, lo, hi, _) in &pieces {
                    let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                    if let Some(entry) = unique.iter_mut().find(|e| e.0 == ptr) {
                        entry.2 = entry.2.min(*lo);
                        entry.3 = entry.3.max(*hi);
                    } else {
                        unique.push((ptr, shadow.as_ref(), *lo, *hi));
                    }
                }
                unique.sort_unstable_by_key(|&(ptr, ..)| ptr);
                let prepared: Vec<(usize, Option<crate::shadow::CardLanding<'_>>)> = unique
                    .into_iter()
                    .map(|(ptr, shadow, lo, hi)| {
                        (
                            ptr,
                            crate::shadow::CardLanding::prepare(shadow, lo, hi, after),
                        )
                    })
                    .collect();
                land::each(jobs.len(), &|j| {
                    let working = std::time::Instant::now();
                    if let Some(check) = &check {
                        for i in jobs[j].clone() {
                            // SAFETY: as below.
                            unsafe { check.look(i, data) };
                        }
                    }
                    thread_local! {
                        static ADDRESSED: std::cell::RefCell<Vec<(usize, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
                    }
                    land::Notes::with_reused(|notes| {
                        ADDRESSED.with(|cell| {
                            let mut addressed = cell.borrow_mut();
                            for run in pieces[jobs[j].clone()]
                                .chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0))
                            {
                                let ptr = std::sync::Arc::as_ptr(&run[0].0) as usize;
                                let Ok(pos) = prepared.binary_search_by_key(&ptr, |&(p, _)| p)
                                else {
                                    continue;
                                };
                                let Some(landing) = prepared[pos].1.as_ref() else {
                                    continue;
                                };
                                addressed.clear();
                                addressed.extend(
                                    run.iter()
                                        .map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)),
                                );
                                // SAFETY: the mapping of the fetched bytes, `total` of
                                // them; the copy into it has run, and the next waits
                                // for this call.
                                put.fetch_add(
                                    unsafe { landing.land_pieces(&addressed, notes) },
                                    Ordering::Relaxed,
                                );
                            }
                            addressed.clear();
                        });
                        notes.flush();
                    });
                    land::spent(land::stat::CARD_ALL, working);
                });
                drop(prepared);
            } else {
                land::each(jobs.len(), &|j| {
                    let working = std::time::Instant::now();
                    if let Some(check) = &check {
                        for i in jobs[j].clone() {
                            // SAFETY: as below.
                            unsafe { check.look(i, data) };
                        }
                    }
                    let mut notes = land::Notes::default();
                    for run in
                        pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0))
                    {
                        let addressed: Vec<(usize, usize, usize)> = run
                            .iter()
                            .map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize))
                            .collect();
                        // SAFETY: the mapping of the fetched bytes, `total` of
                        // them; the copy into it has run, and the next waits
                        // for this call.
                        put.fetch_add(
                            unsafe { run[0].0.land_card(&addressed, after, &mut notes) },
                            Ordering::Relaxed,
                        );
                    }
                    notes.flush();
                    land::spent(land::stat::CARD_ALL, working);
                });
            }
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe {
                    std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo)
                };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| {
                    (shadow.id(), shadow.span().0 as usize + lo, hi - lo)
                }),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// Whether any GPU write copied back to title memory by `flights` overlaps
    /// a placed shader-visible descriptor heap, so subsequent stamped
    /// submissions wait for a heap-sync round begun after the landing completes.
    fn landed_touches_shader_heap(flights: &[&Flight]) -> bool {
        crate::descriptor::any_in_shader_heap(flights.iter().flat_map(|flight| {
            let back = flight
                .back
                .iter()
                .flat_map(|(_, ranges)| ranges.iter().copied());
            let card = flight
                .card
                .iter()
                .flat_map(|card| card.ranges.iter().filter(|r| !r.picked).map(|r| r.declared));
            back.chain(card)
        }))
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights
                        .iter()
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights
                    .iter()
                    .filter_map(|f| Some((f.card.as_ref()?, f.fence)))
                    .collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in
                        flight.back.iter().filter(|(shadow, _)| !shadow.carded())
                    {
                        match back
                            .iter_mut()
                            .find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow))
                        {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, &mut || {
                    if crate::land::on() {
                        let _looking = crate::timeline::span(
                            "landing: looking through copies, beside the fetch",
                        );
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                });
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                if Self::landed_touches_shader_heap(&flights) {
                    crate::port_journal::prep_wrote();
                }
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let mut last = 0;
        let mut landed = Vec::new();
        let batch_free = crate::descriptor::batch_free();
        let mut released_tables = Vec::new();
        let mut telling = std::time::Instant::now();
        for item in items {
            telling = match item {
                Late::Run(mut flight) => {
                    last = flight.number;
                    read_backs_flight(&flight.lists, &flight.order);
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    if let Some(own) = flight.own {
                        own.landed();
                    }
                    if let Some(pb) = flight.prelude_batch {
                        give_prelude_batch(flight.number, pb);
                    }
                    if batch_free {
                        for detached in &mut flight.lists {
                            detached.drain_tables(&mut released_tables);
                        }
                    } else {
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                    }
                    landed.push((flight.lists, flight.order));
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(at, what, bytes) => {
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        if !released_tables.is_empty() {
            crate::descriptor::release_dynamic_batch(&released_tables, false);
            telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury(last);
        }
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                taken,
                landed_items,
                ..
            } = &mut *line;
            *landed_items = *taken;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe {
            std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize)
        };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                work.fetched = None;
                work.fetched = self.fetch_buffer(total);
            }
            let Some((fetched, data, _)) = &work.fetched else {
                if !crate::fetchmem::on() {
                    fail(format_args!(
                        "no memory to fetch what shaders wrote to the card's memory ({total} bytes)"
                    ));
                }
                // Not fatal: nothing is merged, and
                // the pieces stay as they were in title memory until a later
                // fetch of them.
                crate::fetchmem::skipped("card back", total, pieces.len());
                return;
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(
                            fetched,
                            at,
                            &plan.ranges[i].shadow.buffer,
                            lo as u64,
                            (hi - lo) as u64,
                        );
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    signaled(*submitted);
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!(
                    "what shaders wrote to the card's memory could not be fetched ({e})"
                ));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new(
                        (0..plan.ranges.len())
                            .map(|_| std::sync::atomic::AtomicUsize::new(0))
                            .collect(),
                    );
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(
                            std::sync::Arc<crate::shadow::Shadow>,
                            usize,
                            usize,
                            usize,
                            u64,
                        )> = chunk
                            .iter()
                            .map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at))
                            .collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe {
                                    std::slice::from_raw_parts(
                                        (fetched + at as usize) as *const u8,
                                        hi - lo,
                                    )
                                };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe {
                        std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo)
                    };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        for run in runs {
            run.coming_for_submit();
        }
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false, false, None);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts_stamped(lists, order, &[], None);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    #[allow(dead_code)]
    pub(crate) fn execute_parts(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        parts: &[usize],
    ) {
        self.execute_parts_stamped(lists, order, parts, None);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]). `heap_sync` is an
    /// optional enqueue-time heap-sync stamp (`descriptor::heap_sync_stamp`)
    /// so back-to-back queued submissions share a single sync round.
    pub(crate) fn execute_parts_stamped(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        parts: &[usize],
        heap_sync: Option<u64>,
    ) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        for &i in &order {
            lists[i].host().coming_for_submit();
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts
                        .iter()
                        .filter(|&&p| p > cut)
                        .map(|p| p - cut)
                        .collect();
                    self.execute_parts_stamped(lists, order, &first, heap_sync);
                    self.execute_parts_stamped(more, behind, &second, heap_sync);
                }
                Err((lists, order)) => self.send_late(lists, order, parts, heap_sync),
            }
            return;
        }
        self.send_late(lists, order, parts, heap_sync);
    }

    fn send_late(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        parts: &[usize],
        heap_sync: Option<u64>,
    ) {
        let apart = split_send();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true, apart, heap_sync)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let this_fence = *submitted;
        let most = {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists: flying,
                target,
                ..
            } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += order.len();
            *target = this_fence;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                prelude_batch: sent.prelude_batch,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(
                sent.writes
                    .into_iter()
                    .map(|(at, what, bytes)| Late::Write(at, what, bytes)),
            );
            *flying >= late_most()
        };
        // Published: in the air from here on; the sender sends it.
        if let Some(handoff) = sent.handoff {
            publish(handoff);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes && exact_fence_wait_on() && relay() {
            relay_wait(WHY_READ, |line| {
                !line.settling
                    && !line
                        .line
                        .iter()
                        .any(|l| matches!(l, Late::Run(f) if f.fence <= this_fence))
            });
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            // `VICTORY_FLIGHT_PACE=1` (from larpxiaohu/victory-xiaohu v2.2 (b4a59d300), GPL-3.0):
            // drop `submitted` before waiting so submitters are not blocked behind `WHY_MOST`.
            if flight_pace() {
                drop(submitted);
                relay_wait(WHY_MOST, |line| line.lists < late_most());
                if !apart {
                    let _landing = crate::timeline::span("landed lists reset and given back");
                    land();
                }
                return;
            }
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        // Published: the helper thread does it, poked by every landing
        // ([`late_helper`]), and this one goes on to the next submission.
        if !apart {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        self.own_flight(list, false, None)
    }

    /// [`Host::execute_own`]; `published`: as a submission of the title's
    /// with [`split_send`], the sender sends it, and presents `present`
    /// behind it ([`present_off_line`]).
    fn own_flight(
        &self,
        list: &HostList,
        published: bool,
        present: Option<&IDXGISwapChain3>,
    ) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true, published, None) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists: flying,
                target,
                ..
            } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                prelude_batch: sent.prelude_batch,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(
                sent.writes
                    .into_iter()
                    .map(|(at, what, bytes)| Late::Write(at, what, bytes)),
            );
        }
        // Published: in the air from here on; the sender sends it.
        if let Some(mut handoff) = sent.handoff {
            handoff.present = present.cloned();
            publish(handoff);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// [`sender`]: the rest of [`Host::submit`] for a published submission
    /// ([`split_send`]), without the submission lock.
    fn send_published(&self, mut h: Handoff) {
        let began = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        let mut stage = crate::timeline::span("sending: copies in the card's memory");
        // The compare's results start from the beginning only when no plan
        // is out: until the flights sent so far have landed (those published
        // behind them have none yet, and only this thread sends them).
        if h.flown && self.card_results_low() {
            let pp_wf = crate::prep_parts::start();
            let sent = SENT_FENCE.load(Ordering::Relaxed);
            let waiting = std::time::Instant::now();
            relay_wait(WHY_MOST, |line| {
                !line.settling
                    && !line
                        .line
                        .iter()
                        .any(|l| matches!(l, Late::Run(f) if f.fence <= sent))
            });
            SEND_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
        }
        let pp_card = crate::prep_parts::start();
        let card = h
            .take
            .take()
            .and_then(|take| self.card_record(take, None, h.flown));
        crate::prep_parts::stop_copy(crate::prep_parts::COPY_CARD_RECORD, pp_card);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            h.lists.push(Some(check));
        }
        // The lists' preludes are lists of the submission: recorded and
        // closed before any is sent.
        let mut recorded_pb: Option<PreludeBatch> = None;
        if !h.prelude_batch_work.is_empty() {
            stage.next("sending: the lists' batched preludes");
            let pp_pre = crate::prep_parts::start();
            let (pb, cmds) =
                self.record_prelude_batch_offline(std::mem::take(&mut h.prelude_batch_work));
            for (slot, cmd) in cmds {
                h.lists[slot] = cmd;
            }
            recorded_pb = Some(pb);
            crate::prep_parts::stop(crate::prep_parts::Part::TexUpload, pp_pre);
        }
        // The plan (and any off-line prelude batch) goes with its flight before
        // the card can reach it.
        if card.is_some() || recorded_pb.is_some() {
            let mut line = line();
            match line.line.iter_mut().find_map(|l| match l {
                Late::Run(f) if f.number == h.number => Some(f),
                _ => None,
            }) {
                Some(flight) => {
                    if let Some(card) = card {
                        flight.card = Some(card);
                    }
                    if let Some(pb) = recorded_pb {
                        flight.prelude_batch = Some(pb);
                    }
                }
                None => fail(format_args!(
                    "a published submission is not in the line (VICTORY_SUBMIT_SPLIT)"
                )),
            }
        }
        #[cfg(feature = "diagnostics")]
        split.part(4);
        if !h.preludes.is_empty() {
            stage.next("sending: the lists' preludes");
            let pp_pre = crate::prep_parts::start();
            h.preludes.drain(..).for_each(PreludeWork::record);
            crate::prep_parts::stop(crate::prep_parts::Part::TexUpload, pp_pre);
        }
        stage.next("sending: waiting for the heaps' records");
        let pp_wh = crate::prep_parts::start();
        drop(h.heaps);
        crate::prep_parts::stop(crate::prep_parts::Part::WaitHeap, pp_wh);
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        let pp_hs = crate::prep_parts::start();
        crate::descriptor::make_waiting();
        // The slots its steps on the card fill, after the records.
        if let Some(slots) = h.slots.take() {
            stage.next("sending: the slots steps on the card fill");
            slots.write(true);
        }
        crate::prep_parts::stop(crate::prep_parts::Part::HeapSync, pp_hs);
        #[cfg(feature = "diagnostics")]
        split.part(15);
        stage.next("sending: the lists");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            h.lists.insert(0, Some(ahead));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        if let Some([front, behind]) = self.span_lists() {
            h.lists.insert(0, Some(front));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        let cuts: Vec<usize> = h
            .parts
            .iter()
            .filter_map(|&n| h.firsts.get(n).copied())
            .collect();
        let pp_ecl = crate::prep_parts::start();
        // SAFETY: closed lists; the fence is ours, and its value was given
        // under the submission lock, in the order of this thread's sends.
        let signalled = unsafe {
            let mut from = 0;
            for to in cuts.into_iter().chain([h.lists.len()]) {
                self.queue.ExecuteCommandLists(&h.lists[from..to]);
                from = to;
            }
            self.queue.Signal(&self.fence, h.fence)
        };
        crate::prep_parts::stop(crate::prep_parts::Part::ExecuteCommandLists, pp_ecl);
        signaled(h.fence);
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, h.fence, stamp);
        self.card_sent();
        if let Err(e) = signalled {
            fail(format_args!(
                "a submission sent ahead could not be followed by a signal ({e})"
            ));
        }
        SENT_FENCE.store(h.fence, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        split.part(5);
        // The present behind its copy.
        if let Some(chain) = h.present.take() {
            stage.next("sending: the host's Present");
            let pp_pr = crate::prep_parts::start();
            // SAFETY: our swap chain; no other thread calls it until this
            // present is counted made ([`present_off_line`]).
            let _ = unsafe { chain.Present(0, present_flags()) };
            crate::prep_parts::stop(crate::prep_parts::Part::WaitPresent, pp_pr);
            PRESENTS_MADE.fetch_add(1, Ordering::Release);
        }
        SEND_STATS[0].fetch_add(1, Ordering::Relaxed);
        SEND_STATS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        crate::prep_parts::flush_local();
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            #[cfg(feature = "diagnostics")]
                            let _card = crate::timeline::card_wait(Some(*submitted));
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "submissions sent ahead not waited for")
                        }
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back
                            .iter_mut()
                            .find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow))
                        {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                let flights_ref: Vec<&Flight> = items
                    .iter()
                    .filter_map(|i| match i {
                        Late::Run(f) => Some(f),
                        _ => None,
                    })
                    .collect();
                if Self::landed_touches_shader_heap(&flights_ref) {
                    crate::port_journal::prep_wrote();
                }
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            let batch_free = crate::descriptor::batch_free();
            let mut released_tables = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        read_backs_flight(&flight.lists, &flight.order);
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        if let Some(pb) = flight.prelude_batch {
                            give_prelude_batch(flight.number, pb);
                        }
                        if batch_free {
                            for detached in &mut flight.lists {
                                detached.drain_tables(&mut released_tables);
                            }
                        } else {
                            for detached in &mut flight.lists {
                                detached.release_tables();
                            }
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => {
                        crate::fence::set(fence as crate::object::This, value)
                    }
                }
            }
            if !released_tables.is_empty() {
                crate::descriptor::release_dynamic_batch(&released_tables, false);
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| {
                    stale
                        .iter()
                        .all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to))
                });
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    ///
    /// `publish` ([`split_send`], with `late`): the submission is prepared and
    /// published, and the thread that sends submissions sends it
    /// (`Sent::handoff`); else it is sent here, after every one published.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
        publish: bool,
        heap_sync: Option<u64>,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let pp_t = crate::prep_parts::start();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // What goes to the queue from here goes behind what was published.
        if !publish {
            wait_sent();
        }
        crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_t);
        let was_working = working(true);
        submitting(1, runs.len());
        #[cfg(feature = "diagnostics")]
        let ahead = Split::begin();
        #[cfg(feature = "diagnostics")]
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stage.next("submit: steps given to the card");
        let pp_t = crate::prep_parts::start();
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let mut own = if late {
            self.card_steps(runs, publish && off_line())
        } else {
            None
        };
        crate::prep_parts::stop_copy(crate::prep_parts::COPY_CARD_STEPS, pp_t);
        #[cfg(feature = "diagnostics")]
        ahead.part(12);
        stage.next("submit: waiting for flights it reads from");
        let pp_t = crate::prep_parts::start();
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none()
                        && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_t);
        #[cfg(feature = "diagnostics")]
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        // Renderer port #7 (from renderer patch #4): the round asked for when
        // the title submitted it, if that is known (`crate::port_journal`),
        // otherwise the enqueue-time `heap_sync` stamp (`SyncRounds`).
        let pp_t = crate::prep_parts::start();
        let heaps_on = crate::port_journal::on();
        let heaps_synced = match crate::port_journal::needed() {
            0 => crate::descriptor::begin_sync_heaps_for(heap_sync),
            mark => crate::descriptor::begin_sync_heaps_after(mark),
        };
        crate::prep_parts::stop(crate::prep_parts::Part::HeapSync, pp_t);
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list())
                    .chain(runs.iter().copied())
                    .collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts
            .iter()
            .map(|&n| n + usize::from(own.is_some()))
            .collect();
        stage.next("submit: the sweep");
        let pp_t = crate::prep_parts::start();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        crate::prep_parts::stop(crate::prep_parts::Part::SweepOther, pp_t);
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        // Diagnostics: where each list of `lists` starts and what it is, for
        // a timing run to time each on its own (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let mut marks: Vec<(usize, crate::copystat::Timed)> =
            Vec::with_capacity(2 * runs.len() + 3);
        let mut batch = Batch::default();
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // What the submission asks about and refreshes in front of its
        // steps, in one walk over them ([`one_walk`]).
        let pp_t = crate::prep_parts::start();
        let walked = (refresh_front() && one_walk()).then(|| batch.gather(runs, &parts));
        crate::prep_parts::stop_copy(crate::prep_parts::COPY_GATHER, pp_t);
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        let pp_watch = crate::prep_parts::start();
        if crate::watch::once() {
            let ranges: Vec<(usize, usize)> = match &walked {
                Some(walked) => walked.asked(),
                None => {
                    let mut spans: ByCopy<(usize, usize)> = ByCopy::default();
                    for list in runs {
                        for step in &list.deferred().copies {
                            if let Step::Refresh(shadow, address, len) = step
                                && shadow.asked_ahead()
                            {
                                let span = spans
                                    .entry(std::sync::Arc::as_ptr(shadow) as usize)
                                    .or_insert((*address, *address + *len));
                                *span = (span.0.min(*address), span.1.max(*address + *len));
                            }
                        }
                    }
                    spans.into_values().collect()
                }
            };
            #[cfg(feature = "diagnostics")]
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            stage.next("submit: asking the write watch");
            crate::watch::ask_once(&ranges);
            if crate::watch::guard_batch() && crate::watch::light() {
                stage.next("submit: guarding view memory ahead");
                crate::watch::guard_ahead(&guarded_refreshes(runs));
            }
            #[cfg(feature = "diagnostics")]
            split.part(0);
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind {
                stale_under_flights(runs)
            } else {
                Vec::new()
            };
            if !stale.is_empty() {
                crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
                let pp_wf = crate::prep_parts::start();
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &ranges);
                settled += settling.elapsed();
                crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
            } else {
                crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
            let pp_wf = crate::prep_parts::start();
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
            crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
        } else {
            crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
        }
        #[cfg(feature = "diagnostics")]
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        stage.next("submit: refreshes ahead of writes");
        let pp_copies = crate::prep_parts::start();
        if let Some(walked) = walked {
            batch.refresh_walked(walked);
        } else if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| {
                own.as_ref().is_some_and(|own| own.takes(list, i))
            });
        }
        stage.next("submit: the lists' steps");
        // Published, the lists' preludes are recorded by the sender; what
        // they do is decided here, in the order of the submissions.
        let preludes_off_line = publish && prelude_off_line();
        let mut preludes = Vec::new();
        let mut prelude_batch_work = Vec::new();
        let prelude_batch = if prelude_batch() {
            let mut plans = Vec::with_capacity(runs.len());
            for list in runs {
                let uploads = list.run_deferred(&mut batch, &air, |i| {
                    own.as_ref().is_some_and(|own| own.takes(list, i))
                });
                let plan = list.plan_prelude(&uploads);
                plans.push((plan, uploads));
            }
            crate::prep_parts::stop_copy(crate::prep_parts::COPY_PLANS, pp_copies);
            if preludes_off_line && prelude_offline_batch() {
                #[cfg_attr(not(feature = "diagnostics"), allow(clippy::unused_enumerate_index))]
                for (_run, (list, (plan, uploads))) in runs.iter().zip(plans).enumerate() {
                    firsts.push(lists.len());
                    if let Some(plan) = plan {
                        #[cfg(feature = "diagnostics")]
                        marks.push((lists.len(), crate::copystat::Timed::Prelude));
                        let slot = lists.len();
                        lists.push(None);
                        prelude_batch_work.push((
                            slot,
                            plan,
                            uploads.into_iter().map(|(u, _)| u).collect(),
                        ));
                    }
                    #[cfg(feature = "diagnostics")]
                    marks.push((
                        lists.len(),
                        match &own {
                            Some(own) if std::ptr::eq(own.list(), *list) => {
                                crate::copystat::Timed::Steps
                            }
                            _ => crate::copystat::Timed::Title(_run),
                        },
                    ));
                    lists.push(list.list.cast().ok());
                }
                None
            } else {
                let pp_pre = crate::prep_parts::start();
                let (pb, recorded_preludes) = match self.record_prelude_batch(runs, &plans) {
                    Some((pb, cmds)) => (Some(pb), cmds),
                    None => (None, vec![None; runs.len()]),
                };
                crate::prep_parts::stop(crate::prep_parts::Part::TexUpload, pp_pre);
                #[cfg_attr(not(feature = "diagnostics"), allow(clippy::unused_enumerate_index))]
                for (_run, (list, prelude)) in runs.iter().zip(recorded_preludes).enumerate() {
                    firsts.push(lists.len());
                    if let Some(prelude) = prelude {
                        #[cfg(feature = "diagnostics")]
                        marks.push((lists.len(), crate::copystat::Timed::Prelude));
                        lists.push(Some(prelude));
                    }
                    #[cfg(feature = "diagnostics")]
                    marks.push((
                        lists.len(),
                        match &own {
                            Some(own) if std::ptr::eq(own.list(), *list) => {
                                crate::copystat::Timed::Steps
                            }
                            _ => crate::copystat::Timed::Title(_run),
                        },
                    ));
                    lists.push(list.list.cast().ok());
                }
                pb
            }
        } else {
            crate::prep_parts::stop_copy(crate::prep_parts::COPY_PLANS, pp_copies);
            #[cfg_attr(not(feature = "diagnostics"), allow(clippy::unused_enumerate_index))]
            for (_run, list) in runs.iter().enumerate() {
                let pp_rd = crate::prep_parts::start();
                let uploads = list.run_deferred(&mut batch, &air, |i| {
                    own.as_ref().is_some_and(|own| own.takes(list, i))
                });
                crate::prep_parts::stop_copy(crate::prep_parts::COPY_DEFERRED, pp_rd);
                firsts.push(lists.len());
                let pp_pre = crate::prep_parts::start();
                if preludes_off_line && uploads.is_empty() {
                    if let Some(work) = list.prelude_work() {
                        #[cfg(feature = "diagnostics")]
                        marks.push((lists.len(), crate::copystat::Timed::Prelude));
                        lists.push(work.list.cast().ok());
                        preludes.push(work);
                    }
                } else if let Some(prelude) = list.prelude(&uploads) {
                    #[cfg(feature = "diagnostics")]
                    marks.push((lists.len(), crate::copystat::Timed::Prelude));
                    lists.push(Some(prelude));
                }
                crate::prep_parts::stop(crate::prep_parts::Part::TexUpload, pp_pre);
                #[cfg(feature = "diagnostics")]
                marks.push((
                    lists.len(),
                    match &own {
                        Some(own) if std::ptr::eq(own.list(), *list) => {
                            crate::copystat::Timed::Steps
                        }
                        _ => crate::copystat::Timed::Title(_run),
                    },
                ));
                lists.push(list.list.cast().ok());
            }
            None
        };
        let pp_tail = crate::prep_parts::start();
        batch.fill();
        stage.next("submit: the last refreshes");
        batch.flush();
        crate::watch::ask_once_end();
        #[cfg(feature = "diagnostics")]
        split.part(2);
        stage.next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(
                crate::copystat::C::SnapshotUs,
                snapshots.elapsed().as_micros() as u64,
            );
        }
        #[cfg(feature = "diagnostics")]
        split.part(3);
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        // (Published: the thread that sends it waits, for the flights it sent.)
        if flown && !publish && self.card_results_low() {
            crate::prep_parts::stop_copy(crate::prep_parts::COPY_TAIL, pp_tail);
            let pp_wf = crate::prep_parts::start();
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
            crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
        } else {
            crate::prep_parts::stop_copy(crate::prep_parts::COPY_TAIL, pp_tail);
        }
        let pp_card = crate::prep_parts::start();
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = declared_writes(runs);
        // Published: what goes up is taken here, before the next
        // submission's steps and refreshes write the CPU sides ([`send`]);
        // the list that sends it is recorded by the thread that sends.
        let (card, take) = if publish {
            (
                None,
                self.card_take(
                    &declared,
                    &picked,
                    Some(&mut *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner())),
                ),
            )
        } else {
            (self.card_before(&declared, &picked, flown), None)
        };
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        crate::prep_parts::stop_copy(crate::prep_parts::COPY_PLACED, pp_card);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            #[cfg(feature = "diagnostics")]
            marks.push((lists.len(), crate::copystat::Timed::Compare));
            lists.push(Some(check));
        }
        #[cfg(feature = "diagnostics")]
        split.part(4);
        if publish {
            // Its fence value now, under the lock: what is sent later, by
            // any thread, signals a higher one.
            *submitted += 1;
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(
                    list.deferred()
                        .texture_backs
                        .iter()
                        .map(crate::texback::Back::range),
                );
            }
            let writes = runs
                .iter()
                .flat_map(|l| l.deferred().writes.clone())
                .collect();
            SUBMISSION_US[0].fetch_add(
                started.elapsed().saturating_sub(settled).as_micros() as u64,
                Ordering::Relaxed,
            );
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let handoff = Handoff {
                number: this_submission,
                fence: *submitted,
                lists,
                firsts,
                parts,
                take,
                flown,
                heaps: heaps_synced,
                slots: own.as_mut().and_then(card_steps::Taken::slots),
                preludes,
                prelude_batch_work,
                present: None,
            };
            let sent = Sent {
                number: this_submission,
                card: None,
                back,
                own,
                prelude_batch,
                texture_back_ranges,
                writes,
                handoff: Some(Box::new(handoff)),
            };
            working(was_working);
            crate::prep_parts::flush_local();
            return Some((submitted, sent));
        }
        stage.next("submit: waiting for the heaps' records");
        let pp_wh = crate::prep_parts::start();
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        crate::port_journal::heaps_waited(heaps_began.elapsed().as_nanos() as u64, heaps_on);
        crate::prep_parts::stop(crate::prep_parts::Part::WaitHeap, pp_wh);
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        let pp_mw = crate::prep_parts::start();
        crate::descriptor::make_waiting();
        crate::prep_parts::stop(crate::prep_parts::Part::HeapSync, pp_mw);
        #[cfg(feature = "diagnostics")]
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            marks.iter_mut().for_each(|m| m.0 += 1);
            marks.insert(0, (0, crate::copystat::Timed::Other));
            marks.push((lists.len(), crate::copystat::Timed::Other));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists() {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            let cuts: Vec<usize> = parts
                .iter()
                .filter_map(|&n| firsts.get(n).copied())
                .collect();
            let pp_ecl = crate::prep_parts::start();
            // SAFETY: closed lists; the fence is ours.
            let signalled = unsafe {
                let mut from = 0;
                for to in cuts.into_iter().chain([lists.len()]) {
                    self.queue.ExecuteCommandLists(&lists[from..to]);
                    from = to;
                }
                self.queue.Signal(&self.fence, *submitted)
            };
            crate::prep_parts::stop(crate::prep_parts::Part::ExecuteCommandLists, pp_ecl);
            signaled(*submitted);
            awake::sent(&self.device);
            #[cfg(feature = "diagnostics")]
            crate::timeline::sent(sending, *submitted, stamp);
            self.card_sent();
            stage.next("submit: noting what is in the air");
            if let Err(e) = signalled {
                fail(format_args!(
                    "a submission sent ahead could not be followed by a signal ({e})"
                ));
            }
            #[cfg(feature = "diagnostics")]
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(
                    list.deferred()
                        .texture_backs
                        .iter()
                        .map(crate::texback::Back::range),
                );
            }
            let writes = runs
                .iter()
                .flat_map(|l| l.deferred().writes.clone())
                .collect();
            SUBMISSION_US[0].fetch_add(
                (prepared - started).saturating_sub(settled).as_micros() as u64,
                Ordering::Relaxed,
            );
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                prelude_batch,
                texture_back_ranges,
                writes,
                handoff: None,
            };
            working(was_working);
            crate::prep_parts::flush_local();
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        // (Each list on its own: a run's prelude, which brings its copies up
        // to date, apart from the run's commands; the compare apart from the
        // last run.)
        let groups: Vec<(&[Option<ID3D12CommandList>], crate::copystat::Timed)> = if timing() {
            marks
                .iter()
                .zip(marks.iter().skip(1).map(|m| m.0).chain([lists.len()]))
                .filter(|&(&(a, _), b)| a < b)
                .map(|(&(a, kind), b)| (&lists[a..b], kind))
                .collect()
        } else {
            vec![(&lists[..], crate::copystat::Timed::Other)]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [(&lists[..], ())];
        submitting(2, runs.len());
        for (_i, &(group, _kind)) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            let pp_ecl = crate::prep_parts::start();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                crate::prep_parts::stop(crate::prep_parts::Part::ExecuteCommandLists, pp_ecl);
                signaled(*submitted);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp);
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            // The list's time from its sending to the card's signal, by what
            // it is, and of a run's the part its noted commands account for.
            #[cfg(feature = "diagnostics")]
            if timing() {
                let wall = started.elapsed().as_micros() as u64;
                let mut noted = 0.0;
                if let crate::copystat::Timed::Title(run) = _kind {
                    // SAFETY: a plain query.
                    let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                    for (ms, op) in runs[run].slowest(frequency, usize::MAX) {
                        crate::copystat::command_took(&op, ms);
                        noted += ms;
                    }
                    for (op, c) in runs[run].counters() {
                        crate::copystat::command_counted(&op, &c);
                    }
                }
                crate::copystat::list_took(_kind, wall, (noted * 1e3) as u64);
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if let (true, crate::copystat::Timed::Title(i)) = (
                timing() && started.elapsed() > std::time::Duration::from_millis(50),
                _kind,
            ) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i]
                    .notes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .len();
                tracing::warn!(
                    ms = started.elapsed().as_millis(),
                    commands,
                    "slow host list"
                );
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (_i, started);
        }
        let _ = &firsts;
        #[cfg(feature = "diagnostics")]
        for run in runs {
            run.emu_hist_readback();
        }
        if let Some(pb) = prelude_batch {
            give_prelude_batch(this_submission, pb);
        }
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        crate::prep_parts::flush_local();
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| {
                    l.pipelines
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                })
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| {
                    l.pipelines
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                })
                .collect();
            tracing::warn!(
                ms = gpu.as_millis(),
                lists = runs.len(),
                ?pipelines,
                "slow host submission"
            );
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    let Some(line) = stopped_command(history, done, p.BreadcrumbCount) else {
                        plain = p.pNext;
                        continue;
                    };
                    text.push_str(&line);
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null())
                            .then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast())
                                .to_string_lossy()
                                .into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n)
                            .map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&n)?
                            .2
                            .upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(
                        Option<()>,
                        Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>,
                    )> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run
                        .map(|r| r.notes.clone())
                        .or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run
                        .map(|r| r.pipelines.clone())
                        .or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: STAMPS,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The pipeline statistics heap and its read-back buffer (`VICTORY_PIPE_STATS=1`, timing on).
    #[cfg(feature = "diagnostics")]
    fn pstats(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        static ON: OnceLock<bool> = OnceLock::new();
        if !timing() || !*ON.get_or_init(|| crate::switch::on("VICTORY_PIPE_STATS")) {
            return None;
        }
        self.pstats
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(PSTATS) * 88,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
                                Count: PSTATS,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The pipeline counters of each noted draw (after the list ran): note text and
    /// `D3D12_QUERY_DATA_PIPELINE_STATISTICS` as 11 words.
    #[cfg(feature = "diagnostics")]
    fn counters(&self) -> Vec<(String, [u64; 11])> {
        let marks = self
            .pstat_notes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .clone();
        let (Some((_, back)), false) = (self.pstats(), marks.is_empty()) else {
            return Vec::new();
        };
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer the finished list resolved into.
        unsafe {
            if back
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: marks.len() * 88,
                    }),
                    Some(&mut data),
                )
                .is_err()
            {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<[u64; 11]>(), marks.len());
            let out = marks
                .iter()
                .zip(s)
                .filter_map(|(&at, &c)| Some((notes.get(at as usize)?.0.clone(), c)))
                .collect();
            back.Unmap(0, None);
            out
        }
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: (count + 1) * 8,
        };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (
                    ticks as f64 * 1e3 / frequency.max(1) as f64,
                    notes[i].0.chars().take(300).collect(),
                )
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// Ensures `bufs.slots[slot]` is in `UNORDERED_ACCESS` on this list.
    pub(crate) fn emu_slot_to_uav(&self, slot: usize, bufs: &MeshEmuBuffers) {
        self.emu_slots_to_uav_batch(1u16 << slot, bufs);
    }

    /// Ensures `bufs.meta_buf` (`metas[0]` in Ping-Pong mode) is in `UNORDERED_ACCESS`.
    pub(crate) fn emu_meta_to_uav(&self, bufs: &MeshEmuBuffers) {
        let prev = self.emu_meta_indirect.fetch_and(!1u8, Ordering::Relaxed);
        if prev & 1 != 0 {
            // SAFETY: open list with live DEFAULT-heap mesh emulation meta buffer.
            unsafe {
                self.list.ResourceBarrier(&[transition(
                    &bufs.meta_buf,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
        }
    }

    /// Prepares one Ping-Pong bank (`bank` in `0..2`) for CS dispatches WITHOUT
    /// touching the sibling bank (`bank ^ 1`), allowing Polaris to overlap
    /// Bank `bank` compute shaders with Bank `bank ^ 1` graphics draws.
    pub(crate) fn emu_begin_bank(&self, bank: usize, compact_slots: usize, bufs: &MeshEmuBuffers) {
        let Some(ref pp) = bufs.pingpong else {
            self.emu_begin_batch(compact_slots, bufs);
            return;
        };
        let b = bank & 1;
        let sbit = 1u16 << b;
        let mbit = 1u8 << b;
        let bank_srv = (self.emu_in_srv.load(Ordering::Relaxed) & sbit) != 0;
        let meta_ind = (self.emu_meta_indirect.load(Ordering::Relaxed) & mbit) != 0;
        let bank_res = &pp.banks[b].0;
        let meta_res = &pp.metas[b].0;
        if compact_slots == 0 {
            let mut barriers = Vec::with_capacity(2);
            if bank_srv {
                barriers.push(transition(
                    bank_res,
                    emu_read_state(),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
            if meta_ind {
                barriers.push(transition(
                    meta_res,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
            if !barriers.is_empty() {
                #[cfg(feature = "diagnostics")]
                self.note_timing(|| "emubank_begin barrier".to_owned());
                // SAFETY: open list with live Ping-Pong bank/meta resources.
                unsafe { self.list.ResourceBarrier(&barriers) };
                self.emu_in_srv.fetch_and(!sbit, Ordering::Relaxed);
                self.emu_meta_indirect.fetch_and(!mbit, Ordering::Relaxed);
            }
            return;
        }
        let mut barriers = Vec::with_capacity(2);
        if bank_srv {
            barriers.push(transition(
                bank_res,
                emu_read_state(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
        }
        let meta_before = if meta_ind {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        };
        barriers.push(transition(
            meta_res,
            meta_before,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        let copy_bytes = ((compact_slots as u64) * EMU_META_STRIDE).min(pp.meta_bytes);
        #[cfg(feature = "diagnostics")]
        self.note_timing(|| "emubank_begin copy".to_owned());
        // SAFETY: open list with live Ping-Pong bank, meta, and UPLOAD meta_init.
        unsafe {
            self.list.ResourceBarrier(&barriers);
            self.list
                .CopyBufferRegion(meta_res, 0, &pp.meta_init, 0, copy_bytes);
            self.list.ResourceBarrier(&[transition(
                meta_res,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        self.emu_in_srv.fetch_and(!sbit, Ordering::Relaxed);
        self.emu_meta_indirect.fetch_and(!mbit, Ordering::Relaxed);
        self.keep(&pp.meta_init);
        self.keep(meta_res);
    }

    /// Transitions one Ping-Pong bank (`bank` in `0..2`) from `UNORDERED_ACCESS`
    /// to `emu_read_state()` (and optionally its paired meta buffer to
    /// `INDIRECT_ARGUMENT`) in ONE single `ResourceBarrier`.
    pub(crate) fn emu_bank_to_srv(
        &self,
        bank: usize,
        meta_to_indirect: bool,
        bufs: &MeshEmuBuffers,
    ) {
        let Some(ref pp) = bufs.pingpong else {
            return;
        };
        let b = bank & 1;
        let sbit = 1u16 << b;
        let mbit = 1u8 << b;
        let need_bank = (self.emu_in_srv.load(Ordering::Relaxed) & sbit) == 0;
        let need_meta =
            meta_to_indirect && (self.emu_meta_indirect.load(Ordering::Relaxed) & mbit) == 0;
        if !need_bank && !need_meta {
            return;
        }
        let mut barriers = Vec::with_capacity(2);
        if need_bank {
            barriers.push(transition(
                &pp.banks[b].0,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                emu_read_state(),
            ));
        }
        if need_meta {
            barriers.push(transition(
                &pp.metas[b].0,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
        }
        #[cfg(feature = "diagnostics")]
        self.note_timing(|| "emubank_srv barrier".to_owned());
        // SAFETY: open list with live Ping-Pong bank/meta resources.
        unsafe { self.list.ResourceBarrier(&barriers) };
        if need_bank {
            self.emu_in_srv.fetch_or(sbit, Ordering::Relaxed);
        }
        if need_meta {
            self.emu_meta_indirect.fetch_or(mbit, Ordering::Relaxed);
        }
    }

    /// Transitions any Ping-Pong `packed_metas[0..2]` left in `INDIRECT_ARGUMENT`
    /// back to `UNORDERED_ACCESS` before `open_batch` binds them as root UAVs.
    pub(crate) fn emu_packed_metas_to_uav(&self, bufs: &MeshEmuBuffers) {
        let Some(ref pp) = bufs.pingpong else {
            return;
        };
        let meta = self.emu_meta_indirect.load(Ordering::Relaxed);
        let mut barriers = Vec::with_capacity(2);
        let mut clear = 0u8;
        for b in 0..2usize {
            let bit = 1u8 << (b + 2);
            if (meta & bit) != 0 {
                barriers.push(transition(
                    &pp.packed_metas[b].0,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                clear |= bit;
            }
        }
        if !barriers.is_empty() {
            #[cfg(feature = "diagnostics")]
            self.note_timing(|| "emubank_begin barrier".to_owned());
            // SAFETY: open list with live Ping-Pong packed_metas resources.
            unsafe { self.list.ResourceBarrier(&barriers) };
            self.emu_meta_indirect.fetch_and(!clear, Ordering::Relaxed);
        }
    }

    /// Prepares one Ping-Pong bank (`bank` in `0..2`) and its paired
    /// `packed_metas[bank]` for `@mesh_packed_idx=1` CS dispatches without
    /// running `CopyBufferRegion` (`SOURCE_8_FAST` initializes each slot directly).
    pub(crate) fn emu_begin_bank_packed_idx(&self, bank: usize, bufs: &MeshEmuBuffers) {
        let Some(ref pp) = bufs.pingpong else {
            return;
        };
        let b = bank & 1;
        let sbit = 1u16 << b;
        let pbit = 1u8 << (b + 2);
        let bank_srv = (self.emu_in_srv.load(Ordering::Relaxed) & sbit) != 0;
        let pmeta_ind = (self.emu_meta_indirect.load(Ordering::Relaxed) & pbit) != 0;
        let mut barriers = Vec::with_capacity(2);
        if bank_srv {
            barriers.push(transition(
                &pp.banks[b].0,
                emu_read_state(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
        }
        if pmeta_ind {
            barriers.push(transition(
                &pp.packed_metas[b].0,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
        }
        if !barriers.is_empty() {
            #[cfg(feature = "diagnostics")]
            self.note_timing(|| "emubank_begin barrier".to_owned());
            // SAFETY: open list with live Ping-Pong bank/packed_meta resources.
            unsafe { self.list.ResourceBarrier(&barriers) };
            if bank_srv {
                self.emu_in_srv.fetch_and(!sbit, Ordering::Relaxed);
            }
            if pmeta_ind {
                self.emu_meta_indirect.fetch_and(!pbit, Ordering::Relaxed);
            }
        }
    }

    /// Transitions one Ping-Pong bank (`bank` in `0..2`) from `UNORDERED_ACCESS`
    /// to `emu_read_state()` and its paired `packed_metas[bank]` from
    /// `UNORDERED_ACCESS` to `INDIRECT_ARGUMENT` in one `ResourceBarrier`.
    pub(crate) fn emu_bank_to_srv_packed_idx(&self, bank: usize, bufs: &MeshEmuBuffers) {
        let Some(ref pp) = bufs.pingpong else {
            return;
        };
        let b = bank & 1;
        let sbit = 1u16 << b;
        let pbit = 1u8 << (b + 2);
        let need_bank = (self.emu_in_srv.load(Ordering::Relaxed) & sbit) == 0;
        let need_pmeta = (self.emu_meta_indirect.load(Ordering::Relaxed) & pbit) == 0;
        if !need_bank && !need_pmeta {
            return;
        }
        let mut barriers = Vec::with_capacity(2);
        if need_bank {
            barriers.push(transition(
                &pp.banks[b].0,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                emu_read_state(),
            ));
        }
        if need_pmeta {
            barriers.push(transition(
                &pp.packed_metas[b].0,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
        }
        #[cfg(feature = "diagnostics")]
        self.note_timing(|| "emubank_srv barrier".to_owned());
        // SAFETY: open list with live Ping-Pong bank/packed_meta resources.
        unsafe { self.list.ResourceBarrier(&barriers) };
        if need_bank {
            self.emu_in_srv.fetch_or(sbit, Ordering::Relaxed);
        }
        if need_pmeta {
            self.emu_meta_indirect.fetch_or(pbit, Ordering::Relaxed);
        }
    }

    /// Prepares the legacy separate-slot mesh emulation ring at the start of a
    /// batched wave.
    pub(crate) fn emu_begin_batch(&self, compact_slots: usize, bufs: &MeshEmuBuffers) {
        let cur = self.emu_in_srv.load(Ordering::Relaxed);
        let meta_ind = (self.emu_meta_indirect.load(Ordering::Relaxed) & 1) != 0;
        if compact_slots == 0 {
            let mut barriers =
                Vec::with_capacity(cur.count_ones() as usize + usize::from(meta_ind));
            for (i, (buf, _)) in bufs.slots.iter().enumerate() {
                if cur & (1u16 << i) != 0 {
                    barriers.push(transition(
                        buf,
                        emu_read_state(),
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                }
            }
            if meta_ind {
                barriers.push(transition(
                    &bufs.meta_buf,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
            if !barriers.is_empty() {
                // SAFETY: open list with live DEFAULT-heap mesh emulation buffers.
                unsafe { self.list.ResourceBarrier(&barriers) };
                self.emu_in_srv.store(0, Ordering::Relaxed);
                self.emu_meta_indirect.fetch_and(!1u8, Ordering::Relaxed);
            }
            return;
        }
        let mut barriers = Vec::with_capacity(cur.count_ones() as usize + 1);
        for (i, (buf, _)) in bufs.slots.iter().enumerate() {
            if cur & (1u16 << i) != 0 {
                barriers.push(transition(
                    buf,
                    emu_read_state(),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
        }
        let meta_before = if meta_ind {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        };
        barriers.push(transition(
            &bufs.meta_buf,
            meta_before,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        let copy_bytes = ((compact_slots as u64) * EMU_META_STRIDE).min(bufs.meta_bytes);
        // SAFETY: open list with live DEFAULT `meta_buf` and UPLOAD `meta_init_buf`.
        unsafe {
            self.list.ResourceBarrier(&barriers);
            self.list
                .CopyBufferRegion(&bufs.meta_buf, 0, &bufs.meta_init_buf, 0, copy_bytes);
            self.list.ResourceBarrier(&[transition(
                &bufs.meta_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        self.emu_in_srv.store(0, Ordering::Relaxed);
        self.emu_meta_indirect.fetch_and(!1u8, Ordering::Relaxed);
        self.keep(&bufs.meta_init_buf);
        self.keep(&bufs.meta_buf);
    }

    /// Transitions all slots set in `mask` that are still in `UNORDERED_ACCESS`
    /// to `emu_read_state()` (and optionally `meta_buf` to `INDIRECT_ARGUMENT`)
    /// in a single batched `ResourceBarrier`.
    pub(crate) fn emu_slots_to_srv_batch(
        &self,
        mask: u16,
        meta_to_indirect: bool,
        bufs: &MeshEmuBuffers,
    ) {
        let cur = self.emu_in_srv.load(Ordering::Relaxed);
        let need = mask & !cur;
        let need_meta =
            meta_to_indirect && (self.emu_meta_indirect.load(Ordering::Relaxed) & 1) == 0;
        if need == 0 && !need_meta {
            return;
        }
        let mut barriers = Vec::with_capacity(need.count_ones() as usize + usize::from(need_meta));
        for (i, (buf, _)) in bufs.slots.iter().enumerate() {
            if need & (1u16 << i) != 0 {
                barriers.push(transition(
                    buf,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    emu_read_state(),
                ));
            }
        }
        if need_meta {
            barriers.push(transition(
                &bufs.meta_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
        }
        if !barriers.is_empty() {
            #[cfg(feature = "diagnostics")]
            self.note_timing(|| "emubank_srv barrier".to_owned());
            // SAFETY: open list with live DEFAULT-heap mesh emulation buffers.
            unsafe { self.list.ResourceBarrier(&barriers) };
            self.emu_in_srv.store(cur | need, Ordering::Relaxed);
            if need_meta {
                self.emu_meta_indirect.fetch_or(1u8, Ordering::Relaxed);
            }
        }
    }

    /// Transitions all slots set in `mask` that are currently in
    /// `emu_read_state()` back to `UNORDERED_ACCESS` in a single
    /// batched `ResourceBarrier`.
    pub(crate) fn emu_slots_to_uav_batch(&self, mask: u16, bufs: &MeshEmuBuffers) {
        let cur = self.emu_in_srv.load(Ordering::Relaxed);
        let need = cur & mask;
        if need == 0 {
            return;
        }
        let mut barriers = Vec::with_capacity(need.count_ones() as usize);
        for (i, (buf, _)) in bufs.slots.iter().enumerate() {
            if need & (1u16 << i) != 0 {
                barriers.push(transition(
                    buf,
                    emu_read_state(),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
        }
        if !barriers.is_empty() {
            // SAFETY: open list with live DEFAULT-heap mesh emulation buffers.
            unsafe { self.list.ResourceBarrier(&barriers) };
            self.emu_in_srv.store(cur & !need, Ordering::Relaxed);
        }
    }

    /// Restores any mesh emulation ring slots / Ping-Pong banks left in
    /// `emu_read_state()` and meta buffers left in `INDIRECT_ARGUMENT` back to
    /// `UNORDERED_ACCESS` before closing the command list.
    pub(crate) fn emu_slots_restore(&self) {
        let srv = self.emu_in_srv.load(Ordering::Relaxed);
        let meta = self.emu_meta_indirect.load(Ordering::Relaxed);
        if (srv != 0 || meta != 0)
            && let Some(bufs) = host().and_then(|h| h.mesh_emu_buffers())
        {
            if let Some(ref pp) = bufs.pingpong {
                let mut barriers = Vec::with_capacity(6);
                for b in 0..2usize {
                    if srv & (1u16 << b) != 0 {
                        barriers.push(transition(
                            &pp.banks[b].0,
                            emu_read_state(),
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                    }
                    if meta & (1u8 << b) != 0 {
                        barriers.push(transition(
                            &pp.metas[b].0,
                            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                    }
                    if meta & (1u8 << (b + 2)) != 0 {
                        barriers.push(transition(
                            &pp.packed_metas[b].0,
                            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                    }
                }
                if !barriers.is_empty() {
                    #[cfg(feature = "diagnostics")]
                    self.note_timing(|| "epilogue_emu restore".to_owned());
                    // SAFETY: open list restoring Ping-Pong banks & metas to UAV before close.
                    unsafe { self.list.ResourceBarrier(&barriers) };
                }
                self.emu_in_srv.store(0, Ordering::Relaxed);
                self.emu_meta_indirect.store(0, Ordering::Relaxed);
            } else {
                self.emu_begin_batch(0, bufs);
            }
        }
    }

    pub(crate) fn close(&self) {
        let _pp = crate::prep_parts::Scope::plain(crate::prep_parts::Part::RecClose);
        let _closing = crate::timeline::span("closing a host list");
        self.twins_to_depth();
        self.emu_slots_restore();
        self.textures_back();
        let scratch = self
            .indirect_args
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.batches_common();
        self.card_budget_out();
        // (`@coming_at_submit=1`: the submission takes them, not the close:
        // the thread that recorded the list goes on to the next one.)
        if !crate::live_off!(
            crate::switch::LiveFlag::ComingAtSubmit,
            "VICTORY_COMING_AT_SUBMIT"
        ) {
            self.take_coming();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count =
                (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list
                    .ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.pstats() {
            let mut m = self.pstat_notes.lock().unwrap_or_else(|e| e.into_inner());
            let n = m.0.len() as u32;
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                if std::mem::take(&mut m.1) {
                    self.list
                        .EndQuery(heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, n - 1);
                }
                if n > 0 {
                    self.list.ResolveQueryData(
                        heap,
                        D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
                        0,
                        n,
                        back,
                        0,
                    );
                }
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        // The next list may record into its allocator ([`take_allocator`]).
        if let Some(slot) = self
            .allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            slot.closed();
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(
        &self,
        work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static,
    ) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps.
    fn take_coming(&self) {
        self.take_coming_at(false);
    }

    /// As [`HostList::take_coming`], where the list is submitted
    /// (`@coming_at_submit=1` left them to it; nothing if they were put
    /// among the steps already).
    pub(crate) fn coming_for_submit(&self) {
        self.take_coming_at(true);
    }

    fn take_coming_at(&self, at_submit: bool) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take()
        else {
            return;
        };
        let found = {
            let _pp = crate::prep_parts::Scope::plain(crate::prep_parts::Part::RecCloseWait);
            coming.wait(at_submit)
        };
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        deferred.copies.splice(
            at..at,
            found.into_iter().map(|(shadow, from, to)| {
                Step::Refresh(shadow, from as usize, (to - from) as usize)
            }),
        );
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self.forget();
        // Its prelude's allocator: the prelude ran with its last submission
        // (with the pool let go here; without it reset when next recorded).
        if allocator_pool() {
            *self
                .prelude_allocator
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }
        // SAFETY: the list is not executing; what its allocator holds ran.
        let reset = (|| unsafe {
            let slot = begin_recording(
                &host().ok_or_else(windows::core::Error::empty)?.device,
                &self.allocator,
            )?;
            self.list.Reset(&slot.allocator, None)
        })();
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        #[cfg(feature = "diagnostics")]
        self.note_timing(|| "list_prelude setup".to_owned());
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::ResetNs,
            started.elapsed().as_nanos() as u64,
        );
    }

    /// For a closed list whose submissions have all run, kept idle: what a
    /// reset lets go, and its allocators are let go (with the pool). Its next
    /// reset takes one ([`HostList::reset`]); until then it must not run
    /// ([`HostList::parked`]). Whether it was parked (not without the pool).
    pub(crate) fn park(&self) -> bool {
        if !allocator_pool() {
            return false;
        }
        self.forget();
        for slot in [&self.allocator, &self.prelude_allocator] {
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        true
    }

    /// Whether the list gave its allocator back ([`HostList::park`]): it is
    /// closed and empty, and running it would run what its old allocator
    /// holds now, another list's commands.
    pub(crate) fn parked(&self) -> bool {
        self.allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
    }

    /// The prelude's allocator, its recording begun ([`begin_recording`]),
    /// and its list, made when the list first needs one. The caller records,
    /// closes, then [`Slot::closed`].
    fn prelude_parts(&self) -> Option<(std::sync::Arc<Slot>, ID3D12GraphicsCommandList)> {
        let device = &host()?.device;
        let list = self
            .prelude
            .get_or_init(|| make_prelude_list(device, &self.prelude_allocator))
            .clone()?;
        let slot = begin_recording(device, &self.prelude_allocator).ok()?;
        Some((slot, list))
    }

    /// What a reset lets go of the list's recording, not its D3D12 objects.
    fn forget(&self) {
        self.use_id.store(next_epoch(), Ordering::Relaxed);
        self.title_written_epoch();
        self.changed_something();
        self._alive.used();
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if crate::live_off!(crate::switch::LiveFlag::ResetReuse, "VICTORY_RESET_REUSE") {
            self.deferred().clear_reuse();
        } else {
            *self.deferred() = Deferred::default();
        }
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.emu_in_srv.store(0, Ordering::Relaxed);
        self.emu_meta_indirect.store(0, Ordering::Relaxed);
        self.vrs_rate.store(0, Ordering::Relaxed);
        self.uav_dirty.store(true, Ordering::Relaxed);
        self.work_dirty.store(true, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        self.indirects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.emu_hist_compact
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        #[cfg(feature = "diagnostics")]
        {
            *self.pstat_notes.lock().unwrap_or_else(|e| e.into_inner()) = (Vec::new(), false);
        }
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            let left = std::mem::take(&mut args.1);
            let mut buffers = std::mem::take(&mut args.0);
            drop(args);
            if clamp_pool() {
                let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
                if slot.as_ref().is_some_and(|(_, cap)| *cap == clamp_bytes())
                    && let Some((buf, _)) = slot.take()
                {
                    buffers.push(buf);
                }
            }
            if left == 0 {
                give_batch_buffers(buffers);
            }
        }
    }

    /// Marks that GPU work (even read-only draws/clears/copies) was recorded on this list.
    pub(crate) fn mark_gpu_work(&self) {
        self.work_dirty.store(true, Ordering::Relaxed);
    }

    /// Marks that a shader/UAV write may have occurred on this list.
    pub(crate) fn mark_uav_dirty(&self) {
        self.uav_dirty.store(true, Ordering::Relaxed);
        self.work_dirty.store(true, Ordering::Relaxed);
    }

    /// Clears pending UAV and GPU work dirty flags after a global UAV barrier.
    pub(crate) fn clear_gpu_dirty(&self) {
        self.uav_dirty.store(false, Ordering::Relaxed);
        self.work_dirty.store(false, Ordering::Relaxed);
    }

    /// Sets Tier-1 hardware Variable Rate Shading on this list when the host
    /// adapter supports `D3D12_VARIABLE_SHADING_RATE_TIER_1` or higher.
    /// Zero-cost no-op on GPUs without HW VRS (Polaris, Pascal) or when
    /// `rate` is already bound on this list.
    /// CREDITS: xSavunBeyHD/Nextena commit 4ad8d05 (GPL-3).
    pub(crate) fn set_vrs_rate(&self, rate: D3D12_SHADING_RATE) {
        if host_vrs_tier() == 0 {
            return;
        }
        let encoded = rate.0 as u8;
        if self.vrs_rate.load(Ordering::Relaxed) == encoded {
            return;
        }
        if let Ok(list5) = self.list.cast::<ID3D12GraphicsCommandList5>() {
            // SAFETY: open command list on a Tier 1+ VRS device; combiners null for Tier 1.
            unsafe { list5.RSSetShadingRate(rate, None) };
            self.vrs_rate.store(encoded, Ordering::Relaxed);
        }
    }

    /// Whether a shader/UAV write may need ordering.
    pub(crate) fn uav_dirty(&self) -> bool {
        self.uav_dirty.load(Ordering::Relaxed)
    }

    /// Whether any GPU work was recorded since the last global UAV barrier.
    pub(crate) fn work_dirty(&self) -> bool {
        self.work_dirty.load(Ordering::Relaxed)
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// This list recorded a step that writes title memory (`defer_copy`,
    /// `defer`, `place_copy`, or `forget`), invalidating cached CBV snapshots
    /// and content-addressed CBV tables.
    pub(crate) fn title_written_epoch(&self) {
        self.title_epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::title_written_epoch`].
    pub(crate) fn title_epoch(&self) -> u64 {
        self.title_epoch.load(Ordering::Relaxed)
    }

    pub(crate) fn use_id(&self) -> u64 {
        self.use_id.load(Ordering::Relaxed)
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        #[cfg(feature = "diagnostics")]
        self.note_timing(|| "twin_plane pass".to_owned());
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        #[cfg(feature = "diagnostics")]
        self.note_timing(|| "twin_copy depth".to_owned());
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if crate::texback::wanted(resource) {
            self.register_texture_back(resource);
        }
    }

    /// A draw or clear writes title render target `resource`: if it is the
    /// phone camera's photo target ([`crate::texback::render_target_wanted`]),
    /// the list copies it when it closes. The title's CPU encodes the photo
    /// from that texture's title memory.
    pub(crate) fn render_target_written(&self, resource: crate::object::This) {
        if crate::texback::render_target_wanted(resource) {
            self.register_texture_back(resource);
        }
    }

    fn register_texture_back(&self, resource: crate::object::This) {
        let mut deferred = self.deferred();
        if !deferred
            .back_wanted
            .iter()
            .any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Before the list closes: the textures it wrote that are copied back go
    /// into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        if !wanted.is_empty() {
            #[cfg(feature = "diagnostics")]
            self.note_timing(|| "epilogue_texback copy".to_owned());
        }
        for target in wanted {
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            self.changed_something();
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. For
    /// Of [`HostList::prelude`] when `uploads` is empty, decided at
    /// submission and recorded on the sender thread ([`PreludeWork::record`]).
    fn prelude_work(&self) -> Option<PreludeWork> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        if barriers.is_empty() && syncs.is_empty() {
            return None;
        }
        let Some((allocator, list)) = self.prelude_parts() else {
            fail(format_args!("no host list for a state prelude"));
        };
        Some(PreludeWork {
            allocator,
            list,
            to_copy,
            syncs,
            barriers,
        })
    }

    /// Plans the transitions, depth/twin syncs, and aliasing barriers needed
    /// before this list runs, updating global texture/twin states in submission
    /// order.
    fn plan_prelude(
        &self,
        uploads: &[(crate::texture::PreludeUpload, bool)],
    ) -> Option<PreludePlan> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        if syncs.is_empty() && uploads.is_empty() {
            barriers.reserve(states.len().min(32));
            for (_, &(first, last, ref copy)) in states.iter() {
                let real = copy.state.swap(last, Ordering::Relaxed);
                if real != first {
                    barriers.push(transition(
                        &copy.texture,
                        host_state(real),
                        host_state(first),
                    ));
                }
            }
        } else {
            let mut copying: ByCopy<u32> = std::collections::HashMap::with_capacity_and_hasher(
                (syncs.len() * 2 + uploads.len()).max(4),
                Default::default(),
            );
            for (depth, twin, colour) in &syncs {
                let (from, to) = if *colour {
                    (depth, &twin.colour)
                } else {
                    (&twin.colour, depth)
                };
                for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                    let key = std::sync::Arc::as_ptr(texture) as usize;
                    let real = texture.state.load(Ordering::Relaxed);
                    copying.insert(key, state);
                    if real != state {
                        to_copy.push(transition(
                            &texture.texture,
                            host_state(real),
                            host_state(state),
                        ));
                        if !states.contains_key(&key) {
                            barriers.push(transition(
                                &texture.texture,
                                host_state(state),
                                host_state(real),
                            ));
                        }
                    }
                }
            }
            for (upload, first_upload) in uploads {
                let copy = &upload.copy;
                let key = std::sync::Arc::as_ptr(copy) as usize;
                // A texture cut from a block may lie where another did: what the card
                // holds of that one is done with before the first upload into this one.
                if crate::pool::on() && *first_upload && crate::pool::is_placed(&copy.texture) {
                    aliasing.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Aliasing: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_ALIASING_BARRIER {
                                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                                    // SAFETY: a borrowed pointer the barrier never releases.
                                    pResourceAfter: unsafe {
                                        std::mem::transmute_copy(&copy.texture)
                                    },
                                },
                            ),
                        },
                    });
                }
                let real = copying
                    .get(&key)
                    .copied()
                    .unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
                if real != COPY_DEST {
                    to_copy.push(transition(
                        &copy.texture,
                        host_state(real),
                        host_state(COPY_DEST),
                    ));
                    copying.insert(key, COPY_DEST);
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &copy.texture,
                            host_state(COPY_DEST),
                            host_state(real),
                        ));
                    }
                } else {
                    copying.insert(key, COPY_DEST);
                }
            }
            barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
                let real = copy.state.swap(*last, Ordering::Relaxed);
                let real = copying.get(key).copied().unwrap_or(real);
                (real != *first)
                    .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
            }));
        }
        if barriers.is_empty() && syncs.is_empty() && uploads.is_empty() {
            return None;
        }
        Some(PreludePlan {
            aliasing,
            to_copy,
            syncs,
            barriers,
        })
    }

    /// Transitions the textures this list uses from their real states to the
    /// states it starts in, and updates their real states to what it leaves
    /// them in (`None` if none needs changing); if the list uses a depth-buffer
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. For
    /// title-written textures refreshed on this submission (`uploads`), it
    /// records `CopyTextureRegion` right before the list runs.
    fn prelude(
        &self,
        uploads: &[(crate::texture::PreludeUpload, bool)],
    ) -> Option<ID3D12CommandList> {
        let PreludePlan {
            aliasing,
            to_copy,
            syncs,
            barriers,
        } = self.plan_prelude(uploads)?;
        let Some((allocator, list)) = self.prelude_parts() else {
            fail(format_args!("no host list for a state prelude"));
        };
        let list = &list;
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live.
        let recorded = unsafe {
            (|| {
                list.Reset(&allocator.allocator, None)?;
                if !aliasing.is_empty() {
                    list.ResourceBarrier(&aliasing);
                }
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                for (upload, _) in uploads {
                    upload.record(self, list);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })()
        };
        allocator.closed();
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// Notes an internal/auxiliary GPU command ONLY when `VICTORY_GPU_TIMING=1`
    /// is active (diagnostics builds). Zero overhead in normal DRED runs.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_timing(&self, what: impl FnOnce() -> String) {
        if timing() {
            self.note(what, None);
        }
    }

    /// One-frame GPU readback of `(clamped_gx, index_count)` for every indirect
    /// emulated mesh draw in a batch (`VICTORY_EMU_HISTOGRAM=1`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn emu_hist_record(
        &self,
        meta_res: &ID3D12Resource,
        any_compact: bool,
        entries: &[(&ID3D12Resource, u64, Option<u64>)],
    ) {
        const MAX_ENTRIES: usize = 2048;
        let Some(rb) = self
            .emu_hist
            .get_or_init(|| {
                let device = &host()?.device;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: (MAX_ENTRIES * 8) as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut buf: Option<ID3D12Resource> = None;
                // SAFETY: plain readback buffer creation.
                unsafe {
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut buf,
                        )
                        .ok()?;
                }
                buf
            })
            .as_ref()
        else {
            return;
        };
        let mut flags = self
            .emu_hist_compact
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let base = flags.len();
        let take = entries.len().min(MAX_ENTRIES.saturating_sub(base));
        if take == 0 {
            return;
        }
        let mut to_copy = Vec::with_capacity(8);
        let mut to_ind = Vec::with_capacity(8);
        let mut seen = Vec::with_capacity(8);
        if any_compact {
            let raw = meta_res.as_raw() as usize;
            seen.push(raw);
            to_copy.push(transition(
                meta_res,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
            to_ind.push(transition(
                meta_res,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
        }
        for &(bounded, _, _) in &entries[..take] {
            let raw = bounded.as_raw() as usize;
            if !seen.contains(&raw) {
                seen.push(raw);
                to_copy.push(transition(
                    bounded,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ));
                to_ind.push(transition(
                    bounded,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                ));
            }
        }
        // SAFETY: open list, live buffers in INDIRECT_ARGUMENT, readback buffer in COPY_DEST.
        unsafe {
            self.list.ResourceBarrier(&to_copy);
            for (k, &(bounded, gx_off, meta_off)) in entries[..take].iter().enumerate() {
                let dst_off = ((base + k) * 8) as u64;
                self.list.CopyBufferRegion(rb, dst_off, bounded, gx_off, 4);
                if let Some(m_off) = meta_off {
                    self.list
                        .CopyBufferRegion(rb, dst_off + 4, meta_res, m_off, 4);
                    flags.push(true);
                } else {
                    flags.push(false);
                }
            }
            self.list.ResourceBarrier(&to_ind);
        }
    }

    /// Reads back any recorded `emu_hist` entries after this list finishes on the GPU.
    #[cfg(feature = "diagnostics")]
    fn emu_hist_readback(&self) {
        let flags = {
            let mut g = self
                .emu_hist_compact
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if g.is_empty() {
                return;
            }
            std::mem::take(&mut *g)
        };
        let Some(rb) = self.emu_hist.get().and_then(|o| o.as_ref()) else {
            return;
        };
        let n = flags.len();
        let range = D3D12_RANGE {
            Begin: 0,
            End: n * 8,
        };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: finished list readback buffer.
        let pairs: Vec<(u32, Option<u32>)> = unsafe {
            if rb.Map(0, Some(&range), Some(&mut ptr)).is_err() {
                return;
            }
            let raw = std::slice::from_raw_parts(ptr.cast::<[u32; 2]>(), n);
            let out: Vec<(u32, Option<u32>)> = raw
                .iter()
                .zip(flags)
                .map(|(&[gx, idx], compact)| (gx, compact.then_some(idx)))
                .collect();
            rb.Unmap(0, None);
            out
        };
        EMU_HIST_ACC
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(pairs);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() {
                if at < STAMPS - 1 {
                    // SAFETY: an open list and our query heap.
                    unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
                } else if at == STAMPS - 1 {
                    tracing::warn!(
                        stamps = STAMPS,
                        "host list hit timestamp query cap; trailing commands unattributed"
                    );
                }
            }
            let what = what();
            if let Some((heap, _)) = self.pstats() {
                let mut m = self.pstat_notes.lock().unwrap_or_else(|e| e.into_inner());
                let n = m.0.len() as u32;
                let draw = matches!(
                    what.split(' ').next(),
                    Some("emulated" | "draw" | "indexed" | "indirect" | "emudirect")
                );
                // SAFETY: an open list and our query heap.
                unsafe {
                    if std::mem::take(&mut m.1) {
                        self.list
                            .EndQuery(heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, n - 1);
                    }
                    if draw && n < PSTATS {
                        self.list
                            .BeginQuery(heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, n);
                        m.0.push(at);
                        m.1 = true;
                    }
                }
            }
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list
                    .SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(
                crate::copystat::C::NoteNs,
                started.elapsed().as_nanos() as u64,
            );
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
            && self
                .twins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(
        &self,
        pipeline: usize,
        name: &str,
        kind: u32,
        count: u32,
        user: &[u32],
    ) {
        if dred_on() || dred_light() {
            self.indirects
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(
        &self,
        name: &str,
        pso: &ID3D12PipelineState,
        root: &ID3D12RootSignature,
    ) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written();
        self.title_written_epoch();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    pub(crate) fn defer_constants(
        &self,
        dst: *mut u8,
        src: *const u8,
        len: usize,
        slot: (usize, u32),
    ) {
        self.deferred().copies.push(Step::Fill(
            dst as usize,
            src as usize,
            len,
            Some(card_steps::FillTo::Slot(slot.0, slot.1)),
        ));
    }

    /// Registers `alias` as sharing the constant upload of `primary` so
    /// `card_steps` redirects `alias` too if a GPU flight wrote the source
    /// (`@cbv_dedup=1`).
    pub(crate) fn defer_constant_alias(&self, primary: (usize, u32), alias: (usize, u32)) {
        self.deferred()
            .cbv_aliases
            .entry(primary)
            .or_default()
            .push(alias);
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(
        &self,
        buffer: &ID3D12Resource,
        dst: *mut u8,
        src: *const u8,
        len: usize,
    ) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Batched [`HostList::defer_refresh`]: queues all heap-pass refreshes
    /// under one lock without cloning `Arc<Shadow>` (`@heap_pass_lite=1`).
    pub(crate) fn defer_refreshes(&self, refreshes: Vec<crate::host::aside::Refresh>) {
        let mut deferred = self.deferred();
        deferred.refreshed.reserve(refreshes.len());
        deferred.copies.reserve(refreshes.len());
        for (shadow, from, to) in refreshes {
            if shadow.in_place() {
                continue;
            }
            let len = (to - from).min(shadow.left(from)) as usize;
            if len == 0 {
                continue;
            }
            let key = (std::sync::Arc::as_ptr(&shadow) as usize, from as usize, len);
            if deferred.refreshed.insert(key) {
                deferred
                    .copies
                    .push(Step::Refresh(shadow, from as usize, len));
            }
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.gpu_written.insert(key) || !declare_once() {
            deferred
                .copies
                .push(Step::GpuWrite(shadow.clone(), address, len));
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(
        &self,
        buffer: ID3D12Resource,
        dst: *mut u8,
        [row, rows, pitch]: [usize; 3],
    ) {
        self.deferred()
            .backs
            .push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        // With `VICTORY_UPLOAD_RESIDENT=1` these list-scoped staging buffers
        // are created resident directly without `MakeResident()` kernel stalls.
        let (buffer, data) = if card_steps::stage() > 1 {
            if upload_resident() {
                host.shared_buffer_local(size)?
            } else {
                host.shared_buffer(size)?
            }
        } else {
            host.upload_buffer(size)?
        };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        Some((unsafe { buffer.GetGPUVirtualAddress() } + at, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + at;
        Some((buffer, gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, buffer) = (
            s.chunks[s.current].0.data,
            s.chunks[s.current].0.buffer.clone(),
        );
        let at = s.used;
        s.used += len;
        Some((buffer, at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self
            .card_budget
            .get_or_init(|| self.make_card_budget())
            .as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest, packed_ovf) = (
                    words.add(3).read_volatile(),
                    words.add(4).read_volatile(),
                    words.add(5).read_volatile(),
                );
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                BUDGET_NOTES[2].fetch_add(u64::from(packed_ovf), Ordering::Relaxed);
                for k in 0..6 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.copies.push(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The host `ID3D12Resource` backing `self.budget()` (after `budget()` has
    /// initialized it), for targeted per-resource UAV barriers.
    pub(crate) fn budget_resource(&self) -> Option<ID3D12Resource> {
        if let Some(card) = self.card_budget.get().and_then(|c| c.as_ref()) {
            return Some(card.clone());
        }
        self.budget
            .get()
            .and_then(|b| b.as_ref())
            .map(|(b, _)| b.clone())
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16, 20].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 4, card, 4, 20);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let min_bytes = clamp_bytes();
        let needed = size.max(min_bytes);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let (buffer, alloc) = if clamp_pool() && needed == min_bytes {
            (take_batch_buffer(min_bytes)?, min_bytes)
        } else {
            let alloc = prev
                .saturating_mul(2)
                .max(needed)
                .next_multiple_of(64 << 10);
            let made = host()?.uav_buffer(alloc)?;
            name(&made, || format!("indirect arguments {alloc:#x}"));
            (made, alloc)
        };
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let per_buf = batches_a_buffer();
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / per_buf) as usize, args.1 % per_buf);
        if buffer == args.0.len() {
            let size = u64::from(per_buf * JOBS * SLOT);
            let made = take_batch_buffer(size)?;
            args.0.push(made);
        }
        args.1 += 1;
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(batches_a_buffer()) as usize;
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| {
                transition(
                    b,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                )
            })
            .collect();
        if !barriers.is_empty() {
            #[cfg(feature = "diagnostics")]
            self.note_timing(|| "epilogue_common barrier".to_owned());
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        #[cfg(feature = "diagnostics")]
        self.note_timing(|| "epilogue_common barrier".to_owned());
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    ///
    /// With `VICTORY_KEEP_DEDUP=1` (`@keep_dedup=1`, live, default OFF),
    /// deduplicates by raw COM pointer before `QueryInterface` / `AddRef` /
    /// `Vec::push` (eliminating tens of thousands of redundant ref-count ops
    /// per frame and on reset).
    pub(crate) fn keep(&self, object: &impl Interface) {
        if crate::live_off!(crate::switch::LiveFlag::KeepDedup, "VICTORY_KEEP_DEDUP") {
            let raw = object.as_raw() as usize;
            let mut deferred = self.deferred();
            if !deferred.kept_seen.insert(raw) {
                return;
            }
            if let Ok(object) = object.cast::<windows::core::IUnknown>() {
                deferred.kept.push(object);
            }
            return;
        }
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Keeps the objects of an emulated indirect mesh draw alive in one
    /// `Deferred` lock (deduplicated by raw COM pointer under `@keep_dedup=1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn keep_emu_mesh(
        &self,
        bounded: &ID3D12Resource,
        out_buf: &ID3D12Resource,
        meta_buf: &ID3D12Resource,
        cs_pso: &ID3D12PipelineState,
        cs_root: &ID3D12RootSignature,
        disp_sig: &ID3D12CommandSignature,
        draw_sig: &ID3D12CommandSignature,
    ) {
        let dedup = crate::live_off!(crate::switch::LiveFlag::KeepDedup, "VICTORY_KEEP_DEDUP");
        let mut deferred = self.deferred();
        macro_rules! push_one {
            ($obj:expr) => {
                if !dedup || deferred.kept_seen.insert($obj.as_raw() as usize) {
                    deferred.kept.push($obj.clone().into());
                }
            };
        }
        push_one!(bounded);
        push_one!(out_buf);
        push_one!(meta_buf);
        push_one!(cs_pso);
        push_one!(cs_root);
        push_one!(disp_sig);
        push_one!(draw_sig);
    }

    pub(crate) fn keep_emu_mesh_direct(
        &self,
        out_buf: &ID3D12Resource,
        meta_buf: &ID3D12Resource,
        cs_pso: &ID3D12PipelineState,
        cs_root: &ID3D12RootSignature,
        draw_sig: Option<&ID3D12CommandSignature>,
    ) {
        let dedup = crate::live_off!(crate::switch::LiveFlag::KeepDedup, "VICTORY_KEEP_DEDUP");
        let mut deferred = self.deferred();
        macro_rules! push_one {
            ($obj:expr) => {
                if !dedup || deferred.kept_seen.insert($obj.as_raw() as usize) {
                    deferred.kept.push($obj.clone().into());
                }
            };
        }
        push_one!(out_buf);
        push_one!(meta_buf);
        push_one!(cs_pso);
        push_one!(cs_root);
        if let Some(sig) = draw_sig {
            push_one!(sig);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.title_written();
        drop(deferred);
        self.title_written_epoch();
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(
        &self,
        from: usize,
        len: usize,
        work: impl Fn() + Send + 'static,
    ) {
        self.deferred()
            .copies
            .push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted and records its upload on the prelude if changed, keeping
    /// both staging and host texture alive until the list is reset.
    pub(crate) fn defer_texture(&self, upload: crate::texture::PreludeUpload) {
        self.deferred().copies.push(Step::Texture(upload));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]). Returns the textures whose host copies must be
    /// uploaded on this list's prelude, paired with whether it is their first
    /// upload.
    fn run_deferred(
        &self,
        batch: &mut Batch,
        air: &[(usize, usize)],
        taken: impl Fn(usize) -> bool,
    ) -> Vec<(crate::texture::PreludeUpload, bool)> {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        let mut textures: Vec<crate::texture::PreludeUpload> = Vec::new();
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    if !batch.due.is_empty() {
                        batch.refresh_textures();
                    }
                    batch.title_written();
                    crate::port::copied(dst, src, len);
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // Raise the heap-sync floor *after* the copy lands in
                    // title memory so any round satisfying it sees the bytes.
                    if crate::descriptor::in_shader_heap(dst, len) {
                        crate::port_journal::prep_wrote();
                    }
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    crate::port::filled(src, len);
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    let free =
                        !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    let titles = !free && p.titles(air);
                    batch.fill();
                    if free || titles {
                        if !batch.due.is_empty() {
                            batch.refresh_textures();
                        }
                        batch.title_written();
                    }
                    if !free && !titles {
                        place::left_to_landing(p.dst, p.len);
                    }
                    if titles {
                        static TAKEN: std::sync::atomic::AtomicU64 =
                            std::sync::atomic::AtomicU64::new(0);
                        let n = TAKEN.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_power_of_two() {
                            tracing::info!(
                                n,
                                dst = format_args!("{:#x}", p.dst),
                                src = format_args!("{:#x}", p.src),
                                len = p.len,
                                "a copy at its place taken for the title's own under flights' declared writes (VICTORY_PLACED_TITLE)"
                            );
                        }
                    }
                    if let Some(bytes) = p.prepare(free, titles) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    // Raise the floor after `prepare` wrote title memory (non-free
                    // placed copies land via GPU copy-back and raise the floor there).
                    if (free || titles) && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::port_journal::prep_wrote();
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    batch.fill();
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if matches!(step, Step::Run(_)) {
                        if !batch.due.is_empty() {
                            batch.refresh_textures();
                        }
                        batch.title_written();
                    }
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    if matches!(step, Step::Run(_)) {
                        // (It may write anywhere, a heap's records too;
                        // raise the floor after `work()` wrote title memory.)
                        crate::port_journal::prep_wrote();
                        // It wrote title memory, where is not known here: the
                        // submission's one asking ends, later refreshes ask anew.
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(upload) => {
                    if batch.texture_due(&upload.staging) {
                        batch.due.push(upload.staging.clone());
                    }
                    textures.push(upload.clone());
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
            SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        }
        // Finish refreshing any textures not already refreshed in `refresh_front`
        // (or invalidated by a title write), then claim the ones whose staging
        // buffer changed so `self.prelude` uploads them on this exact submission.
        batch.refresh_textures();
        let mut uploads = Vec::new();
        for upload in textures {
            if let Some(first_upload) = upload.finish_refresh() {
                uploads.push((upload, first_upload));
            }
        }
        uploads
    }
}

mod rest;
pub(crate) use rest::*;
