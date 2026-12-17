//! The title's distance values given while it runs: lines `@small_cull=`,
//! `@lod_scale=` and `@veh_cut=` of the file `VICTORY_SKIP_FILE` names.
//!
//! The launcher's quality patches (`VICTORY_PATCH`) turn the title's
//! settings function into `mov dword [value], imm`: each settings round
//! writes the launcher's constant again, so a write of the value alone (what
//! the mod menu did from outside) was undone within about a second (12-08:
//! the memory still read 3.5 after the menu set small object culling). Here
//! the engine writes both the value and the patched constant, checking the
//! patched instruction's first bytes first. Without the patch only the value
//! is written (the title's own settings round may put its value back).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};

/// Where the title's main image is mapped (set by the HLE runtime).
static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records the title's main image base; values given before it are applied now.
pub fn set_title_base(base: usize) {
    TITLE_BASE.store(base, Relaxed);
    for tune in &TUNES {
        let bits = tune.given.load(Relaxed);
        if bits != NONE {
            apply(tune, f32::from_bits(bits));
        }
    }
    if WORLD_WANTED.load(Relaxed) {
        apply_world(base);
    }
}

const NONE: u32 = u32::MAX;

struct Tune {
    /// The live line's name (`@<name>=<value>`).
    name: &'static str,
    /// The title's value (image offset).
    value: usize,
    /// The patched constant (image offset) and the patched instruction's
    /// first bytes, which must be there before the constant is written.
    imm: usize,
    head_at: usize,
    head: &'static [u8],
    /// Accepted range.
    min: f32,
    max: f32,
    /// The value last given (bits; `NONE`: none).
    given: AtomicU32,
}

static TUNES: [Tune; 3] = [
    // Small object culling: lower = more small objects drawn (launcher 7.0).
    Tune {
        name: "small_cull",
        value: 0x684984c,
        imm: 0x2243657,
        head_at: 0x2243651,
        head: &[0xc7, 0x05, 0xf1, 0x61, 0x60, 0x04],
        min: 0.0,
        max: 16.0,
        given: AtomicU32::new(NONE),
    },
    // Object detail distance (LOD scale; launcher 0.05).
    Tune {
        name: "lod_scale",
        value: 0xa15e200,
        imm: 0x224360b,
        head_at: 0x224360f,
        head: &[0x89, 0x05, 0xeb, 0xab, 0xf1, 0x07],
        min: 0.01,
        max: 4.0,
        given: AtomicU32::new(NONE),
    },
    // Vehicle detail cut (launcher 3.0).
    Tune {
        name: "veh_cut",
        value: 0x8fe0850,
        imm: 0x2243726,
        head_at: 0x2243720,
        head: &[0xc7, 0x05, 0x26, 0xd1, 0xd9, 0x06],
        min: 0.0,
        max: 8.0,
        given: AtomicU32::new(NONE),
    },
];

/// Reads the lines `@small_cull=`, `@lod_scale=`, `@veh_cut=`, and the world
/// LOD multipliers `@w_skyline=`, `@w_objects=`, `@w_vehicles=`, `@w_lights=`
/// of `text` and writes a value that changed. A line taken out leaves the last
/// value.
pub(crate) fn read_live(text: &str) {
    for tune in &TUNES {
        let prefix = tune.name;
        let given = text.lines().find_map(|l| {
            l.trim()
                .strip_prefix('@')?
                .strip_prefix(prefix)?
                .strip_prefix('=')?
                .trim()
                .parse::<f32>()
                .ok()
        });
        let Some(v) = given.filter(|v| v.is_finite() && (tune.min..=tune.max).contains(v)) else {
            continue;
        };
        if tune.given.swap(v.to_bits(), Relaxed) == v.to_bits() {
            continue;
        }
        apply(tune, v);
    }
    read_world_live(text);
}

// The title computes 32 LOD scales once a frame at 0xa15e100 (stores at
// 0x3e579f5..0x3e57a75). Its last store is redirected to a small RWX cave
// that multiplies the block by a 32-float table (1.0 = untouched), then jumps
// back to 0x3e57a7d. Addresses and code layout follow rx580/modmenu.
const LOD_STORE: usize = 0x3e57a75;
const LOD_BACK: usize = 0x3e57a7d;
const LOD_BLOCK: usize = 0xa15e100;
const LOD_STORE_TO: usize = 0xa15e128;
const LOD_STORE_BYTES: [u8; 8] = [0xc5, 0xfa, 0x11, 0x35, 0xab, 0x66, 0x30, 0x06];

const WORLD_ROWS: [(&str, &[usize]); 7] = [
    ("w_skyline", &[29]),
    ("w_objects", &[0, 11, 12, 13, 14, 15, 16, 17]),
    ("w_vehicles", &[7]),
    ("w_lights", &[1, 2]),
    ("w_groupb", &[3, 4, 5, 6, 8, 9, 10]),
    ("w_groupd", &[18, 19, 20, 21, 22, 23, 24, 25]),
    ("w_groupe", &[26, 27, 28, 30, 31]),
];

static WORLD_LOD: [AtomicU32; 32] = [const { AtomicU32::new(0x3f80_0000) }; 32];
static WORLD_WANTED: AtomicBool = AtomicBool::new(false);
static LOD_CAVE: AtomicUsize = AtomicUsize::new(0);
static WORLD_WARNED: AtomicBool = AtomicBool::new(false);
static WORLD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn read_world_live(text: &str) {
    let mut changed = false;
    let mut requested = false;
    for (name, indices) in WORLD_ROWS {
        let given = text.lines().find_map(|l| {
            l.trim()
                .strip_prefix('@')?
                .strip_prefix(name)?
                .strip_prefix('=')?
                .trim()
                .parse::<f32>()
                .ok()
        });
        let Some(v) = given.filter(|v| v.is_finite()) else {
            continue;
        };
        requested = true;
        let bits = v.clamp(0.0001, 4.0).to_bits();
        for &idx in indices {
            if WORLD_LOD[idx].swap(bits, Relaxed) != bits {
                changed = true;
            }
        }
    }
    if !requested {
        return;
    }
    let first = !WORLD_WANTED.swap(true, Relaxed);
    if !changed && !first {
        return;
    }
    let base = TITLE_BASE.load(Relaxed);
    let applied = base != 0 && apply_world(base);
    tracing::info!(
        skyline = f32::from_bits(WORLD_LOD[29].load(Relaxed)),
        objects = f32::from_bits(WORLD_LOD[0].load(Relaxed)),
        vehicles = f32::from_bits(WORLD_LOD[7].load(Relaxed)),
        lights = f32::from_bits(WORLD_LOD[1].load(Relaxed)),
        groupb = f32::from_bits(WORLD_LOD[3].load(Relaxed)),
        groupd = f32::from_bits(WORLD_LOD[18].load(Relaxed)),
        groupe = f32::from_bits(WORLD_LOD[26].load(Relaxed)),
        applied,
        "world LOD multipliers given (@w_skyline, @w_objects, @w_vehicles, @w_lights, @w_groupb, @w_groupd, @w_groupe)"
    );
}

fn world_table() -> [u8; 128] {
    let mut bytes = [0u8; 128];
    for (i, slot) in WORLD_LOD.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&slot.load(Relaxed).to_le_bytes());
    }
    bytes
}

fn apply_world(base: usize) -> bool {
    let _guard = WORLD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut cave = LOD_CAVE.load(Relaxed);
    if cave == 0 && !install_world_hook(base) {
        if !WORLD_WARNED.swap(true, Relaxed) {
            tracing::warn!("world LOD hook not installed; @w_* lines have no effect");
        }
        return false;
    }
    cave = LOD_CAVE.load(Relaxed);
    if cave == 0 {
        return false;
    }
    let table = world_table();
    // SAFETY: `cave + 0x80` is the 128-byte scale table of our RWX cave (or
    // the mod menu's cave with the same layout).
    unsafe { std::ptr::copy_nonoverlapping(table.as_ptr(), (cave + 0x80) as *mut u8, table.len()) };
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    true
}

fn install_world_hook(base: usize) -> bool {
    let store = base + LOD_STORE;
    // SAFETY: the base was validated by the caller as the mapped title image.
    let cur = unsafe { std::slice::from_raw_parts(store as *const u8, 8) };
    if cur[0] == 0xe9 {
        let rel = i32::from_le_bytes([cur[1], cur[2], cur[3], cur[4]]) as isize;
        let cave = store.wrapping_add_signed(5 + rel);
        if cave != 0 {
            LOD_CAVE.store(cave, Relaxed);
            tracing::info!(
                cave = format_args!("{cave:#x}"),
                "world LOD hook already present; using it"
            );
            return true;
        }
        return false;
    }
    if cur != LOD_STORE_BYTES.as_slice() {
        return false;
    }
    let Some(cave) = alloc_cave_near(base) else {
        return false;
    };
    let code = world_cave_code(base, cave);
    if code.len() > 0x80 {
        return false;
    }
    let table = world_table();
    // SAFETY: the freshly allocated RWX cave holds code at +0 and the table at
    // +0x80; FlushInstructionCache publishes the code before the jump is set.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), cave as *mut u8, code.len());
        std::ptr::copy_nonoverlapping(table.as_ptr(), (cave + 0x80) as *mut u8, table.len());
        flush_icache(cave, code.len());
    }
    let rel = cave.wrapping_sub(store + 5) as isize;
    if i32::try_from(rel).is_err() {
        return false;
    }
    let mut jump = [0xe9u8, 0, 0, 0, 0, 0x90, 0x90, 0x90];
    jump[1..5].copy_from_slice(&(rel as i32).to_le_bytes());
    // SAFETY: `store` is the verified title store instruction.
    if !unsafe { write_executable(store, &jump) } {
        return false;
    }
    LOD_CAVE.store(cave, Relaxed);
    tracing::info!(cave = format_args!("{cave:#x}"), "world LOD hook installed");
    true
}

fn alloc_cave_near(base: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    let try_at = |a: usize| -> Option<usize> {
        // SAFETY: a fresh page request; success is freed with the process.
        let p = unsafe {
            VirtualAlloc(
                a as *const core::ffi::c_void,
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        (!p.is_null()).then_some(p as usize)
    };
    let start = base.checked_add(0x1000_0000)?;
    let mut a = (start + 0xffff) & !0xffff;
    let end = base.checked_add(0x6000_0000)?;
    while a < end {
        if let Some(p) = try_at(a) {
            return Some(p);
        }
        a = a.checked_add(0x10000)?;
    }
    let floor = base.saturating_sub(0x6000_0000);
    let mut a = base.saturating_sub(0x10000) & !0xffff;
    while a > floor {
        if let Some(p) = try_at(a) {
            return Some(p);
        }
        a = a.saturating_sub(0x10000);
    }
    None
}

fn world_cave_code(base: usize, cave: usize) -> Vec<u8> {
    fn rip(c: &mut Vec<u8>, cave: usize, op: &[u8], target: usize) {
        let end = cave + c.len() + op.len() + 4;
        c.extend_from_slice(op);
        let rel = (target as isize - end as isize) as i32;
        c.extend_from_slice(&rel.to_le_bytes());
    }
    let mut c = Vec::with_capacity(128);
    rip(&mut c, cave, &[0xc5, 0xfa, 0x11, 0x35], base + LOD_STORE_TO);
    for k in 0..4 {
        rip(
            &mut c,
            cave,
            &[0xc5, 0xfc, 0x10, 0x05],
            base + LOD_BLOCK + 32 * k,
        );
        rip(
            &mut c,
            cave,
            &[0xc5, 0xfc, 0x59, 0x05],
            cave + 0x80 + 32 * k,
        );
        rip(
            &mut c,
            cave,
            &[0xc5, 0xfc, 0x11, 0x05],
            base + LOD_BLOCK + 32 * k,
        );
    }
    let end = cave + c.len() + 5;
    c.push(0xe9);
    let rel = ((base + LOD_BACK) as isize - end as isize) as i32;
    c.extend_from_slice(&rel.to_le_bytes());
    c
}

fn flush_icache(at: usize, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: publishing code we just wrote.
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), at as *const core::ffi::c_void, len);
    }
}

unsafe fn write_executable(at: usize, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    let mut old = 0u32;
    // SAFETY: a title code page; protection is restored after the copy.
    unsafe {
        if VirtualProtect(
            at as *const core::ffi::c_void,
            bytes.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as *const core::ffi::c_void, bytes.len(), old, &mut old);
    }
    flush_icache(at, bytes.len());
    true
}

fn apply(tune: &Tune, v: f32) {
    let base = TITLE_BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    let bytes = v.to_le_bytes();
    // SAFETY: offsets inside the title's mapped image; the head is compared
    // before code is written, and the code page is made writable for the write.
    let patched = unsafe { write_code_if(base + tune.head_at, tune.head, base + tune.imm, &bytes) };
    let value = unsafe { write_data(base + tune.value, &bytes) };
    tracing::info!(
        name = tune.name,
        value = v,
        value_written = value,
        constant_written = patched,
        "title value given while it runs (@{}): constant_written=false means the launcher's patch is not there and the title may put its own value back",
        tune.name
    );
}

#[cfg(windows)]
unsafe fn write_code_if(head_at: usize, head: &[u8], at: usize, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    // SAFETY: the caller's offsets are inside the mapped image.
    let found = unsafe { std::slice::from_raw_parts(head_at as *const u8, head.len()) };
    if found != head {
        return false;
    }
    let mut old = 0u32;
    // SAFETY: a page of the mapped image; protection restored after.
    unsafe {
        if VirtualProtect(
            at as *const _,
            bytes.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as *const _, bytes.len(), old, &mut old);
    }
    true
}

#[cfg(windows)]
unsafe fn write_data(at: usize, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery,
    };
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: query only.
    let n = unsafe {
        VirtualQuery(
            at as *const _,
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if n == 0 || info.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0 {
        return false;
    }
    // SAFETY: a writable page of the title's image (checked above); a 4-byte value.
    unsafe {
        std::ptr::write_volatile(at as *mut [u8; 4], [bytes[0], bytes[1], bytes[2], bytes[3]])
    };
    true
}
