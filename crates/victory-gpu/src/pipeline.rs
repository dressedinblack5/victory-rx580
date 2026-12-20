//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// Its part in the light probe (`crate::lightprobe`).
    #[cfg(windows)]
    pub(crate) probe: Option<crate::lightprobe::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
}

impl Shader {
    /// Raw console DXBC container bytes for this shader.
    #[cfg(windows)]
    pub(crate) fn container(&self) -> &[u8] {
        &self.container
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    let (shared, fresh) = match shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
    {
        std::collections::hash_map::Entry::Occupied(e) => (e.get().clone(), false),
        std::collections::hash_map::Entry::Vacant(v) => {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let shared = Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute")
                    .then(|| crate::ambient::role(bytes))
                    .flatten(),
                #[cfg(windows)]
                probe: crate::lightprobe::on()
                    .then(|| crate::lightprobe::role(bytes))
                    .flatten(),
                #[cfg(windows)]
                translated: OnceLock::new(),
            });
            (v.insert(shared.clone()).clone(), true)
        }
    };
    drop(shaders);
    #[cfg(windows)]
    if fresh {
        index_programs(&shared);
    }
    shared
}

/// How many bytes of a program's code a pipeline-cache slot's code range is
/// compared by after its first 24 name it: enough to tell two programs with
/// an alike prologue apart.
#[cfg(windows)]
const PROBE: usize = 64;

/// The stage a native program is of, by the name the pipeline's shaders use.
#[cfg(windows)]
fn stage_name(stage: victory_shader::HwStage) -> Option<&'static str> {
    use victory_shader::HwStage;
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Ms => Some("mesh"),
        HwStage::Cs => Some("compute"),
        _ => None,
    }
}

/// A native program of a container seen, by the first 24 bytes of its code.
#[cfg(windows)]
struct Candidate {
    shader: Arc<Shader>,
    stage: Option<&'static str>,
    /// Its code's first [`PROBE`] bytes.
    head: Vec<u8>,
}

/// The candidate among a prefix's `(stage, code head)` pairs that `stage`
/// and `probe` best name: one of `stage` first, then the head sharing the
/// longest run of bytes with `probe`; the first on a tie. A prefix that
/// names one program only returns it whatever the stage.
#[cfg(any(windows, test))]
fn pick_candidate(
    candidates: &[(Option<&'static str>, &[u8])],
    stage: &str,
    probe: &[u8],
) -> Option<usize> {
    candidates
        .iter()
        .enumerate()
        .max_by_key(|(i, (s, head))| {
            let common = head.iter().zip(probe).take_while(|(a, b)| a == b).count();
            (*s == Some(stage), common, std::cmp::Reverse(*i))
        })
        .map(|(i, _)| i)
}

/// Native programs by the 24-byte prefix of their code: a pipeline-cache
/// record names its programs by that prefix, the first bytes of the FSSM
/// code block that the record's code block repeats
/// (docs/pipeline-cache.md). A list per prefix: two programs can share one,
/// and the stage and the bytes after the prefix tell them apart.
#[cfg(windows)]
static PREFIXES: Mutex<Option<HashMap<[u8; 24], Vec<Candidate>>>> = Mutex::new(None);

/// Files `shared`'s native programs under their code prefixes.
#[cfg(windows)]
fn index_programs(shared: &Arc<Shader>) {
    use victory_shader::{Container, FourCC};
    let Ok(container) = Container::parse(&shared.container) else {
        return;
    };
    let Some(part) = container
        .part(FourCC::DXIL)
        .or(container.part(FourCC::ACCC))
    else {
        return;
    };
    let Ok(programs) = victory_shader::native_programs(part.data) else {
        return;
    };
    let mut prefixes = PREFIXES.lock().unwrap_or_else(|e| e.into_inner());
    let prefixes = prefixes.get_or_insert_with(HashMap::new);
    for program in programs {
        if program.code.len() < 24 {
            continue;
        }
        let mut prefix = [0u8; 24];
        prefix.copy_from_slice(&program.code[..24]);
        let stage = stage_name(program.stage);
        let head = program.code[..program.code.len().min(PROBE)].to_vec();
        let candidates = prefixes.entry(prefix).or_default();
        if candidates
            .iter()
            .any(|c| Arc::ptr_eq(&c.shader, shared) && c.stage == stage)
        {
            continue;
        }
        candidates.push(Candidate {
            shader: shared.clone(),
            stage,
            head,
        });
    }
}

/// The container whose native program starts with `prefix`: `stage` and the
/// code's bytes from `probe` pick among those filed under the prefix.
#[cfg(windows)]
fn by_prefix(prefix: &[u8; 24], stage: &str, probe: &[u8]) -> Option<Arc<Shader>> {
    let prefixes = PREFIXES.lock().unwrap_or_else(|e| e.into_inner());
    let candidates = prefixes.as_ref()?.get(prefix)?;
    let heads: Vec<_> = candidates
        .iter()
        .map(|c| (c.stage, c.head.as_slice()))
        .collect();
    let i = pick_candidate(&heads, stage, probe)?;
    Some(candidates[i].shader.clone())
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let (done, w32_form) = {
                    let _translation = crate::timeline::span("pipeline: translate a shader");
                    victory_shader::emit::take_last_cs_form();
                    let r = translate(&self.container);
                    (r, victory_shader::emit::take_last_cs_form())
                };
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(
                        t.host.dxil.len() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                match &done {
                    Ok(t) => {
                        if let Some(wave32_form) = w32_form {
                            tracing::info!(
                                stage = self.stage,
                                hash = %self.hash,
                                user_data = t.host.user_data.len(),
                                samplers = t.host.samplers.len(),
                                wave32_form,
                                "shader translated"
                            );
                        } else {
                            tracing::info!(
                                stage = self.stage,
                                hash = %self.hash,
                                user_data = t.host.user_data.len(),
                                samplers = t.host.samplers.len(),
                                "shader translated"
                            );
                        }
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => {
            Some(cs.threads)
        }
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Ok(Translated {
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this)
        && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(
            why,
            "the ray-tracing structure builder rests for this frame and the next: its stages run all or none"
        );
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b
        .pipelines
        .iter()
        .filter(|p| !make::now(p))
        .map(|p| make::hashes(p))
        .collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name().is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            })
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// Whether it is left out ([`is_skipped`]): the reading that was
    /// answered for, and the answer in the lowest four bits.
    #[cfg(windows)]
    skip: std::sync::atomic::AtomicU32,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
        #[cfg(windows)]
        crate::hang_guard::first_bound(shader.stage, &shader.hash);
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines a draw or dispatch is waiting on (not the background ones).
#[cfg(windows)]
pub(crate) fn wanted() -> u64 {
    make::wanted()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Genuine non-skip drops accumulated for the once-per-minute release log
/// (excludes intentional `skip.txt` and RT-builder-off skips).
#[cfg(windows)]
static REAL_DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Records a genuine (non-skip) draw/dispatch/indirect drop with its exact
/// cause (`no pipeline set`, `being made`, `translate failed`, `host refused PSO`,
/// or `fallback` + shader hashes when a host PSO exists).
#[cfg(windows)]
pub(crate) fn note_real_drop(this: This, fallback: &'static str) {
    let why = if this.is_null() {
        "no pipeline set".to_owned()
    } else {
        let p = pipeline(this);
        make::missing(&p.host).unwrap_or_else(|| format!("{fallback}: {}", make::hashes(&p.host)))
    };
    let mut map = REAL_DROPS.lock().unwrap_or_else(|e| e.into_inner());
    let entries = map.get_or_insert_with(HashMap::new);
    if entries.len() < 256 || entries.contains_key(&why) {
        *entries.entry(why).or_default() += 1;
    }
}

/// Drains accumulated genuine drop reasons, sorted most-frequent first.
#[cfg(windows)]
pub(crate) fn take_real_drops() -> Vec<(String, u64)> {
    let drops = REAL_DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The 16-digit shader hashes in `value` (the lines that begin with `#`
/// left out), separated by anything else, and one frame in how many each
/// runs in: none (0), or what the last line `%<2..15>` above it says (`%0`:
/// none again). Of a hash named twice the less it runs counts.
#[cfg(windows)]
fn parse_skip_hashes(value: &str) -> HashMap<String, u32> {
    let mut all = HashMap::new();
    let mut every = 0;
    for line in value.lines().map(str::trim) {
        if line.starts_with('#') {
            continue;
        }
        if let Some(n) = line.strip_prefix('%') {
            every = n
                .trim()
                .parse()
                .ok()
                .filter(|n| (2..=15).contains(n))
                .unwrap_or(0);
            continue;
        }
        let words = line.split(|c: char| !c.is_ascii_alphanumeric());
        for hash in words.filter(|w| w.len() == 16 && w.bytes().all(|b| b.is_ascii_hexdigit())) {
            let e = all.entry(hash.to_ascii_lowercase()).or_insert(every);
            *e = if *e == 0 || every == 0 {
                0
            } else {
                every.max(*e)
            };
        }
    }
    all
}

/// The shaders whose draws and dispatches are left out, and which reading of
/// them this is (counted up with every change; 0: none was ever asked for).
/// `VICTORY_SKIP_PIPELINES=<hash,hash>`, and with `VICTORY_SKIP_FILE=<path>`
/// the hashes in that file, looked at twice a second while the title runs.
#[cfg(windows)]
static SKIPS: std::sync::RwLock<Option<HashMap<String, u32>>> = std::sync::RwLock::new(None);
#[cfg(windows)]
static SKIPS_READ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(windows)]
fn skips_read() -> u32 {
    static BEGUN: std::sync::Once = std::sync::Once::new();
    BEGUN.call_once(|| {
        let mut fixed =
            parse_skip_hashes(&std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default());
        for (hash, every) in crate::hang_guard::banned() {
            fixed.entry(hash).or_insert(every);
        }
        let file = std::env::var_os("VICTORY_SKIP_FILE").filter(|v| !v.is_empty());
        if fixed.is_empty() && file.is_none() {
            return;
        }
        let set = move |text: &str| {
            let mut all = fixed.clone();
            all.extend(parse_skip_hashes(text));
            crate::ambient::read_live(text);
            crate::resource::read_live_max(text);
            #[cfg(windows)]
            crate::title_tune::read_live(text);
            crate::read_live_audio(text);
            crate::igpu_fg::read_live(text);
            crate::frame::cap::read_live(text);
            crate::frame::dt_clamp::read_live(text);
            #[cfg(windows)]
            crate::host::read_live_mesh_batch(text);
            crate::compose::read_live(text);
            make::read_live_wait(text);
            prep::read_live(text);
            crate::switch::read_live(text);
            crate::cores::live_updated();
            tracing::info!(
                shaders = all.len(),
                "draws and dispatches left out (VICTORY_SKIP_PIPELINES, VICTORY_SKIP_FILE)"
            );
            *SKIPS.write().unwrap_or_else(|e| e.into_inner()) = Some(all);
            SKIPS_READ.fetch_add(1, std::sync::atomic::Ordering::Release);
        };
        let Some(file) = file else {
            set("");
            return;
        };
        let mut last = std::fs::read_to_string(&file).unwrap_or_default();
        set(&last);
        let watched = std::thread::Builder::new()
            .name("victory-skips".to_owned())
            .spawn(move || {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let Ok(text) = std::fs::read_to_string(&file) else {
                        continue;
                    };
                    if text != last {
                        set(&text);
                        last = text;
                    }
                }
            });
        if let Err(e) = watched {
            tracing::warn!(error = %e, "the file of VICTORY_SKIP_FILE is not looked at again");
        }
    });
    SKIPS_READ.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether any shader in `shaders` is permanently skipped (`%0` in skip list).
/// Used by boot-time precompile so skipped RT/fog/killfx pipelines do not
/// consume compile time or AMD `DxCache` space.
#[cfg(windows)]
pub(crate) fn any_shader_skipped_always(shaders: &[Arc<Shader>]) -> bool {
    let _ = skips_read();
    let skips = SKIPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(skips) = skips.as_ref() else {
        return false;
    };
    shaders.iter().any(|s| skips.get(&s.hash) == Some(&0))
}

/// The shader of `p` that is left out, and one frame in how many it runs in
/// (0: none).
#[cfg(windows)]
fn skipped_shader(p: &Pipeline) -> Option<(&str, u32)> {
    let skips = SKIPS.read().unwrap_or_else(|e| e.into_inner());
    let skips = skips.as_ref()?;
    p.shaders
        .iter()
        .find_map(|shader| Some((shader.hash.as_str(), *skips.get(&shader.hash)?)))
}

/// Strand-hair shaders (`VS_HairStrandGeometry` x6, `PS_HairStrandGBuffer` x2,
/// `PS_HairStrandVBuffer` x1): live opt-in skip on NVIDIA hosts via
/// `@skip_strand_hair=1` (startup default `VICTORY_SKIP_STRAND_HAIR=1`, default
/// OFF; AMD hosts untouched).
/// CREDITS: ReTerryDavis/ReVIctory PR #227 (commit d0c1851, GPL-3).
#[cfg(windows)]
const STRAND_HAIR_SHADERS: [&str; 9] = [
    "f9f378aa4d487320",
    "e38865315b050ed9",
    "643101624bd14159",
    "1df91ec81a678fd0",
    "ae6c164eea5aa84b",
    "43cfb5b69105e332",
    "0ce887704e52e51d",
    "4454eab1bf64eca9",
    "2d0cace65bc05bb2",
];

#[cfg(windows)]
fn skip_strand_hair_on() -> bool {
    if !crate::live_off!(
        crate::switch::LiveFlag::SkipStrandHair,
        "VICTORY_SKIP_STRAND_HAIR"
    ) {
        return false;
    }
    static IS_NV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_NV.get_or_init(|| crate::host::host().is_some_and(|h| crate::indirect::nvidia(&h.device)))
}

/// Whether what `this` draws or dispatches is left out (see [`SKIPS`]) this
/// frame. The answer is kept on the pipeline for as long as the hashes stay
/// the same: 1 in the lowest four bits where it runs always, else one frame
/// in how many it runs in.
#[cfg(windows)]
pub(crate) fn is_skipped(this: This) -> bool {
    use std::sync::atomic::Ordering;
    if this.is_null() {
        return false;
    }
    let read = skips_read();
    if skip_strand_hair_on() {
        let p = pipeline(this);
        if p.shaders
            .iter()
            .any(|s| STRAND_HAIR_SHADERS.contains(&s.hash.as_str()))
        {
            return true;
        }
    }
    if read == 0 {
        return false;
    }
    let p = pipeline(this);
    let kept = p.skip.load(Ordering::Relaxed);
    let every = if kept >> 4 == read & 0x0FFF_FFFF {
        kept & 15
    } else {
        let every = skipped_shader(p).map_or(1, |(_, every)| every);
        p.skip.store(read << 4 | every, Ordering::Relaxed);
        every
    };
    match every {
        0 => true,
        1 => false,
        n => !crate::frame::current().is_multiple_of(u64::from(n)),
    }
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|(hash, _)| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = {
        // Trigger boot-time precompile of the used pipeline set once on the
        // title's first pipeline creation (deduplicated via `make::shared`).
        make::start_boot_warm();
        make::shared(make::Pending::new(shaders.clone(), graphics))
    };
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        skip: std::sync::atomic::AtomicU32::new(0),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// A `size`-byte pipeline-cache record at `desc`, if readable.
#[cfg(windows)]
fn record(desc: *const u8, size: usize) -> Option<Vec<u8>> {
    if desc.is_null() {
        return None;
    }
    let mut bytes = vec![0u8; size];
    crate::host::read_into(desc, &mut bytes).then_some(bytes)
}

/// The `{pointer, size}` pair at `at` in a record.
#[cfg(windows)]
fn range(record: &[u8], at: usize) -> (usize, usize) {
    let word =
        |at: usize| u64::from_le_bytes(record[at..at + 8].try_into().expect("8 bytes")) as usize;
    (word(at), word(at + 8))
}

/// `size` bytes of the title's memory at `at`, if readable and not absurd.
#[cfg(windows)]
fn memory(at: usize, size: usize, cap: usize) -> Option<Vec<u8>> {
    if at == 0 || size == 0 || size > cap {
        return None;
    }
    let mut bytes = vec![0u8; size];
    crate::host::read_into(at as *const u8, &mut bytes).then_some(bytes)
}

/// The container a pipeline-cache slot's program is in: the first 24 bytes
/// of its code range name it, among the containers the title handed us or
/// from `shaders.rpf`; the stage and up to [`PROBE`] bytes of its code pick
/// it when a prefix names more than one program.
#[cfg(windows)]
fn cached_shader(at: usize, size: usize, stage: &'static str) -> Option<Arc<Shader>> {
    if at == 0 || size < 24 {
        return None;
    }
    let mut probe = vec![0u8; size.min(PROBE)];
    if !crate::host::read_into(at as *const u8, &mut probe) {
        return None;
    }
    let mut prefix = [0u8; 24];
    prefix.copy_from_slice(&probe[..24]);
    if let Some(shared) = by_prefix(&prefix, stage, &probe) {
        return Some(shared);
    }
    match archive::container_matching(&prefix, stage, &probe) {
        Some(bytes) => Some(shader(stage, &bytes)),
        None => {
            note_cached_miss(&prefix);
            None
        }
    }
}

/// Logs the first few pipeline-cache programs that resolve to no container.
#[cfg(windows)]
fn note_cached_miss(prefix: &[u8; 24]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static MISSES: Mutex<Option<std::collections::HashSet<[u8; 24]>>> = Mutex::new(None);
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let fresh = MISSES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(*prefix);
    if fresh {
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n < 8 {
            let hex: String = prefix.iter().map(|b| format!("{b:02x}")).collect();
            tracing::warn!(
                prefix = %hex,
                "a pipeline-cache program is in no container seen or in shaders.rpf"
            );
        }
    }
}

/// The stages of a cache record's seven slots: pixel, vertex, mesh, then
/// three unused ones and a fetch shader PC pipelines have no place for.
const CACHED_STAGES: [Option<&str>; 7] = [
    Some("pixel"),
    Some("vertex"),
    Some("mesh"),
    None,
    None,
    None,
    None,
];

/// The pipeline-cache graphics record: its shaders and the graphics state
/// its state metadata and 0x0C metadata give.
#[cfg(windows)]
fn cached_graphics(
    desc: *const u8,
) -> Result<(Vec<Arc<Shader>>, host::GraphicsState), &'static str> {
    let record = record(desc, 0x108).ok_or("the record is not readable")?;
    let (state_at, state_size) = range(&record, 0x08);
    let (layout_at, layout_size) = range(&record, 0x18);
    let state_meta =
        memory(state_at, state_size, 64 << 10).ok_or("the state metadata is not readable")?;
    let layout_meta = if layout_at == 0 || layout_size == 0 {
        Vec::new()
    } else {
        memory(layout_at, layout_size, 1 << 20).ok_or("the layout metadata is not readable")?
    };
    let mut vertex = None;
    let mut pixel = None;
    let mut mesh = None;
    for slot in 0..7usize {
        let (at, size) = range(&record, 0x28 + slot * 0x20);
        if at == 0 || size == 0 {
            continue;
        }
        let stage = CACHED_STAGES[slot].ok_or("a fetch-shader slot is not supported")?;
        let shared = cached_shader(at, size, stage)
            .ok_or("a program is in no container seen or in shaders.rpf")?;
        match slot {
            0 => pixel = Some(shared),
            1 => vertex = Some(shared),
            2 => mesh = Some(shared),
            _ => return Err("a slot other than 0, 1 or 2 is used"),
        }
    }
    let mut shaders: Vec<Arc<Shader>> = Vec::new();
    shaders.extend(vertex);
    shaders.extend(pixel);
    shaders.extend(mesh);
    if shaders.is_empty() {
        return Err("the record has no shader");
    }
    let mut state = host::GraphicsState::default();
    cached::graphics(&state_meta, &layout_meta, &mut state)
        .map_err(|_| "the state metadata did not decode")?;
    Ok((shaders, state))
}

/// Logs once per slot and reason why a pipeline-cache record was not built.
#[cfg(windows)]
fn note_cached_failure(slot: &'static str, why: &'static str) {
    static SEEN: Mutex<Option<std::collections::HashSet<(&'static str, &'static str)>>> =
        Mutex::new(None);
    let fresh = SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert((slot, why));
    if fresh {
        tracing::warn!(slot, why, "a pipeline-cache record was not built");
    }
}

/// Whether pipeline-cache records make real pipelines (`VICTORY_CACHED_PIPELINES=0`:
/// they fail again, as before the slots were written; an A/B switch).
fn cached_pipelines_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CACHED_PIPELINES").is_none_or(|v| v != "0"))
}

/// Device method 0x1c8: a graphics pipeline from a pipeline-cache record.
/// The title calls it (title+0x2477578) as `(this, description, interface
/// id, out)`, asks for `ID3D12PipelineState`, and on success draws with the
/// object `out` names; on failure it goes without that pipeline, silently.
/// The 0x108-byte description holds the root signature, the state and
/// input-layout metadata ranges, and seven slots of `{code, shader
/// metadata}`; the code points into the title's own copy of the cache
/// (docs/pipeline-cache.md).
pub(crate) extern "system" fn create_cached_graphics(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(windows)]
    if cached_pipelines_on() {
        match cached_graphics(desc) {
            Ok((shaders, state)) => return hand_out(shaders, Some(Box::new(state)), iid, out),
            Err(why) => note_cached_failure("0x1c8", why),
        }
    }
    #[cfg(not(windows))]
    let _ = (desc, iid);
    if !out.is_null() {
        // SAFETY: the title's out pointer (a local of its own).
        unsafe { *out = std::ptr::null() };
    }
    E_NOTIMPL
}

/// Device method 0x218: a compute pipeline from a pipeline-cache record
/// (0x48 bytes: root signature, state and metadata ranges, the shader slot
/// at 0x28 of `{code, shader metadata}`).
pub(crate) extern "system" fn create_cached_compute(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(windows)]
    if cached_pipelines_on() {
        match record(desc, 0x48) {
            None => note_cached_failure("0x218", "the record is not readable"),
            Some(record) => {
                let (at, size) = range(&record, 0x28);
                match cached_shader(at, size, "compute") {
                    Some(shader) => return hand_out(vec![shader], None, iid, out),
                    None => note_cached_failure(
                        "0x218",
                        "a program is in no container seen or in shaders.rpf",
                    ),
                }
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (desc, iid);
    if !out.is_null() {
        // SAFETY: the title's out pointer (a local of its own).
        unsafe { *out = std::ptr::null() };
    }
    E_NOTIMPL
}

/// Reads a plain value from the title's memory at `at`.
#[cfg(windows)]
fn read_at<T>(at: usize) -> Option<T> {
    let mut bytes = vec![0u8; std::mem::size_of::<T>()];
    if !crate::host::read_into(at as *const u8, &mut bytes) {
        return None;
    }
    // SAFETY: `bytes` holds `size_of::<T>()` readable bytes; the D3D12 descs are plain old data.
    Some(unsafe { bytes.as_ptr().cast::<T>().read_unaligned() })
}

/// A pipeline derived from `base` with its state descs replaced by the
/// override entries (kind then desc: 0 depth-stencil, 1 rasterizer, 2 blend;
/// 5 is ignored, as the reference does).
#[cfg(windows)]
fn derived(
    base: This,
    count: u32,
    entries: *const u8,
) -> Option<(Vec<Arc<Shader>>, host::GraphicsState)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BLEND_DESC, D3D12_DEPTH_STENCIL_DESC, D3D12_RASTERIZER_DESC,
    };
    let p = pipeline(base);
    let mut state = p.host.graphics.as_deref()?.duplicate();
    let shaders = p.shaders.clone();
    if count > 64 || (count > 0 && entries.is_null()) {
        return None;
    }
    for index in 0..count as usize {
        let entry = entries as usize + index * 0x14C;
        match read_at::<u32>(entry)? {
            0 => {
                state.depth = read_at::<D3D12_DEPTH_STENCIL_DESC>(entry + 4)?;
                state.depth_bounds = false;
            }
            1 => state.rasterizer = read_at::<D3D12_RASTERIZER_DESC>(entry + 4)?,
            2 => state.blend = read_at::<D3D12_BLEND_DESC>(entry + 4)?,
            _ => {}
        }
    }
    Some((shaders, state))
}

/// Device method 0x1b8: a pipeline derived from a cached one with some of its
/// fixed-function descs replaced. The entries are 0x14C bytes: a u32 kind
/// (0 depth-stencil, 1 rasterizer, 2 blend), then the desc.
pub(crate) extern "system" fn derive_pipeline(
    _: This,
    base: This,
    count: u32,
    entries: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if base.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if cached_pipelines_on()
        && let Some((shaders, state)) = derived(base, count, entries)
    {
        return hand_out(shaders, Some(Box::new(state)), iid, out);
    }
    #[cfg(not(windows))]
    let _ = (iid, count, entries);
    if !out.is_null() {
        // SAFETY: the title's out pointer (a local of its own).
        unsafe { *out = std::ptr::null() };
    }
    E_NOTIMPL
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
mod archive;
#[cfg(windows)]
mod cached;
#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub mod prep;
#[cfg(windows)]
pub(crate) mod samplers;

/// Whether the boot/resumed pipeline preparation controller is currently
/// holding title input (`prep::holding_input`).
#[cfg(windows)]
pub fn holding_input() -> bool {
    prep::holding_input()
}

/// Requests skipping the current pipeline preparation wait (Enter / A),
/// releasing title input while remaining pipelines keep compiling in the
/// background.
#[cfg(windows)]
pub fn request_skip_prep() -> bool {
    prep::request_skip()
}

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    let _ = library::save(true);
    known::flush();
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        let got = super::parse_skip_hashes(
            "# aaaaaaaaaaaaaaaa
 0123456789ABCDEF, 0123456789abcde, xyz
0011223344556677,",
        );
        assert_eq!(got.len(), 2);
        assert_eq!(
            (got.get("0123456789abcdef"), got.get("0011223344556677")),
            (Some(&0), Some(&0))
        );
        let got = super::parse_skip_hashes(
            "%2\n0123456789abcdef\n0011223344556677\n%0\n0011223344556677\n%4\n0123456789abcdef",
        );
        assert_eq!(
            (got.get("0123456789abcdef"), got.get("0011223344556677")),
            (Some(&4), Some(&0))
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    #[test]
    fn a_shared_prefix_picks_by_stage_and_code_head() {
        let a = b"01234567890123456789abcdAA";
        let b = b"01234567890123456789abcdBB";
        let one = [(Some("pixel"), &a[..])];
        assert_eq!(pick_candidate(&one, "pixel", a), Some(0));
        let two = [(Some("pixel"), &a[..]), (Some("vertex"), &b[..])];
        assert_eq!(pick_candidate(&two, "vertex", b), Some(1));
        assert_eq!(pick_candidate(&two, "vertex", a), Some(1));
        assert_eq!(pick_candidate(&two, "mesh", b), Some(1));
        let same = [(Some("vertex"), &a[..]), (Some("vertex"), &b[..])];
        assert_eq!(pick_candidate(&same, "vertex", b), Some(1));
        assert_eq!(pick_candidate(&same, "vertex", a), Some(0));
        assert_eq!(pick_candidate(&same, "vertex", b"zz"), Some(0));
        let unknown = [(None, &a[..])];
        assert_eq!(pick_candidate(&unknown, "vertex", b"zz"), Some(0));
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}
