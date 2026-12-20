//! Shader containers from `shaders.rpf`'s SGD5 records, found by the 24-byte
//! prefix of their native program's code (the key a pipeline-cache record
//! names a program by); the stage and the code's following bytes pick it
//! when a prefix names more than one program.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use super::{PROBE, pick_candidate, stage_name};

const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
const MAX_UNPACKED: usize = 64 << 20;

/// Where a record's packed bytes are, the size they inflate to, and one of
/// its native programs.
struct Place {
    packed_at: u64,
    packed_len: usize,
    unpacked: usize,
    stage: Option<&'static str>,
    /// The program's code's first [`PROBE`] bytes.
    head: Vec<u8>,
}

struct Index {
    file: Mutex<File>,
    prefixes: HashMap<[u8; 24], Vec<Place>>,
}

static INDEX: OnceLock<Option<Index>> = OnceLock::new();

/// The container of the program with `prefix` that `stage` and `probe` best
/// name (see [`pick_candidate`]).
pub(crate) fn container_matching(
    prefix: &[u8; 24],
    stage: &'static str,
    probe: &[u8],
) -> Option<Vec<u8>> {
    let index = INDEX.get_or_init(build).as_ref()?;
    let places = index.prefixes.get(prefix)?;
    let heads: Vec<_> = places
        .iter()
        .map(|p| (p.stage, p.head.as_slice()))
        .collect();
    let place = &places[pick_candidate(&heads, stage, probe)?];
    let mut file = index.file.lock().unwrap_or_else(|e| e.into_inner());
    file.seek(SeekFrom::Start(place.packed_at)).ok()?;
    let mut packed = vec![0u8; place.packed_len];
    file.read_exact(&mut packed).ok()?;
    inflate(&packed, place.unpacked)
}

fn shaders_rpf() -> Option<PathBuf> {
    if let Some(dir) = victory_core::title_dir() {
        let path = dir.join("shaders.rpf");
        if path.is_file() {
            return Some(path);
        }
    }
    let game = victory_core::Config::load().ok()?.game_dir?;
    let path = game.join("shaders.rpf");
    path.is_file().then_some(path)
}

fn build() -> Option<Index> {
    let path = shaders_rpf()?;
    let data = std::fs::read(&path).ok()?;
    let file = File::open(&path).ok()?;
    let mut prefixes: HashMap<[u8; 24], Vec<Place>> = HashMap::new();
    let mut records = 0usize;
    let mut at = 0usize;
    while at + 4 <= data.len() {
        let Some(rel) = data[at..].iter().position(|&b| b == MARKER[0]) else {
            break;
        };
        let found = at + rel;
        at = found + 1;
        if data.get(found..found + 4) != Some(&MARKER[..]) {
            continue;
        }
        let Some((packed_at, packed_len, unpacked)) = header(&data, found) else {
            continue;
        };
        let Some(container) = inflate(&data[packed_at..packed_at + packed_len], unpacked) else {
            continue;
        };
        if !container.starts_with(b"DXBC") {
            continue;
        }
        let Ok(parsed) = victory_shader::Container::parse(&container) else {
            continue;
        };
        let Some(part) = parsed
            .part(victory_shader::FourCC::DXIL)
            .or_else(|| parsed.part(victory_shader::FourCC::ACCC))
        else {
            continue;
        };
        let Ok(programs) = victory_shader::native_programs(part.data) else {
            continue;
        };
        records += 1;
        for program in &programs {
            if program.code.len() < 24 {
                continue;
            }
            let mut key = [0u8; 24];
            key.copy_from_slice(&program.code[..24]);
            let head = program.code[..program.code.len().min(PROBE)].to_vec();
            prefixes.entry(key).or_default().push(Place {
                packed_at: packed_at as u64,
                packed_len,
                unpacked,
                stage: stage_name(program.stage),
                head,
            });
        }
    }
    tracing::info!(
        path = %path.display(),
        records,
        prefixes = prefixes.len(),
        "shaders.rpf indexed"
    );
    Some(Index {
        file: Mutex::new(file),
        prefixes,
    })
}

/// The record header around the marker at `at`: its packed range and
/// unpacked size.
fn header(data: &[u8], at: usize) -> Option<(usize, usize, usize)> {
    let u32_at = |o: usize| -> Option<usize> {
        Some(u32::from_le_bytes(data.get(o..o + 4)?.try_into().ok()?) as usize)
    };
    let n = u32_at(at.checked_sub(4)?)?;
    let unpacked = u32_at(at + 8)?;
    if u32_at(at + 4)? != n || n < 12 || unpacked == 0 || unpacked > MAX_UNPACKED {
        return None;
    }
    let packed_len = n - 12;
    (at.checked_add(12 + packed_len)? <= data.len()).then_some((at + 12, packed_len, unpacked))
}

/// A raw deflate stream to exactly `size` bytes.
fn inflate(packed: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(false, 15);
    let mut out = vec![0u8; size];
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == size {
            let mut extra = [0u8; 1];
            let status = state
                .decompress(
                    &packed[in_pos..],
                    &mut extra,
                    zlib_rs::InflateFlush::NoFlush,
                )
                .ok()?;
            return (status == zlib_rs::Status::StreamEnd && state.total_out() as usize == size)
                .then_some(out);
        }
        let status = state
            .decompress(
                &packed[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => return (next_out == size).then_some(out),
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            _ => return None,
        }
    }
}
