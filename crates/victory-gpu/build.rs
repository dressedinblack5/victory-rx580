//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything.

use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// Root of the assets kept outside the repository, mirroring repo paths.
fn assets_root() -> PathBuf {
    if let Some(p) = std::env::var_os("VICTORY_ASSETS_DIR").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    if let Some(p) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(p).join("victory-rx580-assets");
    }
    if let Some(p) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(p).join("victory-rx580-assets");
    }
    if let Some(p) = std::env::var_os("HOME") {
        return PathBuf::from(p).join(".local/share/victory-rx580-assets");
    }
    PathBuf::from("victory-rx580-assets")
}

/// Copies the panel logo into `OUT_DIR` for `include_bytes!`; a missing asset
/// leaves a transparent icon instead of failing the build.
fn stage_panel_logo() {
    println!("cargo:rerun-if-env-changed=VICTORY_ASSETS_DIR");
    let src = assets_root().join("crates/victory-gpu/src/host/panel_logo.rgba");
    println!("cargo:rerun-if-changed={}", src.display());
    let dst = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("panel_logo.rgba");
    let logo = std::fs::read(&src).unwrap_or_else(|e| {
        eprintln!(
            "warning: cannot read {} ({e}); the panel logo will be blank",
            src.display()
        );
        vec![0; 14 * 14 * 4]
    });
    std::fs::write(&dst, logo).expect("write panel logo");
}

fn main() {
    stage_panel_logo();
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator, what it is built from, and the form entries are kept in.
    let mut all = vec![
        crates.join("victory-shader/Cargo.toml"),
        here.join("src/shader_cache.rs"),
        root.join("Cargo.lock"),
        root.join("rust-toolchain.toml"),
    ];
    let source = crates.join("victory-shader/src");
    println!("cargo:rerun-if-changed={}", source.display());
    files(&source, &mut all);
    all.sort();
    let mut hash = blake3::Hasher::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let bytes: Vec<u8> = std::fs::read(path)
            .unwrap_or_default()
            .into_iter()
            .filter(|&b| b != 13)
            .collect();
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=VICTORY_TRANSLATOR={}",
        hash.finalize().to_hex()
    );
}
