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
