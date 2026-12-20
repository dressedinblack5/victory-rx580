//! Shared plumbing for every VIctory crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.

pub mod config;
pub mod logging;
pub mod pad;
pub mod policy;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};

static TITLE_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Records the title's folder (the run's `--exe` parent), which is mounted as
/// the title's `G:` drive.
pub fn set_title_dir(dir: &std::path::Path) {
    let _ = TITLE_DIR.set(dir.to_path_buf());
}

/// The title's folder, once a run has set it.
pub fn title_dir() -> Option<&'static std::path::Path> {
    TITLE_DIR.get().map(|p| p.as_path())
}
