//! One tracing setup for every binary.
//!
//! Filter with `VICTORY_LOG` (falls back to `RUST_LOG`), e.g.
//! `VICTORY_LOG=victory_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// One log file behind a mutex, so the fmt layer can write through shared
/// references (`MakeWriter`).
struct FileWriter(std::sync::Mutex<std::fs::File>);

/// The locked file as a writer for the fmt layer.
struct FileGuard<'a>(std::sync::MutexGuard<'a, std::fs::File>);

impl std::io::Write for FileGuard<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = std::io::Write::write(&mut *self.0, buf)?;
        let _ = std::io::Write::flush(&mut *self.0);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        std::io::Write::flush(&mut *self.0)
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for FileWriter {
    type Writer = FileGuard<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        FileGuard(self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

fn file_writer(path: &str) -> Option<FileWriter> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
        .map(|f| FileWriter(std::sync::Mutex::new(f)))
}

pub fn init(default_level: &str) {
    let filter = std::env::var("VICTORY_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    // With `VICTORY_LOG_FILE` set the log goes to that file instead of the
    // console (under Wine a console window beside the game); unset, stderr.
    if let Ok(path) = std::env::var("VICTORY_LOG_FILE") {
        if !path.trim().is_empty() {
            match file_writer(&path) {
                Some(writer) => {
                    let ok = tracing_subscriber::registry()
                        .with(CAP)
                        .with(filter.clone())
                        .with(
                            tracing_subscriber::fmt::layer()
                                .with_target(true)
                                .with_ansi(false)
                                .with_writer(writer),
                        )
                        .try_init()
                        .is_ok();
                    if ok {
                        return;
                    }
                    eprintln!(
                        "victory: VICTORY_LOG_FILE={path} opened but logger already set; logging to stderr"
                    );
                }
                None => {
                    eprintln!("victory: cannot open VICTORY_LOG_FILE={path}; logging to stderr")
                }
            }
        }
    }
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;
    use tracing_subscriber::fmt::MakeWriter as _;

    #[test]
    fn file_writer_writes_lines() {
        let path =
            std::env::temp_dir().join(format!("victory-log-test-{}.log", std::process::id()));
        let writer = file_writer(path.to_str().unwrap()).unwrap();
        {
            let mut w = writer.make_writer();
            w.write_all(b"hello victory log\n").unwrap();
        }
        drop(writer);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("hello victory log"));
        let _ = std::fs::remove_file(&path);
    }
}
