//! Native Rust integration with ROG `resourced` cooperative yield (`exit 75`) and JSON heartbeats.

use std::env;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Exit code recognized by ROG `resourced` (`policy.rs`) as cooperative yield for auto-requeue.
pub const RESOURCED_YIELD_EXIT_CODE: i32 = 75;

static SIGUSR1_RECEIVED: AtomicBool = AtomicBool::new(false);

const SIGUSR1: i32 = 10;

unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

extern "C" fn on_sigusr1(_sig: i32) {
    SIGUSR1_RECEIVED.store(true, Ordering::SeqCst);
}

/// Cooperative yield watcher and atomic JSON heartbeat writer for `resourced`.
#[derive(Debug)]
pub struct ResourcedContext {
    job_id: Option<String>,
    yield_path: Option<PathBuf>,
    heartbeat_path: Option<PathBuf>,
}

impl ResourcedContext {
    /// Initialize from `RESOURCED_JOB_ID` env var and register the `SIGUSR1` cooperative yield hook.
    #[must_use]
    pub fn from_env() -> Self {
        // SAFETY: `on_sigusr1` is an async-signal-safe `extern "C"` function that performs
        // only a single atomic store (`Ordering::SeqCst`).
        unsafe {
            let _ = signal(SIGUSR1, on_sigusr1);
        }
        let job_id = env::var("RESOURCED_JOB_ID").ok().filter(|s| !s.is_empty());
        let yield_path = job_id
            .as_ref()
            .map(|id| PathBuf::from("/run/resourced/yield").join(id));
        let heartbeat_path = job_id
            .as_ref()
            .map(|id| PathBuf::from("/run/resourced/heartbeat").join(format!("{id}.json")));
        Self {
            job_id,
            yield_path,
            heartbeat_path,
        }
    }

    /// Returns `true` if `resourced` requested a cooperative yield via `SIGUSR1` or sentinel file.
    #[must_use]
    pub fn yield_requested(&self) -> bool {
        if SIGUSR1_RECEIVED.load(Ordering::SeqCst) {
            return true;
        }
        self.yield_path.as_ref().is_some_and(|p| p.exists())
    }

    /// Atomically update `/run/resourced/heartbeat/<job_id>.json` if running under `resourced`.
    ///
    /// # Errors
    /// Returns any filesystem error if the heartbeat directory exists but cannot be written.
    pub fn write_heartbeat(&self, phase: &str, done: usize, total: usize) -> io::Result<()> {
        let (Some(job_id), Some(hb_path)) = (&self.job_id, &self.heartbeat_path) else {
            return Ok(());
        };
        let Some(parent) = hb_path.parent() else {
            return Ok(());
        };
        if !parent.is_dir() {
            return Ok(());
        }
        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let pid = std::process::id();
        let payload = format!(
            "{{\"job_id\":\"{job_id}\",\"pid\":{pid},\"phase\":\"{phase}\",\"done\":{done},\"total\":{total},\"updated_epoch_s\":{now_s}}}\n"
        );
        let tmp = parent.join(format!(".{job_id}.{pid}.tmp"));
        fs::write(&tmp, payload)?;
        fs::rename(&tmp, hb_path)?;
        Ok(())
    }
}
