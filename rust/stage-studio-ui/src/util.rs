use anyhow::Result;
use stage_core::real_user_profile;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(crate) fn find_tool_root() -> PathBuf {
    if let Ok(explicit) = env::var("STAGE_STUDIO_ROOT") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            if ancestor.join("custom").is_dir() && ancestor.join("bin").is_dir() {
                return ancestor.to_path_buf();
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join("custom").is_dir() && ancestor.join("bin").is_dir() {
                return ancestor.to_path_buf();
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

pub(crate) fn default_acr_profile() -> PathBuf {
    real_user_profile()
        .join("AppData")
        .join("Local")
        .join("acr")
        .join("Saved")
        .join("Paks")
}

pub(crate) fn open_logs_folder(root: &Path) -> Result<PathBuf> {
    let folder = root.join("work").join("logs");
    fs::create_dir_all(&folder)?;
    #[cfg(windows)]
    {
        std::process::Command::new("explorer.exe")
            .arg(&folder)
            .spawn()?;
    }
    Ok(folder)
}

pub(crate) fn format_elapsed(d: Duration) -> String {
    let secs = d.as_secs();
    if secs >= 60 {
        format!("{} min {:02} s", secs / 60, secs % 60)
    } else {
        format!("{secs} s")
    }
}

pub(crate) fn now_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let h = (secs / 3600) % 24;
    let m = (secs / 60) % 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_formatting() {
        assert_eq!(format_elapsed(Duration::from_secs(0)), "0 s");
        assert_eq!(format_elapsed(Duration::from_secs(42)), "42 s");
        assert_eq!(format_elapsed(Duration::from_secs(65)), "1 min 05 s");
        assert_eq!(format_elapsed(Duration::from_secs(130)), "2 min 10 s");
    }
}
