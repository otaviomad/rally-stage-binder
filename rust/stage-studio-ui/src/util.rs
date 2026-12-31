use anyhow::Result;
use stage_core::real_user_profile;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(crate) const ISSUES_URL: &str = "https://github.com/otaviomad/rally-stage-binder/issues";

fn is_tool_root(dir: &Path) -> bool {
    dir.join("bin").join("acr_stage.usmap").is_file()
        || (dir.join("custom").is_dir() && dir.join("bin").is_dir())
}

fn find_tool_root_from(explicit: Option<&Path>, exe: Option<&Path>, cwd: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit
        && p.is_dir()
    {
        return p.to_path_buf();
    }
    if let Some(exe_path) = exe {
        for ancestor in exe_path.ancestors() {
            if is_tool_root(ancestor) {
                return ancestor.to_path_buf();
            }
        }
    }
    if let Some(cwd_path) = cwd {
        for ancestor in cwd_path.ancestors() {
            if is_tool_root(ancestor) {
                return ancestor.to_path_buf();
            }
        }
    }
    cwd.map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

pub(crate) fn find_tool_root() -> PathBuf {
    let explicit = env::var_os("STAGE_STUDIO_ROOT").map(PathBuf::from);
    let exe = env::current_exe().ok();
    let cwd = env::current_dir().ok();
    find_tool_root_from(explicit.as_deref(), exe.as_deref(), cwd.as_deref())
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

    #[test]
    fn find_tool_root_prefers_explicit_then_exe_then_cwd() {
        let base = env::temp_dir().join(format!(
            "rsb_ui_root_{}_{}",
            std::process::id(),
            stage_core::fs_ops::random_hex(4)
        ));
        let explicit = base.join("explicit");
        let exe_root = base.join("portable");
        let cwd_root = base.join("other_cwd");
        fs::create_dir_all(&explicit).unwrap();
        fs::create_dir_all(exe_root.join("bin")).unwrap();
        fs::write(exe_root.join("bin/acr_stage.usmap"), b"usmap").unwrap();
        fs::create_dir_all(cwd_root.join("bin")).unwrap();
        fs::create_dir_all(cwd_root.join("custom")).unwrap();
        let exe = exe_root.join("RallyStageBinder.exe");

        assert_eq!(
            find_tool_root_from(Some(&explicit), Some(&exe), Some(&cwd_root)),
            explicit
        );
        assert_eq!(
            find_tool_root_from(None, Some(&exe), Some(&cwd_root)),
            exe_root
        );
        assert_eq!(
            find_tool_root_from(
                None,
                Some(&base.join("missing/RallyStageBinder.exe")),
                Some(&cwd_root)
            ),
            cwd_root
        );

        stage_core::remove_dir_retry(&base).unwrap();
    }
}
