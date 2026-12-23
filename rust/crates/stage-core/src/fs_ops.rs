use anyhow::{Context, Result, bail};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex_lower(&hasher.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("Failed to open {} for SHA-256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn random_hex(bytes: usize) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let seed = format!("{nanos}:{pid}:{bytes}");
    let digest = sha256_bytes(seed.as_bytes());
    digest[..(bytes * 2).min(digest.len())].to_string()
}

pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        "{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        random_hex(8)
    ));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    // Retry transient Windows sharing violations during atomic rename
    for attempt in 0..8 {
        match fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < 7 && e.kind() == io::ErrorKind::PermissionDenied => {
                thread::sleep(Duration::from_millis(50 * (attempt + 1)));
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                return Err(e).with_context(|| {
                    format!(
                        "Failed atomic replace {} -> {}",
                        tmp.display(),
                        path.display()
                    )
                });
            }
        }
    }
    unreachable!()
}

pub fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let json = serde_json::to_vec_pretty(value)?;
    atomic_write_bytes(path, &json)
}

fn remove_dir_tree(path: &Path) -> io::Result<()> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let ft = meta.file_type();
    #[cfg(windows)]
    {
        use std::os::windows::fs::{FileTypeExt, MetadataExt};
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if ft.is_symlink_dir()
            || (ft.is_dir() && (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
        {
            return fs::remove_dir(path);
        }
    }
    if ft.is_symlink() || !ft.is_dir() {
        return fs::remove_file(path);
    }
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        remove_dir_tree(&entry.path())?;
    }
    fs::remove_dir(path)
}

/// Retryable directory removal mirroring `wr_filesystem.py:temporary_directory`
/// (handles transient Windows Error 5/32/33/145 locks).
pub fn remove_dir_retry(path: &Path) -> io::Result<()> {
    if fs::symlink_metadata(path).is_err() {
        return Ok(());
    }
    for attempt in 0..4 {
        match remove_dir_tree(path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                let retryable = matches!(e.raw_os_error(), Some(5 | 32 | 33 | 145));
                if !retryable || attempt == 3 {
                    return Err(e);
                }
                thread::sleep(Duration::from_millis(150 * (attempt + 1)));
            }
        }
    }
    Ok(())
}

/// Exclusive PID lock file with stale-lock recovery (matching `wr_maintenance.py:profile_lock`).
#[derive(Debug)]
pub struct PidLock {
    path: PathBuf,
}

impl PidLock {
    pub fn acquire(path: PathBuf) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        for _ in 0..2 {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    writeln!(f, "{}", std::process::id())?;
                    f.sync_all()?;
                    return Ok(Self { path });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    let meta = fs::symlink_metadata(&path)?;
                    if meta.file_type().is_symlink() {
                        bail!("Refusing symlink lock file: {}", path.display());
                    }
                    let text = fs::read_to_string(&path).unwrap_or_default();
                    let pid: u32 = text.trim().parse().unwrap_or(0);
                    if pid != 0 && is_pid_alive(pid) {
                        bail!("Another task (PID {pid}) holds lock {}", path.display());
                    }
                    // Stale lock: remove and retry once
                    let _ = fs::remove_file(&path);
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("Failed to acquire lock {}", path.display()));
                }
            }
        }
        bail!("Could not acquire lock {}", path.display())
    }
}

impl Drop for PidLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn is_pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    #[expect(unsafe_code, reason = "Win32 OpenProcess/GetExitCodeProcess FFI")]
    // SAFETY: `OpenProcess` returns either null or a valid process handle closed before return;
    // `code` is a valid aligned stack `u32`.
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(handle, &raw mut code);
        CloseHandle(handle);
        ok != 0 && code == STILL_ACTIVE as u32
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        false
    }
}

/// Checks if Assetto Corsa Rally (`acr.exe` or `acr-win64-shipping.exe`) is running.
pub fn is_acr_running() -> bool {
    #[cfg(windows)]
    #[expect(unsafe_code, reason = "Win32 ToolHelp process snapshot FFI")]
    // SAFETY: `PROCESSENTRY32W` is a POD C struct with `dwSize` initialized before calling
    // `Process32FirstW`/`Process32NextW`, and the snapshot handle is always closed before return.
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
            TH32CS_SNAPPROCESS,
        };
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return false;
        }
        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
        let mut found = false;
        if Process32FirstW(snap, &raw mut entry) != 0 {
            loop {
                let len = entry
                    .szExeFile
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(entry.szExeFile.len());
                let name = String::from_utf16_lossy(&entry.szExeFile[..len]).to_ascii_lowercase();
                if name == "acr.exe" || name == "acr-win64-shipping.exe" {
                    found = true;
                    break;
                }
                if Process32NextW(snap, &raw mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
        found
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "stage_core_{label}_{}_{seq}_{}",
            std::process::id(),
            random_hex(4)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn atomic_write_bytes_creates_parents_replaces_and_leaves_no_tmp() {
        let root = unique_temp_dir("atomic");
        let target = root.join("nested").join("dir").join("payload.bin");

        let v1 = b"first-version-of-stage-payload";
        atomic_write_bytes(&target, v1).unwrap();
        assert_eq!(fs::read(&target).unwrap(), v1);
        assert_eq!(sha256_file(&target).unwrap(), sha256_bytes(v1));

        // Overwrite with shorter payload to prove full replacement rather than partial overwrite.
        let v2 = b"short-v2";
        atomic_write_bytes(&target, v2).unwrap();
        assert_eq!(fs::read(&target).unwrap(), v2);
        assert_eq!(sha256_file(&target).unwrap(), sha256_bytes(v2));

        let entries: Vec<String> = fs::read_dir(target.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["payload.bin".to_string()]);

        remove_dir_retry(&root).unwrap();
    }

    #[test]
    fn remove_dir_retry_deletes_nested_tree_and_is_idempotent() {
        let root = unique_temp_dir("rmdir");
        let leaf = root.join("a").join("b").join("c");
        fs::create_dir_all(&leaf).unwrap();
        fs::write(root.join("top.txt"), b"top").unwrap();
        fs::write(leaf.join("deep.bin"), b"deep-data").unwrap();
        fs::create_dir_all(root.join("empty_sibling")).unwrap();

        remove_dir_retry(&root).unwrap();
        assert!(!root.exists());

        // Second call on a missing path must succeed cleanly.
        remove_dir_retry(&root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn remove_dir_retry_recovers_from_transient_sharing_violation() {
        use std::os::windows::fs::OpenOptionsExt;

        let root = unique_temp_dir("rmdir_lock");
        let locked_file = root.join("sub").join("locked.dat");
        fs::create_dir_all(locked_file.parent().unwrap()).unwrap();
        fs::write(&locked_file, b"held-open").unwrap();

        // Hold an exclusive Windows handle (share_mode = 0) so attempt 0 hits ERROR_SHARING_VIOLATION (32).
        let handle = OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&locked_file)
            .unwrap();

        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            drop(handle);
        });

        remove_dir_retry(&root).unwrap();
        releaser.join().unwrap();
        assert!(!root.exists());
    }

    #[test]
    fn pid_lock_blocks_live_owner_releases_on_drop_and_recovers_stale() {
        let root = unique_temp_dir("pidlock");
        let lock_path = root.join("locks").join("profile.lock");

        {
            let _guard = PidLock::acquire(lock_path.clone()).unwrap();
            let content = fs::read_to_string(&lock_path).unwrap();
            assert_eq!(content.trim(), std::process::id().to_string());

            // Live owner PID must block a concurrent acquisition.
            let err = PidLock::acquire(lock_path.clone()).unwrap_err();
            assert!(
                err.to_string().contains(&std::process::id().to_string()),
                "Expected error naming live PID, got: {err}"
            );
        }

        // Dropping PidLock must delete the lock file.
        assert!(!lock_path.exists());

        // Write a stale PID guaranteed not to be running and verify recovery.
        let stale_pid = 4_000_000_000u32;
        assert!(!is_pid_alive(stale_pid));
        fs::write(&lock_path, format!("{stale_pid}\n")).unwrap();

        {
            let _recovered = PidLock::acquire(lock_path.clone()).unwrap();
            let content = fs::read_to_string(&lock_path).unwrap();
            assert_eq!(content.trim(), std::process::id().to_string());
        }
        assert!(!lock_path.exists());

        remove_dir_retry(&root).unwrap();
    }
}
