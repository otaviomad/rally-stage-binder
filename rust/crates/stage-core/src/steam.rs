use std::fs;
use std::path::PathBuf;

use crate::config::{ACR_DIR_NAME, WRCG_DIR_NAME};

pub fn real_user_profile() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(val) = read_hkcu_string("Volatile Environment", "USERPROFILE") {
            let p = PathBuf::from(val);
            if p.is_dir() {
                return p;
            }
        }
    }
    if let Ok(val) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(val);
        if p.is_dir() {
            return p;
        }
    }
    PathBuf::from(".")
}

pub fn discover_steam_libraries() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    #[cfg(windows)]
    {
        for val in [
            read_hkcu_string("Software\\Valve\\Steam", "SteamPath"),
            read_hkcu_string("Software\\Valve\\Steam", "InstallPath"),
        ]
        .into_iter()
        .flatten()
        {
            roots.push(PathBuf::from(val));
        }
    }
    for env_key in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Ok(base) = std::env::var(env_key) {
            roots.push(PathBuf::from(base).join("Steam"));
        }
    }

    let mut libs = Vec::new();
    for root in roots {
        let vdf = root.join("steamapps").join("libraryfolders.vdf");
        if let Ok(text) = fs::read_to_string(&vdf) {
            for line in text.lines() {
                let parts: Vec<&str> = line.trim().split('"').collect();
                if parts.len() >= 4 && parts[1] == "path" {
                    let lib = PathBuf::from(parts[3].replace("\\\\", "\\"))
                        .join("steamapps")
                        .join("common");
                    if lib.is_dir() && !libs.contains(&lib) {
                        libs.push(lib);
                    }
                }
            }
        }
        let default_lib = root.join("steamapps").join("common");
        if default_lib.is_dir() && !libs.contains(&default_lib) {
            libs.push(default_lib);
        }
    }
    libs
}

pub fn find_game_installs() -> (Option<PathBuf>, Option<PathBuf>) {
    let libs = discover_steam_libraries();
    let wrcg = libs
        .iter()
        .map(|l| l.join(WRCG_DIR_NAME))
        .find(|p| p.is_dir());
    let acr = libs
        .iter()
        .map(|l| l.join(ACR_DIR_NAME))
        .find(|p| p.join("acr").join("Content").join("Paks").is_dir());
    (wrcg, acr)
}

#[cfg(windows)]
fn read_hkcu_string(subkey: &str, value_name: &str) -> Option<String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::Registry::{
        HKEY_CURRENT_USER, KEY_READ, REG_SZ, RegCloseKey, RegOpenKeyExW, RegQueryValueExW,
    };
    let sub_w: Vec<u16> = OsStr::new(subkey).encode_wide().chain(Some(0)).collect();
    let val_w: Vec<u16> = OsStr::new(value_name)
        .encode_wide()
        .chain(Some(0))
        .collect();
    #[expect(unsafe_code, reason = "Win32 Registry HKCU query FFI")]
    // SAFETY: `sub_w` and `val_w` are NUL-terminated UTF-16 buffers, `buf` is sized from the
    // queried byte length, and `hkey` is always closed on every exit path.
    unsafe {
        let mut hkey = std::ptr::null_mut();
        if RegOpenKeyExW(
            HKEY_CURRENT_USER,
            sub_w.as_ptr(),
            0,
            KEY_READ,
            &raw mut hkey,
        ) != 0
        {
            return None;
        }
        let mut typ = 0u32;
        let mut len = 0u32;
        let rc = RegQueryValueExW(
            hkey,
            val_w.as_ptr(),
            std::ptr::null(),
            &raw mut typ,
            std::ptr::null_mut(),
            &raw mut len,
        );
        if rc != 0 || typ != REG_SZ || len < 2 {
            RegCloseKey(hkey);
            return None;
        }
        let mut buf = vec![0u16; (len as usize) / 2];
        let rc2 = RegQueryValueExW(
            hkey,
            val_w.as_ptr(),
            std::ptr::null(),
            &raw mut typ,
            buf.as_mut_ptr().cast::<u8>(),
            &raw mut len,
        );
        RegCloseKey(hkey);
        if rc2 != 0 {
            return None;
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf16(&buf).ok()
    }
}
