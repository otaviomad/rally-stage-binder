use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Suppress mingw-w64 GCC's implicit `default-manifest.o` on `x86_64-pc-windows-gnu`.
/// `gpui-pre` already embeds its own `RT_MANIFEST` (`PerMonitorV2`, `SegmentHeap`,
/// Common-Controls 6.0), so linking both triggers GNU `ld.exe: .rsrc merge failure`
/// and embeds two `(24, 1, 1033)` manifests. MSVC does not inject `default-manifest.o`.
fn suppress_mingw_default_manifest() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows")
        || env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("gnu")
    {
        return;
    }
    let out_dir = match env::var_os("OUT_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => return,
    };
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let prefixed = format!("{arch}-w64-mingw32-gcc");
    let specs_out = Command::new(&prefixed)
        .arg("-dumpspecs")
        .output()
        .or_else(|_| Command::new("gcc").arg("-dumpspecs").output());
    let Ok(output) = specs_out else {
        return;
    };
    if !output.status.success() {
        return;
    }
    let dumpspecs = String::from_utf8_lossy(&output.stdout);
    let mut lines = dumpspecs.lines();
    let mut endfile_spec = None;
    while let Some(line) = lines.next() {
        if line.trim() == "*endfile:" {
            endfile_spec = lines.next();
            break;
        }
    }
    let Some(spec_line) = endfile_spec else {
        return;
    };
    let needle = "%{!shared:%:if-exists(default-manifest.o%s)}";
    if !spec_line.contains(needle) {
        return;
    }
    let patched = spec_line.replace(needle, "");
    let specs_path = out_dir.join("no-default-manifest.specs");
    if fs::write(&specs_path, format!("*endfile:\n{patched}\n")).is_ok() {
        println!("cargo::rustc-link-arg=-specs={}", specs_path.display());
    }
}

fn main() -> Result<(), embed_resource::CompilationResult> {
    println!("cargo::rerun-if-changed=assets/app.rc");
    println!("cargo::rerun-if-changed=assets/pace-binder.ico");
    suppress_mingw_default_manifest();
    embed_resource::compile(
        "assets/app.rc",
        embed_resource::ParamsIncludeDirs(["assets"]),
    )
    .manifest_required()
}
