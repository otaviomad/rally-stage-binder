# Rally Stage Binder

Convert rally stages from your own copy of **WRC Generations** into native **Assetto Corsa Rally** stage packages on Windows.

- Website & side-by-side comparisons: [rally.otavio.space](https://rally.otavio.space)
- Downloads: [GitHub Releases](https://github.com/otaviomad/rally-stage-binder/releases)
- Bug reports & feedback: [GitHub Issues](https://github.com/otaviomad/rally-stage-binder/issues)

> **Alpha software:** conversions are automatic and stages can still have visual, terrain, foliage, or collision quirks. Please report issues with the stage name and log file from `work/logs/`.

## What it does

- Reads geometry, terrain, textures, splines, foliage, lights, and pacenotes directly from your local WRC Generations install.
- Builds each stage as a standalone UE 5.6 World Partition IoStore package (`pakchunk99-Wrcg*`) using Assetto Corsa Rally's own materials, lighting, crowds, marshals, and replay cameras.
- Registers exported stages in ACR's offline stage menu while keeping your stock files untouched.
- Includes check, dry-run repair, apply, and SHA-256-verified rollback for installed stage containers.

**No game assets are redistributed.** On first export, Rally Stage Binder extracts the required stock ACR donor materials, level templates, and menu tables locally from your own install via `retoc.exe`.

## Requirements

- Windows 10 or 11 (x64)
- Your own Steam copies of:
  - **WRC Generations**
  - **Assetto Corsa Rally**

## Quick start

1. Download and extract the portable ZIP from [GitHub Releases](https://github.com/otaviomad/rally-stage-binder/releases).
2. Run `RallyStageBinder.exe`. If it does not auto-detect either game folder, set them in **Settings**.
3. Pick one or more stages and click **Convert**. Keep Assetto Corsa Rally closed while installing.
4. Launch Assetto Corsa Rally and select your converted stage in offline play.

CLI usage is also available via `bin/stage-studio.exe --help`.

## Building from source

The exporter and desktop GUI are written in Rust (edition 2024).

```powershell
# Core workspace (library crates + CLI)
cargo build --manifest-path rust/Cargo.toml --release -p stage-studio

# Desktop GUI (standalone workspace)
cargo build --manifest-path rust/stage-studio-ui/Cargo.toml --release
```

On Windows MSVC, set `GPUI_FXC_PATH` to the Windows SDK x64 `fxc.exe` (see [`.github/workflows/release.yml`](.github/workflows/release.yml)). On Windows GNU, use a space-free `CARGO_TARGET_DIR` because GNU `windres` splits unquoted spaces in `OUT_DIR`.

For runtime packaging, place `bin/acr_stage.usmap` and `retoc v0.1.5` at `bin/retoc/retoc.exe` next to `bin/stage-studio.exe` (see [`.github/workflows/release.yml`](.github/workflows/release.yml) for the exact release layout).

## Credits

Credit to **Sando** for the original Rally Stage Export Tool and **Albert Palahi** for Stage Studio. Rally Stage Binder builds on their work.

Unofficial community project. Not affiliated with KT Racing, Kunos Simulazioni, or the WRC.

## License

MIT — see [LICENSE](LICENSE).
