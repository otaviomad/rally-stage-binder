//! Command-line argument parsing for `stage-preview`.

use anyhow::{Context, Result, bail};
use std::path::PathBuf;

/// Built-in camera preset locations along the loaded stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraPreset {
    #[default]
    Start,
    Corner2,
    Verge,
    Mudrut,
    Hairpin,
    Ground,
    Mid,
    Overview,
}

impl CameraPreset {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "start" => Ok(Self::Start),
            "corner2" | "c2" | "junction" => Ok(Self::Corner2),
            "verge" | "shoulder" | "straight" => Ok(Self::Verge),
            "mudrut" | "mud" | "dirt" => Ok(Self::Mudrut),
            "hairpin" | "apex" => Ok(Self::Hairpin),
            "ground" | "closeup" => Ok(Self::Ground),
            "mid" | "middle" => Ok(Self::Mid),
            "overview" | "top" | "aerial" => Ok(Self::Overview),
            other => bail!(
                "Invalid --at preset '{other}' (expected start, corner2, verge, mudrut, hairpin, ground, mid, overview, or all)"
            ),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Corner2 => "corner2",
            Self::Verge => "verge",
            Self::Mudrut => "mudrut",
            Self::Hairpin => "hairpin",
            Self::Ground => "ground",
            Self::Mid => "mid",
            Self::Overview => "overview",
        }
    }

    pub const ALL: [Self; 8] = [
        Self::Start,
        Self::Corner2,
        Self::Verge,
        Self::Mudrut,
        Self::Hairpin,
        Self::Ground,
        Self::Mid,
        Self::Overview,
    ];
}

/// Snapshot preset selection (`Single` or `All` for emitting `start` + `mid` + `overview` in one load).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresetSelection {
    Single(CameraPreset),
    All,
}

impl Default for PresetSelection {
    fn default() -> Self {
        Self::Single(CameraPreset::Start)
    }
}

impl PresetSelection {
    pub fn parse(raw: &str) -> Result<Self> {
        if raw.trim().eq_ignore_ascii_case("all") {
            return Ok(Self::All);
        }
        Ok(Self::Single(CameraPreset::parse(raw)?))
    }

    pub const fn initial_preset(self) -> CameraPreset {
        match self {
            Self::Single(p) => p,
            Self::All => CameraPreset::Start,
        }
    }
}

/// Active shading / diagnostic visualization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderMode {
    #[default]
    Pbr,
    Backface,
    Normals,
}

impl RenderMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pbr" | "lit" => Ok(Self::Pbr),
            "backface" | "winding" => Ok(Self::Backface),
            "normals" | "normal" => Ok(Self::Normals),
            other => bail!("Invalid --mode '{other}' (expected pbr, backface, or normals)"),
        }
    }

    pub const fn shader_code(self) -> u32 {
        match self {
            Self::Pbr => 0,
            Self::Backface => 1,
            Self::Normals => 2,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Pbr => "PBR Lit",
            Self::Backface => "Backface Debug",
            Self::Normals => "World Normals",
        }
    }
}

/// Runtime options controlling rendering toggles (avoids excessive bool clusters).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewFlags {
    pub physics_overlay: bool,
    pub align_origins: bool,
    pub enable_proxies: bool,
}

impl Default for PreviewFlags {
    fn default() -> Self {
        Self {
            physics_overlay: false,
            align_origins: true,
            enable_proxies: true,
        }
    }
}

/// Parsed CLI options for `stage-preview`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliArgs {
    pub left: PathBuf,
    pub right: Option<PathBuf>,
    pub snapshot: Option<PathBuf>,
    pub preset: PresetSelection,
    pub mode: RenderMode,
    pub flags: PreviewFlags,
    pub width: u32,
    pub height: u32,
    pub max_tex_dim: u32,
    pub usmap: Option<PathBuf>,
    pub show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            left: PathBuf::new(),
            right: None,
            snapshot: None,
            preset: PresetSelection::default(),
            mode: RenderMode::Pbr,
            flags: PreviewFlags::default(),
            width: 1920,
            height: 960,
            max_tex_dim: 512,
            usmap: None,
            show_help: false,
        }
    }
}

impl CliArgs {
    pub fn parse_from_iter<I, S>(iter: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut args_iter = iter.into_iter().map(Into::into);
        // Skip argv[0]
        let _ = args_iter.next();

        let mut out = Self::default();
        let mut left_set = false;

        while let Some(arg) = args_iter.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    out.show_help = true;
                    return Ok(out);
                }
                "--left" => {
                    out.left = PathBuf::from(next_value(&mut args_iter, "--left")?);
                    left_set = true;
                }
                "--right" => {
                    out.right = Some(PathBuf::from(next_value(&mut args_iter, "--right")?));
                }
                "--snapshot" => {
                    out.snapshot = Some(PathBuf::from(next_value(&mut args_iter, "--snapshot")?));
                }
                "--at" => {
                    out.preset = PresetSelection::parse(&next_value(&mut args_iter, "--at")?)?;
                }
                "--mode" => {
                    out.mode = RenderMode::parse(&next_value(&mut args_iter, "--mode")?)?;
                }
                "--physics" => {
                    out.flags.physics_overlay = true;
                }
                "--no-align" => {
                    out.flags.align_origins = false;
                }
                "--no-proxies" => {
                    out.flags.enable_proxies = false;
                }
                "--width" => {
                    let raw = next_value(&mut args_iter, "--width")?;
                    out.width = raw
                        .parse::<u32>()
                        .with_context(|| format!("Invalid --width '{raw}'"))?;
                }
                "--height" => {
                    let raw = next_value(&mut args_iter, "--height")?;
                    out.height = raw
                        .parse::<u32>()
                        .with_context(|| format!("Invalid --height '{raw}'"))?;
                }
                "--max-tex-dim" => {
                    let raw = next_value(&mut args_iter, "--max-tex-dim")?;
                    out.max_tex_dim = raw
                        .parse::<u32>()
                        .with_context(|| format!("Invalid --max-tex-dim '{raw}'"))?;
                }
                "--usmap" => {
                    out.usmap = Some(PathBuf::from(next_value(&mut args_iter, "--usmap")?));
                }
                other => {
                    bail!("Unknown argument '{other}'. Pass --help for usage.");
                }
            }
        }

        if !left_set {
            bail!("Missing required --left <DIR> argument. Pass --help for usage.");
        }
        if out.width < 64 || out.height < 64 {
            bail!(
                "Dimensions {}x{} are too small (minimum 64x64)",
                out.width,
                out.height
            );
        }
        if out.max_tex_dim < 16 {
            bail!("--max-tex-dim {} must be >= 16", out.max_tex_dim);
        }
        Ok(out)
    }

    pub const fn help_text() -> &'static str {
        "stage-preview — UE 5.6 left-handed Z-up split-screen stage preview renderer\n\
         \n\
         USAGE:\n\
           stage-preview --left <DIR> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --left <DIR>             Left (or sole) cooked legacy stage directory\n\
           --right <DIR>            Optional right cooked legacy stage directory (split-screen)\n\
           --snapshot <OUT.png>     Render headless offscreen GPU snapshot to PNG and exit\n\
           --at <PRESET>            Camera preset: start | corner2 | verge | mudrut | hairpin | ground | mid | overview | all (default: start)\n\
           --mode <MODE>            Shading mode: pbr | backface | normals (default: pbr)\n\
           --physics                Enable BakedData collision wireframe + route centerline overlay\n\
           --no-align               Disable automatic split-screen origin alignment when stage shifts differ\n\
           --no-proxies             Disable stylized proxy meshes for external stock ACR foliage HISMs\n\
           --width <PX>             Output/window width in pixels (default: 1920)\n\
           --height <PX>            Output/window height in pixels (default: 960)\n\
           --max-tex-dim <PX>       Max decoded texture dimension (default: 512)\n\
           --usmap <PATH>           Explicit path to UE 5.6 .usmap schema (auto-discovered if omitted)\n\
           -h, --help               Show this help text\n\
         \n\
         INTERACTIVE CONTROLS:\n\
           WASD + QE                Move camera (Shift = 5x speed, scroll adjusts speed)\n\
           Right-Click Drag         Look around\n\
           1..8                     Jump to start / corner2 / verge / mudrut / hairpin / ground / mid / overview preset\n\
           B                        Toggle Backface Debug (magenta single-sided back-faces)\n\
           N                        Toggle World Normals mode\n\
           P                        Toggle BakedData physics collision + route overlay\n\
           F12                      Save PNG snapshot\n\
           Esc                      Quit\n"
    }
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    iter.next()
        .with_context(|| format!("Expected a value after {flag}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_snapshot_split_screen_args() {
        let args = CliArgs::parse_from_iter([
            "stage-preview",
            "--left",
            "left_dir",
            "--right",
            "right_dir",
            "--snapshot",
            "out.png",
            "--at",
            "all",
            "--mode",
            "backface",
            "--physics",
            "--no-proxies",
            "--width",
            "1280",
            "--height",
            "720",
        ])
        .unwrap();

        assert_eq!(args.left, PathBuf::from("left_dir"));
        assert_eq!(args.right, Some(PathBuf::from("right_dir")));
        assert_eq!(args.snapshot, Some(PathBuf::from("out.png")));
        assert_eq!(args.preset, PresetSelection::All);
        assert_eq!(args.mode, RenderMode::Backface);
        assert!(args.flags.physics_overlay);
        assert!(!args.flags.enable_proxies);
        assert_eq!(args.width, 1280);
        assert_eq!(args.height, 720);
        assert_eq!(
            CameraPreset::parse("corner2").unwrap(),
            CameraPreset::Corner2
        );
        assert_eq!(CameraPreset::parse("verge").unwrap(), CameraPreset::Verge);
        assert_eq!(CameraPreset::parse("mudrut").unwrap(), CameraPreset::Mudrut);
        assert_eq!(
            CameraPreset::parse("hairpin").unwrap(),
            CameraPreset::Hairpin
        );
        assert_eq!(CameraPreset::parse("ground").unwrap(), CameraPreset::Ground);
    }

    #[test]
    fn rejects_missing_left_and_invalid_mode() {
        assert!(CliArgs::parse_from_iter(["stage-preview", "--width", "800"]).is_err());
        assert!(
            CliArgs::parse_from_iter(["stage-preview", "--left", "dir", "--mode", "wire"]).is_err()
        );
    }
}
