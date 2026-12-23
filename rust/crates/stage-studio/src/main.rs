use acr_builder::{
    BakedDataUexp, ExportOptions, check_installed, inspect_baked_uasset, repair_installed,
    rollback_repair, run_stage_export,
};
use anyhow::{Context, Result, bail};
use stage_core::config::{PackConfig, StageBuildConfig, StageStatus};
use stage_core::{
    InstallsConfig, MemoryBudget, WorkerBudget, find_game_installs, real_user_profile,
};
use std::collections::BTreeMap;
use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use ue_asset::{CompatDatabase, DataTableAsset, UAssetPackage, Usmap};
use ue_iostore::{
    InstalledState, IoStoreToc, compress_container, installed_stage_states, needs_repack,
    repair_bootstrap,
};

macro_rules! outln {
    ($($arg:tt)*) => {{
        let _ = writeln!(io::stdout().lock(), $($arg)*);
    }};
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(1)
        }
    }
}

fn find_tool_root() -> PathBuf {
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

fn print_usage() {
    outln!(
        "\
Stage Studio (Pure-Rust Standalone Engine — zero Python, zero .NET)

USAGE:
    stage-studio <COMMAND> [OPTIONS]

COMMANDS:
    configure [--auto] [--wrcg <DIR>] [--acr <DIR>] [--profile <DIR>] [--workers <N>]
        Save local game paths to custom/installs.json (supports Steam auto-discovery)
    status
        Show configured stages, installed/built status, pack selection, and worker budget
    list [QUERY]
        List available stage build configs filtered by optional query
    export <SLUG> [--workers <N>] [--install] [--keep-wrcg]
        Run the native Rust stage build pipeline
    check-installed [--acr <DIR>] [--profile <DIR>] [--report <FILE>]
        Audit installed WRCG containers in ACR Saved/Paks (exit 0/2/3)
    repair-installed [--apply | --dry-run] [--acr <DIR>] [--profile <DIR>] [--report <FILE>]
        Plan or apply journaled lossless repairs on installed containers
    rollback-repair <REPAIR_ID> [--profile <DIR>]
        Restore a previous repair journal with SHA-256 tamper verification
    compress-toc <SRC.utoc> <DST.utoc> [--level <1..9>]
        Multi-threaded lossless Zlib compression for UE 5.6 IoStore containers
    repair-bootstrap <SRC.utoc> <DST.utoc>
        Losslessly uncompress ScriptObjects/ContainerHeader bootstrap blocks
    inspect-toc <FILE.utoc> [--list]
        Inspect UE 5.6 IoStore TOC v8 header, blocks, and directory index
    inspect-usmap <FILE.usmap> [--schema <NAME>] [--diff <NEWER.usmap>]
        Inspect UE 5.6 .usmap v4 schemas and diff versions natively
    inspect-uasset <FILE.uasset>
        Inspect UE 5.6 FPackageFileSummary and NameMap natively
    inspect-datatable <FILE.uasset> [--usmap <FILE.usmap>]
        Inspect a cooked UE 5.6 UDataTable row struct and row names natively
    inspect-baked <FILE.uasset>
        Inspect a cooked Kunos DM DA_*BakedData collision package natively
    verify-compat [--acr <DIR>]
        Verify ACR global.utoc & .usmap ABI hashes against compatibility.json
"
    );
}

fn run() -> Result<i32> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(0);
    }

    let root = find_tool_root();
    let cmd = args[0].as_str();
    let rest = &args[1..];

    match cmd {
        "configure" => cmd_configure(&root, rest),
        "status" | "pack" => cmd_status(&root),
        "list" => cmd_list(&root, rest),
        "export" => cmd_export(&root, rest),
        "check-installed" => cmd_maintenance(&root, rest, false, false),
        "repair-installed" => {
            let apply = rest.iter().any(|a| a == "--apply");
            cmd_maintenance(&root, rest, true, apply)
        }
        "rollback-repair" => cmd_rollback(&root, rest),
        "compress-toc" => cmd_compress_toc(rest),
        "repair-bootstrap" => cmd_repair_bootstrap(rest),
        "inspect-toc" => cmd_inspect_toc(rest),
        "inspect-usmap" => cmd_inspect_usmap(rest),
        "inspect-uasset" => cmd_inspect_uasset(rest),
        "inspect-datatable" => cmd_inspect_datatable(&root, rest),
        "inspect-baked" => cmd_inspect_baked(rest),
        "verify-compat" => cmd_verify_compat(&root, rest),
        other => bail!("Unknown command '{other}'. Run `stage-studio --help`."),
    }
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        if let Some(val) = args[i].strip_prefix(&format!("{flag}=")) {
            return Some(val.to_string());
        }
        i += 1;
    }
    None
}

fn clean_path(p: PathBuf) -> PathBuf {
    let abs = p.canonicalize().unwrap_or(p);
    let s = abs.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        abs
    }
}

fn default_acr_profile() -> PathBuf {
    real_user_profile()
        .join("AppData")
        .join("Local")
        .join("acr")
        .join("Saved")
        .join("Paks")
}

fn cmd_configure(root: &Path, args: &[String]) -> Result<i32> {
    let auto = args.iter().any(|a| a == "--auto");
    let (auto_wrcg, auto_acr) = if auto {
        find_game_installs()
    } else {
        (None, None)
    };

    let wrcg = flag_value(args, "--wrcg")
        .map(PathBuf::from)
        .or(auto_wrcg)
        .context("Missing --wrcg <DIR> (or pass --auto to auto-discover Steam libraries)")?;
    let acr = flag_value(args, "--acr")
        .map(PathBuf::from)
        .or(auto_acr)
        .context("Missing --acr <DIR> (or pass --auto to auto-discover Steam libraries)")?;
    let profile = flag_value(args, "--profile").map_or_else(default_acr_profile, PathBuf::from);
    let workers: usize = flag_value(args, "--workers")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let cfg = InstallsConfig {
        wrcg: clean_path(wrcg),
        acr: clean_path(acr),
        acr_profile: Some(profile),
        workers,
        install_after_export: true,
    };
    cfg.validate()?;
    cfg.save(root)?;
    outln!(
        "Saved local configuration to {}",
        root.join("custom/installs.json").display()
    );
    outln!("  WRCG:    {}", cfg.wrcg.display());
    outln!("  ACR:     {}", cfg.acr.display());
    outln!("  Profile: {}", cfg.resolved_profile().display());
    outln!("  Workers: {}", cfg.workers);
    Ok(0)
}

fn cmd_status(root: &Path) -> Result<i32> {
    let configs = StageBuildConfig::load_all(root)?;
    let pack = PackConfig::load(root)?;
    let installs = InstallsConfig::load(root).ok();

    let mem = MemoryBudget::query();
    let requested = installs.as_ref().map_or(4, |c| c.workers);
    let budget = WorkerBudget::compute(requested, false, mem);

    outln!("Stage Studio Root: {}", root.display());
    outln!(
        "Memory: {:.1} GiB phys avail / {:.1} GiB commit avail | Workers: {} general, {} terrain",
        mem.avail_phys_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        mem.avail_commit_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        budget.general_workers,
        budget.terrain_workers
    );

    let slugs: Vec<String> = configs.iter().map(|c| c.slug.clone()).collect();
    let installed_map = if let Some(ref inst) = installs {
        installed_stage_states(&inst.resolved_profile(), &slugs)?
    } else {
        BTreeMap::new()
    };

    outln!(
        "\n{:<16} {:<26} {:<10} {:<18} IN PACK",
        "SLUG",
        "STAGE",
        "SURFACE",
        "STATUS"
    );
    outln!("{}", "-".repeat(82));
    for cfg in &configs {
        let inst = installed_map
            .get(&cfg.slug)
            .map(|s| *s == InstalledState::Installed);
        let built = root
            .join("work")
            .join("acr")
            .join("rust-builds")
            .join(&cfg.slug)
            .join("summary.json")
            .is_file();
        let status = StageStatus::resolve(inst, built, true);
        let in_pack = if pack.stages.contains(&cfg.slug) {
            "yes"
        } else {
            "no"
        };
        let stage_label = cfg
            .stage_name
            .as_deref()
            .or(cfg.track_name.as_deref())
            .unwrap_or(&cfg.name);
        let surface = cfg.acr_surface.as_deref().unwrap_or("-");
        outln!(
            "{:<16} {:<26} {:<10} {:<18} {}",
            cfg.slug,
            stage_label,
            surface,
            status.label(),
            in_pack
        );
    }
    Ok(0)
}

fn cmd_list(root: &Path, args: &[String]) -> Result<i32> {
    let query = args.join(" ").to_ascii_lowercase();
    let configs = StageBuildConfig::load_all(root)?;
    let mut shown = 0usize;
    for cfg in configs {
        let hay = format!(
            "{} {} {} {} {}",
            cfg.slug,
            cfg.name,
            cfg.wrcg_level,
            cfg.stage_name.as_deref().unwrap_or(""),
            cfg.acr_surface.as_deref().unwrap_or("")
        )
        .to_ascii_lowercase();
        if query.is_empty() || hay.contains(&query) {
            outln!(
                "{:<16} {:<22} {:<18} {:<8} {}",
                cfg.slug,
                cfg.stage_id.as_deref().unwrap_or(&cfg.wrcg_level),
                cfg.stage_name.as_deref().unwrap_or(&cfg.name),
                cfg.acr_surface.as_deref().unwrap_or("-"),
                cfg.weather_distribution
                    .as_deref()
                    .or(cfg.weather_row.as_deref())
                    .unwrap_or("-")
            );
            shown += 1;
        }
    }
    outln!("\n{shown} stage config(s) matched.");
    Ok(0)
}

fn cmd_export(root: &Path, args: &[String]) -> Result<i32> {
    let slug = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .cloned()
        .context("Usage: stage-studio export <SLUG> [--workers N] [--install] [--keep-wrcg]")?;
    let workers: usize = flag_value(args, "--workers")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let opts = ExportOptions {
        slug,
        workers,
        install: args.iter().any(|a| a == "--install"),
        keep_wrcg: args.iter().any(|a| a == "--keep-wrcg"),
    };
    let summary = run_stage_export(root, &opts)?;
    outln!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(0)
}

fn cmd_maintenance(root: &Path, args: &[String], is_repair: bool, apply: bool) -> Result<i32> {
    let cfg = InstallsConfig::load(root).ok();
    let acr = flag_value(args, "--acr")
        .map(PathBuf::from)
        .or_else(|| cfg.as_ref().map(|c| c.acr.clone()))
        .or_else(|| find_game_installs().1)
        .context("Supply --acr <DIR> or run `stage-studio configure`")?;
    let profile = flag_value(args, "--profile")
        .map(PathBuf::from)
        .or_else(|| cfg.as_ref().map(InstallsConfig::resolved_profile))
        .unwrap_or_else(default_acr_profile);

    let report = if is_repair {
        repair_installed(root, &acr, &profile, apply)?
    } else {
        check_installed(root, &acr, &profile)?
    };

    if let Some(report_path) = flag_value(args, "--report") {
        stage_core::atomic_write_json(Path::new(&report_path), &report)?;
    }
    outln!("{}", serde_json::to_string_pretty(&report)?);
    Ok(report.exit_code())
}

fn cmd_rollback(root: &Path, args: &[String]) -> Result<i32> {
    let repair_id = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .context("Usage: stage-studio rollback-repair <repair-ID> [--profile <DIR>]")?;
    let cfg = InstallsConfig::load(root).ok();
    let profile = flag_value(args, "--profile")
        .map(PathBuf::from)
        .or_else(|| cfg.as_ref().map(InstallsConfig::resolved_profile))
        .unwrap_or_else(default_acr_profile);
    rollback_repair(&profile, repair_id)?;
    outln!("Successfully rolled back {repair_id}.");
    Ok(0)
}

fn cmd_compress_toc(args: &[String]) -> Result<i32> {
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if positional.len() < 2 {
        bail!("Usage: stage-studio compress-toc <SRC.utoc> <DST.utoc> [--level 6]");
    }
    let level: u32 = flag_value(args, "--level")
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let report = compress_container(Path::new(positional[0]), Path::new(positional[1]), level)?;
    outln!("{}", serde_json::to_string_pretty(&report)?);
    Ok(0)
}

fn cmd_repair_bootstrap(args: &[String]) -> Result<i32> {
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if positional.len() < 2 {
        bail!("Usage: stage-studio repair-bootstrap <SRC.utoc> <DST.utoc>");
    }
    let sha = repair_bootstrap(Path::new(positional[0]), Path::new(positional[1]))?;
    outln!("Bootstrap blocks repaired; verified payload SHA-256: {sha}");
    Ok(0)
}

fn cmd_inspect_toc(args: &[String]) -> Result<i32> {
    let path = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .context("Usage: stage-studio inspect-toc <FILE.utoc> [--list]")?;
    let toc = IoStoreToc::open(Path::new(path))?;
    outln!("File:            {}", toc.path.display());
    outln!("Version:         {} (UE 5.6)", toc.version);
    outln!("Chunks:          {}", toc.chunk_count);
    outln!(
        "Blocks:          {} (block_size={} B)",
        toc.block_count,
        toc.block_size
    );
    outln!("Methods:         {:?}", toc.methods);
    outln!("Compressed:      {}", toc.is_compressed());
    outln!("Bootstrap blks:  {}", toc.bootstrap_blocks.len());
    outln!("Mem-mapped blks: {}", toc.memory_blocks.len());
    outln!("Needs repack:    {}", needs_repack(&toc));

    if args.iter().any(|a| a == "--list") {
        let (mount, entries) = toc.parse_directory_index()?;
        outln!("MountPoint:      {mount}");
        outln!("Entries ({}):", entries.len());
        for e in entries.iter().take(200) {
            outln!(
                "  [{:>5}] type={} {}",
                e.chunk_index,
                e.chunk_id.chunk_type(),
                e.path
            );
        }
        if entries.len() > 200 {
            outln!("  ... ({} more)", entries.len() - 200);
        }
    }
    Ok(0)
}

fn cmd_inspect_usmap(args: &[String]) -> Result<i32> {
    let path = args.iter().find(|a| !a.starts_with('-')).context(
        "Usage: stage-studio inspect-usmap <FILE.usmap> [--schema NAME] [--diff NEWER.usmap]",
    )?;
    let usmap = Usmap::open(Path::new(path))?;
    outln!("USMAP:   {path}");
    outln!("Version: {}", usmap.version);
    outln!("Names:   {}", usmap.names.len());
    outln!("Enums:   {}", usmap.enums.len());
    outln!("Schemas: {}", usmap.schemas.len());

    if let Some(schema_name) = flag_value(args, "--schema") {
        let flat = usmap.flattened_properties(&schema_name);
        outln!(
            "\nFlattened properties for '{schema_name}' ({} slots):",
            flat.len()
        );
        for (slot, (name, arr_idx, pt)) in flat.iter().enumerate() {
            outln!("  [{slot:>3}] {name}[{arr_idx}] : {pt:?}");
        }
    }

    if let Some(newer_path) = flag_value(args, "--diff") {
        let newer = Usmap::open(Path::new(&newer_path))?;
        let diffs = usmap.diff_schemas(&newer);
        outln!(
            "\nSchema diffs against {newer_path} ({} changed):",
            diffs.len()
        );
        for (name, (removed, added)) in diffs.iter().take(40) {
            outln!("  {name}: -{removed:?} +{added:?}");
        }
    }
    Ok(0)
}

fn cmd_inspect_uasset(args: &[String]) -> Result<i32> {
    let path = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .context("Usage: stage-studio inspect-uasset <FILE.uasset>")?;
    let pkg = UAssetPackage::open(Path::new(path))?;
    outln!("File:         {path}");
    outln!("LegacyVer:    {}", pkg.summary.legacy_file_version);
    outln!("FolderName:   {}", pkg.summary.folder_name);
    outln!("PackageFlags: 0x{:08X}", pkg.summary.package_flags);
    outln!("NameCount:    {}", pkg.name_map.len());
    outln!("ExportCount:  {}", pkg.summary.export_count);
    outln!("ImportCount:  {}", pkg.summary.import_count);
    outln!("UExpBytes:    {}", pkg.raw_uexp.len());
    Ok(0)
}

fn cmd_inspect_datatable(root: &Path, args: &[String]) -> Result<i32> {
    let path = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .context("Usage: stage-studio inspect-datatable <FILE.uasset> [--usmap <FILE.usmap>]")?;
    let usmap_path = flag_value(args, "--usmap")
        .map_or_else(|| root.join("bin").join("acr_stage.usmap"), PathBuf::from);
    let usmap = Usmap::open(&usmap_path)?;
    let dt = DataTableAsset::read_from_files(Path::new(path), &usmap)?;
    outln!("File:       {path}");
    outln!("FolderName: {}", dt.header.folder_name);
    outln!("RowStruct:  {}", dt.row_struct_name);
    outln!("Rows:       {}", dt.rows.len());
    for row in dt.rows.iter().take(40) {
        outln!("  - {} ({} fields)", row.row_name, row.fields.len());
    }
    if dt.rows.len() > 40 {
        outln!("  ... ({} more)", dt.rows.len() - 40);
    }
    Ok(0)
}

fn cmd_inspect_baked(args: &[String]) -> Result<i32> {
    let path = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .context("Usage: stage-studio inspect-baked <FILE.uasset>")?;
    let uasset_path = Path::new(path);
    let hdr = inspect_baked_uasset(uasset_path)?;
    let uexp = std::fs::read(uasset_path.with_extension("uexp"))?;
    let parsed = BakedDataUexp::parse(&uexp)?;
    outln!("File:       {path}");
    outln!("FolderName: {}", hdr.folder_name);
    outln!(
        "Names:      {} | Imports: {} | Exports: {}",
        hdr.name_map.len(),
        hdr.import_count,
        hdr.export_count
    );
    outln!(
        "Meshes:     {} | Strides: {}",
        parsed.meshes.len(),
        parsed.strides.len()
    );
    outln!(
        "Vertices:   {} | Triangles: {}",
        parsed.total_vertices(),
        parsed.total_triangles()
    );
    Ok(0)
}

fn cmd_verify_compat(root: &Path, args: &[String]) -> Result<i32> {
    let db = CompatDatabase::load(root)?;
    outln!("Schema ID:               {}", db.schema_id);
    outln!("Pinned global.utoc SHA:  {}", db.global_catalog_sha256);
    outln!("Pinned current.usmap:    {}", db.current_mapping_sha256);
    outln!("Tracked schema changes:  {}", db.changes.len());
    outln!("Affected classes:        {}", db.affected_classes.len());
    outln!("Fixed physics_order len: {}", db.physics_order.len());

    let usmap_sha = stage_core::sha256_file(&root.join("bin/acr_stage.usmap"))?;
    outln!(
        "bin/acr_stage.usmap:     {} ({})",
        usmap_sha,
        if usmap_sha == db.current_mapping_sha256 {
            "MATCH"
        } else {
            "MISMATCH"
        }
    );

    if let Some(acr) = flag_value(args, "--acr")
        .map(PathBuf::from)
        .or_else(|| InstallsConfig::load(root).ok().map(|c| c.acr))
        .or_else(|| find_game_installs().1)
    {
        let paks = acr.join("acr/Content/Paks");
        match db.verify_acr_catalog(&paks) {
            Ok(()) => outln!("ACR global.utoc:         MATCH ({})", paks.display()),
            Err(e) => {
                outln!("ACR global.utoc:         FAIL ({e})");
                return Ok(3);
            }
        }
    }
    Ok(0)
}
