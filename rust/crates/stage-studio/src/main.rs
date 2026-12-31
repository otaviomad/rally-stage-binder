use acr_builder::{
    BakedDataUexp, BinaryStageMenuEntry, DeployOptions, DeployStageSpec, ExportOptions,
    ExportSummary, check_installed, deploy_stage_and_menu, inspect_baked_uasset,
    read_binary_menu_tables, register_stage_in_binary_menu, repair_installed, rollback_repair,
    run_stage_export, write_binary_menu_tables,
};
use anyhow::{Context, Result, bail};
use stage_core::config::{StageBuildConfig, StageStatus};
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

fn find_tool_root() -> PathBuf {
    let explicit = env::var_os("STAGE_STUDIO_ROOT").map(PathBuf::from);
    let exe = env::current_exe().ok();
    let cwd = env::current_dir().ok();
    find_tool_root_from(explicit.as_deref(), exe.as_deref(), cwd.as_deref())
}

fn print_usage() {
    outln!(
        "\
Rally Stage Binder (Pure-Rust Standalone Engine — zero Python, zero .NET)

USAGE:
    stage-studio <COMMAND> [OPTIONS]

COMMANDS:
    configure [--auto] [--wrcg <DIR>] [--acr <DIR>] [--profile <DIR>] [--workers <N>]
        Save local game paths to custom/installs.json (supports Steam auto-discovery)
    status
        Show configured stages, installed/built status, and worker budget
    list [QUERY]
        List available stage build configs filtered by optional query
    export <SLUG> [--workers <N>] [--road-tile-res <512..4096>] [--install] [--keep-wrcg]
        Run the native Rust stage build pipeline (road-tile resolution defaults to stage config or 4096)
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
        "status" => cmd_status(&root),
        "list" => cmd_list(&root, rest),
        "export" => cmd_export(&root, rest),
        "deploy" => cmd_deploy(&root, rest),
        "build-menu" => cmd_build_menu(&root, rest),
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
    let installs = InstallsConfig::load(root).ok();

    let mem = MemoryBudget::query();
    let requested = installs.as_ref().map_or(4, |c| c.workers);
    let budget = WorkerBudget::compute(requested, false, mem);

    outln!("Rally Stage Binder Root: {}", root.display());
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

    outln!("\n{:<16} {:<26} {:<10} STATUS", "SLUG", "STAGE", "SURFACE");
    outln!("{}", "-".repeat(73));
    let mut built_summaries: Vec<ExportSummary> = Vec::new();
    for cfg in &configs {
        let inst = installed_map
            .get(&cfg.slug)
            .map(|s| *s == InstalledState::Installed);
        let summary_path = root
            .join("work")
            .join("acr")
            .join("rust-builds")
            .join(&cfg.slug)
            .join("summary.json");
        let built = summary_path.is_file();
        if built
            && let Ok(raw) = std::fs::read_to_string(&summary_path)
            && let Ok(summary) = serde_json::from_str::<ExportSummary>(&raw)
        {
            built_summaries.push(summary);
        }
        let status = StageStatus::resolve(inst, built, true);
        let stage_label = cfg
            .stage_name
            .as_deref()
            .or(cfg.track_name.as_deref())
            .unwrap_or(&cfg.name);
        let surface = cfg.acr_surface.as_deref().unwrap_or("-");
        outln!(
            "{:<16} {:<26} {:<10} {}",
            cfg.slug,
            stage_label,
            surface,
            status.label()
        );
    }
    if !built_summaries.is_empty() {
        outln!("\nACR 0.7 local build metrics:");
        for summary in &built_summaries {
            outln!("  {:<16} {}", summary.slug, format_acr07_metrics(summary));
        }
    }
    Ok(0)
}

fn format_acr07_metrics(s: &ExportSummary) -> String {
    format!(
        "WP cells={} | PBR ORM={} | SVT mips={} | Refl={} | SimpleColl={} | Grass={} ({}) | NearTree={} | FarTree={} | RVT={} | Crowds={} ({} spec, {} chair, {} smoke) | IoStore={} chunks ({} blks) | {:.2}s",
        s.wp_cells,
        s.pbr_orm_textures,
        s.svt_mips,
        s.reflection_captures,
        s.simple_colliders,
        s.grass_containers,
        s.grass_hism_instances,
        s.near_tree_hism_instances,
        s.far_tree_hism_instances,
        s.rvt_volumes,
        s.crowd_spawners,
        s.crowd_spectators,
        s.crowd_chair_props,
        s.crowd_smoke_props,
        s.iostore_chunks,
        s.iostore_blocks,
        s.elapsed_secs,
    )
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

fn parse_road_tile_res_override(args: &[String]) -> Result<Option<u32>> {
    let Some(raw) = flag_value(args, "--road-tile-res") else {
        return Ok(None);
    };
    let parsed: u32 = raw
        .parse()
        .with_context(|| format!("--road-tile-res expects a positive integer, got '{raw}'"))?;
    Ok(Some(parsed))
}

fn cmd_export(root: &Path, args: &[String]) -> Result<i32> {
    let slug = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .cloned()
        .context(
            "Usage: stage-studio export <SLUG> [--workers N] [--road-tile-res N] [--install] [--keep-wrcg]",
        )?;
    let workers: usize = flag_value(args, "--workers")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let road_tile_resolution = parse_road_tile_res_override(args)?;
    let opts = ExportOptions {
        slug,
        workers,
        install: args.iter().any(|a| a == "--install"),
        keep_wrcg: args.iter().any(|a| a == "--keep-wrcg"),
        road_tile_resolution,
    };
    let summary = run_stage_export(root, &opts)?;
    eprintln!(
        "ACR 0.7 build [{}]: {}",
        summary.slug,
        format_acr07_metrics(&summary)
    );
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

fn cmd_deploy(root: &Path, args: &[String]) -> Result<i32> {
    let mut positional = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if matches!(args[i].as_str(), "--menu" | "--profile") {
            i += 2;
            continue;
        }
        if !args[i].starts_with('-') {
            positional.push(args[i].clone());
        }
        i += 1;
    }
    if positional.len() < 2 {
        bail!("Usage: stage-studio deploy <SLUG> <STAGE.utoc> [--menu <MENU.utoc>]");
    }
    let slug = positional[0].clone();
    let stage_utoc_src = PathBuf::from(&positional[1]);
    let menu_utoc_src = flag_value(args, "--menu").map(PathBuf::from);
    let installs = InstallsConfig::load(root)
        .context("Run `stage-studio configure --auto` before deploying")?;
    let profile =
        flag_value(args, "--profile").map_or_else(|| installs.resolved_profile(), PathBuf::from);

    let report = deploy_stage_and_menu(
        &DeployStageSpec {
            slug,
            stage_utoc_src,
            menu_utoc_src,
            baseline_menu_dir: None,
            incoming_menu_dir: None,
            active_track_rows: Vec::new(),
        },
        &DeployOptions {
            tool_root: root.to_path_buf(),
            acr_profile: profile,
            acr_stock_paks: Some(installs.acr_stock_paks()),
            usmap_path: Some(root.join("bin/acr_stage.usmap")),
            wait_for_game_exit: true,
        },
    )?;
    outln!("{}", serde_json::to_string_pretty(&report)?);
    Ok(0)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    if !src.is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn parse_register_spec(raw: &str) -> Result<BinaryStageMenuEntry> {
    let parts: Vec<&str> = raw.split('|').collect();
    if parts.len() != 7 {
        bail!(
            "Invalid --register '{raw}': expected stage|variant|display|location|tpl_track|tpl_variant|length_km"
        );
    }
    let length_km: f32 = parts[6]
        .parse()
        .with_context(|| format!("Invalid length_km '{}'", parts[6]))?;
    Ok(BinaryStageMenuEntry {
        stage_name: parts[0].to_string(),
        variant_name: parts[1].to_string(),
        display_name: parts[2].to_string(),
        location_row: parts[3].to_string(),
        template_track_row: parts[4].to_string(),
        template_variant_row: parts[5].to_string(),
        length_km,
    })
}

fn cmd_build_menu(root: &Path, args: &[String]) -> Result<i32> {
    let baseline = PathBuf::from(
        flag_value(args, "--baseline-legacy")
            .context("Missing --baseline-legacy <DIR> (legacy root containing acr/Content)")?,
    );
    let out_utoc = PathBuf::from(flag_value(args, "--out").context("Missing --out <FILE.utoc>")?);

    let mut entries = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--register" && i + 1 < args.len() {
            entries.push(parse_register_spec(&args[i + 1])?);
            i += 2;
            continue;
        }
        i += 1;
    }

    let out_parent = out_utoc
        .parent()
        .context("--out path must have a parent directory")?;
    std::fs::create_dir_all(out_parent)?;
    let staging = out_parent.join(".menu-staging");
    if staging.is_dir() {
        stage_core::remove_dir_retry(&staging)?;
    }

    for rel in [
        "acr/Content/Data/Database/Main",
        "acr/Content/Data/Gameplay/PhysicalMaterials",
        "acr/Content/Data/UITextures/Tracks",
        "acr/Content/Environments/WrcgShared",
    ] {
        copy_dir_recursive(&baseline.join(rel), &staging.join(rel))?;
    }

    let usmap = Usmap::open(&root.join("bin/acr_stage.usmap"))?;
    let menu_dir = staging.join("acr/Content/Data/Database/Main");
    let mut tables = read_binary_menu_tables(&menu_dir, &usmap)?;
    for entry in &entries {
        register_stage_in_binary_menu(&mut tables, entry)?;
        eprintln!(
            "[build-menu] registered {} ({}) under {}",
            entry.stage_name, entry.display_name, entry.location_row
        );
    }
    write_binary_menu_tables(&tables, &menu_dir, &usmap)?;

    let retoc = root.join("bin/retoc/retoc.exe");
    let raw_utoc = out_utoc.with_extension("raw.utoc");
    let output = std::process::Command::new(&retoc)
        .args(["to-zen", "--version", "UE5_6"])
        .arg(&staging)
        .arg(&raw_utoc)
        .output()
        .with_context(|| format!("Failed to invoke {}", retoc.display()))?;
    if !output.status.success() {
        bail!(
            "retoc to-zen menu pack failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let report = compress_container(&raw_utoc, &out_utoc, 6)?;
    let raw_pak = raw_utoc.with_extension("pak");
    if raw_pak.is_file() {
        std::fs::rename(&raw_pak, out_utoc.with_extension("pak"))?;
    }
    for ext in ["utoc", "ucas", "pak"] {
        let p = raw_utoc.with_extension(ext);
        if p.is_file() {
            let _ = std::fs::remove_file(&p);
        }
    }
    let _ = stage_core::remove_dir_retry(&staging);

    let toc = IoStoreToc::open(&out_utoc)?;
    if needs_repack(&toc) {
        bail!(
            "Built menu container {} failed bootstrap check",
            out_utoc.display()
        );
    }
    outln!("{}", serde_json::to_string_pretty(&report)?);
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::{find_tool_root_from, parse_road_tile_res_override};
    use std::fs;

    #[test]
    fn find_tool_root_prefers_explicit_then_exe_then_cwd() {
        let base = std::env::temp_dir().join(format!(
            "rsb_cli_root_{}_{}",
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
        let exe = exe_root.join("bin/stage-studio.exe");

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
                Some(&base.join("missing/stage-studio.exe")),
                Some(&cwd_root)
            ),
            cwd_root
        );

        stage_core::remove_dir_retry(&base).unwrap();
    }

    #[test]
    fn road_tile_res_cli_flag_parses_value_and_defaults_to_none() {
        let args =
            |extra: &[&str]| -> Vec<String> { extra.iter().map(|s| (*s).to_string()).collect() };
        assert_eq!(
            parse_road_tile_res_override(&args(&["panzerplatte_rust", "--workers", "8"])).unwrap(),
            None
        );
        assert_eq!(
            parse_road_tile_res_override(&args(&["panzerplatte_rust", "--road-tile-res", "2048"]))
                .unwrap(),
            Some(2048)
        );
        assert_eq!(
            parse_road_tile_res_override(&args(&["panzerplatte_rust", "--road-tile-res=1024"]))
                .unwrap(),
            Some(1024)
        );
        assert!(
            parse_road_tile_res_override(&args(&["panzerplatte_rust", "--road-tile-res", "abc"]))
                .is_err()
        );
    }
}
