# ADR-0001: Adopt Clean-Slate Supernova ACR 0.7 Compiler Architecture

- **Status**: Accepted
- **Date**: 2026-12-23
- **Crates affected**: `stage-core`, `ue-iostore`, `ue-asset`, `wrcg-formats`, `acr-builder`, `stage-studio`, `stage-studio-ui`

## Context

A first-principles audit of official Supernova **Assetto Corsa Rally 0.7** IoStore packages (52,659 cataloged assets across `pakchunk0..54`, 44 extracted `.uasset` definitions, 8 official persistent/World-Partition level dumps, and `acr_stage.usmap` v4 reflection schemas) established the target architecture required for native ACR 0.7 stages and highlighted five structural anti-patterns to avoid:

1. **Monolithic `.umap` & duplicate RVT writers**: Packing all terrain tiles, props, groundcover instances, crowds, and duplicate invisible terrain meshes into a single persistent `.umap` causes huge serialization spikes and poor runtime streaming. Official ACR 0.7 stages instead split into a lean persistent `.umap`, 9–829 spatial-hash streaming cells (`_Generated_/<hash>.umap`), baked `WorldPartitionHLOD` proxies, and pre-baked streaming virtual textures (`bUseStreamingMipsOnly = true`) with zero duplicate terrain meshes.
2. **Discarded `_IOR` textures & minimal material templates**: Cloning only a handful of stock MICs and discarding WRCG `_IOR` (`StructureMap`) textures produces flat/plastic surfaces and forfeits ACR 0.7's dynamic rain wetness, puddle masks, tyre rubbering, and dynamic weather snow.
3. **Intermediate disk caches & post-hoc repair passes**: Relying on intermediate staging files and post-hoc mutation passes couples the compiler to slow disk I/O and brittle ordering.
4. **Incomplete Kunos DM `BakedDataContainer`**: Official ACR 0.7 `DA_<Stage>BakedData` uses a 6-slot schema (`BakedMeshCollisionData`, `BakedSimpleCollisionData`, `DataLayerToMeshCollisionDataIndices`, `DataLayerToSimpleCollisionDataIndices`, `BakedSplinesData`, `DataLayerToSplineDataIndices`) and populates `MeshColliderData.Colors` for `MeshVertexDataMapping` (ideal-line grip/rubbering, rain wetness/puddles, snow trajectory). Omitting `BakedSimpleCollisionData` (tree/pole/barrier primitive capsules and boxes), `BakedSplinesData`, vertex-color masks, or ACR 0.7's regional and winter `DMPhysicalMaterial`s degrades driving feel.
5. **Static foliage, flat reflections, and single-tier crowds**: Official ACR 0.7 stages combine `CustomGrassRegistererComponent` + `BC_InteractiveGrassManager_C` + `ReplaceableFoliageISMC`, road-corridor relit `BoxReflectionCapture` arrays (111–155 per stage), true-GPS `BC_DMSky_*`, `WeatherOcclusionVolume`, scheduled night lamps, and two-tier crowds (`CrowdSetup` + `HighResCrowdSetup`) with oriented ambient sound volumes.

## Decision

We standardize on a clean-slate, three-stage pure-Rust compiler targeting native Supernova ACR 0.7 subsystems while preserving the strict downward crate DAG defined in `AGENTS.md`:

```text
wrcg-formats (Frontend IR) -> acr-builder (Domain Passes) -> ue-asset + ue-iostore (UE 5.6 Backend)
```

### 1. Native 350 m World Partition, `MI_TrackHLOD`, and Pre-Baked `SVT_<Stage>`
- Emit a clean three-layer level layout:
  1. **Lean persistent `.umap`**: Global managers (`BC_DMSky_*`, `BC_WeatherActor_C`, `BC_DynamicReflection_C`, `BC_InteractiveGrassManager_C`, `CustomGrassRegisterer`, `BC_CrowdSystemManager_<Region>_C`, `BC_EnvAudioManager_C`, `BC_EnvironmentLightsManager_C`, `BC_PerTrackGraphicsSettings_C`, `BC_TrackAvatar_C`, `BC_CarDestructionManager_C`, `BC_CockpitLighting_C`), `RuntimeVirtualTextureVolume`, `WorldPartitionHLOD` actors, road-corridor `BoxReflectionCapture`s, `BP_TreelinesContainer_C`, and Service Park actors.
  2. **350 m streaming cells (`_Generated_/<hash>.umap`)**: Driven by `WorldPartitionRuntimeSpatialHash` (`MainGrid`: `CellSize = 35000 cm`, `LoadingRange = 64000 cm`, `bBlockOnSlowStreaming = false`), housing `TrackTile`s, 256 m foliage/grass containers, decals, crowd spawners, marshals, destructibles, rally tape, and street lamps.
  3. **Gameplay sublevel**: `SplinesActor`, `RaceSector`, `PacenoteSetupActor`, start/end sequence triggers, `BC_ReplayCamerasActor_C`, and `BC_PostRaceCamera_C`.
- Synthesize per-cell `WorldPartitionHLOD` proxy meshes bound via `SourceCellGuid` and shaded with `/Game/Environments/RallyShared/HLODLayers/MI_TrackHLOD`.
- Bake `RVT_<Stage>` (`MaterialType = BaseColor`, `TileCount = 6`) and `SVT_<Stage>` (`StreamLowMips = 12`, `bUseStreamingMipsOnly = true`) directly in memory (`ue-asset::svt`) from the WRCG terrain albedo composite, eliminating `WrcgRvtWriter_*` duplicate actors and runtime GPU RVT rendering overhead.

### 2. Semantic PBR Material Compiler (`_IOR -> _L` ORM)
- Extract typed semantic material metadata (`WrcgMaterialClass`, texture slots `_DIFF`/`_NRM`/`_IOR`, UV tiling, tint, alpha-test/two-sided flags) from `.PMA` and `.PRM` inputs in `wrcg-formats` (`p3d.rs`, `prm.rs`).
- Route materials via `AcrMasterMaterial` (`ue-asset::pbr`) to official ACR 0.7 shader families:
  - Roads -> `M_AsphaltMaster_Adv` / `M_RoadSurface_Layered` (enabling dynamic wetness, puddles, tyre rubbering, and weather snow).
  - Terrain -> `M_TerrainMaster_light` (9-layer splat with `MasksA`/`MasksB`, tile normals, `EnableSnowLayer`).
  - Props, decals, water, foliage -> `M_Simple` (opaque/masked/snow/emissive), `M_MasterDecals_WorldSpace`, `M_Water`, `M_SpeedTree`, `M_GrassNew`, `M_TrackHLOD`.
- Transcode textures purely in memory with zero intermediate disk caches: `_DIFF` -> sRGB BC7/BC1 `_B`, `_NRM` -> BC5 tangent-space `_N`, and `_IOR` (`StructureMap`) -> linear ORM `_L` (`R = Ambient Occlusion`, `G = Roughness`, `B = Metallic`) with surface-calibrated defaults and `Simple_Use_Occlusion/Roughness/Metallic_Texture` switches.

### 3. Full 6-Slot ACR 0.7 Kunos DM `BakedDataContainer`
- Upgrade `acr-builder::bakeddata` to emit all 6 ACR 0.7 `BakedDataContainer` slots:
  - `BakedMeshCollisionData` with real per-vertex `[R, G, B, A]` masks in `MeshColliderData.Colors` derived from route centerline distance and curvature for `MeshVertexDataMapping` (R = ideal-line grip/rubbering, B = wetness/puddle depth, A = road-to-verge transition).
  - `BakedSimpleCollisionData` (`SimpleColliderAggregatedData`: primitive `Boxes`, `Spheres`, and `Capsules`) for tree trunks, poles, and roadside barriers instead of triangle soup.
  - `BakedSplinesData` (`AISplineData`) plus per-DataLayer stride tables (`DataLayerToMeshCollisionDataIndices`, `DataLayerToSimpleCollisionDataIndices`, `DataLayerToSplineDataIndices`) supporting Forward/Reverse variants.
- Expand physical material mapping via a typed `AcrRegion` selector to ACR 0.7's regional and winter `DMPhysicalMaterial` catalog (`PM_SurfaceGrassFinland`, `PM_SurfaceGrassGreece`, `PM_SurfaceGrassWales`, `PM_SurfaceDeepSnowLivigno`, `PM_SurfaceDeepSnowSweden`, `PM_SurfaceIceLivigno`, `PM_SurfaceSnowBankSweden`, `PM_SurfaceSnowSweden`, `PM_WallSnow`, `PM_WallWoodTreeTrunks`), while retaining backward-compatible 39-entry `DA_WrcgPhysMaterialsMapping` indexing for legacy packages and oracle fixtures.

### 4. Interactive Vegetation, Relit Reflections & Two-Tier Crowds
- **Vegetation**: Partition groundcover into 256 m `PCGGrassContainer_25600_*` actors (`CustomGrassRegistererComponent`, 100–150 m cull, `bEnableDensityScaling = true`, shadows & DFL disabled) and trees into 256 m `InstancedFoliageActor_25600_*` (`M_SpeedTree` with impostors) inside 350 m WP cells, wired to `BC_InteractiveGrassManager_C`, `CustomGrassRegisterer`, `ReplaceableFoliageISMC`, and `BP_TreelinesContainer_C`.
- **Lighting & Reflections**: Emit road-corridor `BoxReflectionCapture` actors (`bRelight = true`, `bBoxCenterFollowsCamera = true`, `BoxTransitionDistance = 300 cm`), `BC_DynamicReflection_C`, true-GPS `BC_DMSky_*` with volumetric fog (`VolumetricFogDistance = 15000 cm`), `WeatherOcclusionVolume` in tunnels/tents, `BC_EnvAudioManager_C` + `SplineEnvAudioComponent`, and `BC_EnvironmentLightsManager_C` + `EnvLitEntityControllerBase` scheduled night lamps.
- **Crowds & Rally Atmosphere**: Emit region-matched `BC_CrowdSystemManager_<Region>_C` (temperature-driven seasonal clothing), two-tier `BC_CrowdSystemSpawnerBakedActor_C` (`CrowdSetup` mass VAT spectators + `HighResCrowdSetup` close-up modular characters with `SlopeDegrees` alignment), `BC_CrowdManagedAmbientSound_C` OBBs, `BC_Marshal_C`, and simulated breakable `BC_*TapeActor_C` rally tape.

### Prioritized Implementation Order
- **P0**: 6-slot ACR 0.7 `BakedDataContainer` + vertex colors + regional `PM_*` (`acr-builder`); semantic PBR `.PMA`/`.PRM` extraction (`wrcg-formats`), `_IOR -> _L` ORM compiler & `SVT_<Stage>` baker (`ue-asset`); 350 m World Partition + `MI_TrackHLOD` emitter (`ue-asset`, `acr-builder`).
- **P1**: `CustomGrassRegistererComponent` + `BC_InteractiveGrassManager_C` + `ReplaceableFoliageISMC`; road-corridor `BoxReflectionCapture`, true-GPS `BC_DMSky_*`, `WeatherOcclusionVolume`, and scheduled night lamps.
- **P2**: Two-tier crowds, `BC_CrowdManagedAmbientSound_C` OBBs, breakable `BC_*TapeActor_C`, and `SplineEnvAudioComponent`.

## Trade-offs & Consequences

- **Benefits**:
  - Driving feel parity with official Supernova ACR 0.7 stages (dynamic grip lines, puddles, virtual rutting, snow/ice traction, non-snagging primitive tree capsules).
  - Visual and frame-rate parity (real ACR 0.7 PBR/weather masters, 640 m World Partition streaming, HLOD distant terrain, zero runtime RVT terrain re-rendering).
  - Single-pass, Rayon-parallel in-memory Rust compilation with zero Python/.NET runtime dependencies and zero intermediate `.npy`/`.npz` disk caches.
  - Strict downward crate boundaries (`stage-core` <- `{ue-iostore, ue-asset, wrcg-formats}` <- `acr-builder` <- `{stage-studio, stage-studio-ui}`) keep leaf crates fast to compile and independently unit-testable.
- **Costs / Accepted trade-offs**:
  - **Incremental migration**: While P0–P2 passes roll out, `acr-builder::bakeddata` maintains dual-format support (preserving byte-exact compatibility with the existing `DA_WrcgDePanzerplatteBakedData.uexp` oracle fixture and 39-entry legacy `PHYSICS_ORDER`) until the full World Partition stage emitter supersedes the legacy single-level builder.
  - **Stock shaders & lighting probes**: We reuse official ACR 0.7 master materials, regional `BC_DMSky_*` lighting rigs, and relit `BoxReflectionCapture`s rather than writing custom HLSL shaders or an offline Kunos DM Irradiance Probe Brick / `PrecomputedShadowsMaps` ray-tracer. We will revisit offline probe baking only if relit road-corridor captures prove insufficient on heavily forested or tunnel-dense stages.
  - **Schema dependency**: Binary asset emission remains pinned to `bin/acr_stage.usmap` and verified via `ue_asset::CompatDatabase`; upstream ACR updates require running `stage-studio inspect-usmap --diff` and `verify-compat` before shipping builds against a new game patch.
- **Programmatic enforcement**:
  - Downward-only crate dependencies enforced by `rust/Cargo.toml` and member `Cargo.toml` manifests (pruned of unused dependencies).
  - Workspace lints (`unsafe_code = "deny"`, `clippy::all = "deny"`, `clippy::pedantic = "warn"`, `clippy::unwrap_used = "warn"`, `clippy::print_stdout = "warn"`) and `rust/clippy.toml` disallowed-method guardrails (`std::process::exit`, `std::fs::remove_dir_all`, `std::env::home_dir`) enforced cleanly without suppression spraying.
  - Behavioral and byte-exact invariant tests across `stage-core`, `ue-iostore`, `wrcg-formats`, `ue-asset`, and `acr-builder`.

## Verification

```powershell
# Format, typecheck, and strict Clippy gate across the core workspace
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo check --manifest-path rust/Cargo.toml --workspace --all-targets --offline
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets --offline -- -D warnings

# Unit & behavioral invariant tests (including PBR ORM, SVT mipmaps, 6-slot BakedData, IoStore & core fs_ops)
cargo test --manifest-path rust/Cargo.toml --workspace --offline

# End-to-end release smoke check
cargo build --manifest-path rust/Cargo.toml --release --offline
.\rust\target\release\stage-studio.exe export panzerplatte --workers 8
```
