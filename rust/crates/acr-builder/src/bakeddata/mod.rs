//! Kunos DM `DA_*BakedData` (`BakedDataContainer`) binary reader & builder — full ACR 0.7 6-slot edition.
//!
//! Verified byte-for-byte against BOTH real cooked UE 5.6 oracle assets:
//! 1. `DA_WrcgDePanzerplatteBakedData.uexp` (2-slot legacy `00 02 01 03`: 557 `MeshColliderData`,
//!    424,105 vertices, 800,687 triangles, 557 `CollidersStride` entries).
//! 2. `DA_MainMenuWalesBakedData.uexp` (4-slot ACR 0.7 `00 09`: 16 `MeshColliderData`,
//!    2,398 `SimpleColliderAggregatedData` with 90 boxes & 2,678 capsules, 10 mesh strides,
//!    65 simple collider strides).
//!
//! Plus full UE 5.6 USMAP-verified support for slots 4 & 5 (`BakedSplinesData` `AISplineData`
//! and `DataLayerToSplineDataIndices`), `MeshVertexDataMapping` per-vertex `[R, G, B, A]`
//! trajectory/wetness/verge masks, and ACR 0.7 regional & winter `DMPhysicalMaterial` catalogs.

pub mod container;
mod io;
pub mod materials;
pub mod simple;
pub mod splines;
pub mod vertex_colors;

pub use container::{
    BakedCollisionBuilder, BakedDataPackageHeader, BakedDataUexp, CollidersStride,
    DataLayerStridesEntry, MeshColliderData, MeshColliderTransform, compress_index_strides,
    inspect_baked_uasset,
};
pub use materials::{
    ACR07_CATALOG_LEN, ACR07_REGIONAL_MATERIALS, ACR07_STOCK_PHYS_MATERIALS, AcrRegion,
    PHYSICS_ORDER, WALL_VERTICAL_THRESHOLD, acr07_phys_material_index, catalog_package_path,
    classify_wall_material, is_verified_acr07_stock_physmat, phys_material_index,
    phys_material_package_path, wrcg_surface_to_physmat, wrcg_surface_to_regional_physmat,
};
pub use simple::{
    COLLISION_ENABLED_QUERY_AND_PHYSICS, SimpleBoxCollider, SimpleCapsuleCollider,
    SimpleColliderAggregatedData, SimpleSphereCollider,
};
pub use splines::{
    AiSplineData, AiSplinePayloadData, DataLayerSplineIndicesEntry, GridData, GridElementData,
    GridElementHeightData, InterpolatingSplineData, SplineBuildSpec, SplinePointData,
};
pub use vertex_colors::{
    RouteColorSample, VertexColorMaskConfig, build_route_color_samples, compute_mesh_vertex_colors,
};

/// Convert a point from Unreal Engine Z-up `(x, y, z)` to Kunos DM Y-up `(x, z, -y)`.
#[inline]
pub fn ue_z_up_to_dm_y_up(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

/// Inverse conversion from Kunos DM Y-up `(x, y, z)` back to Unreal Engine Z-up `(x, -z, y)`.
#[inline]
pub fn dm_y_up_to_ue_z_up(v: [f32; 3]) -> [f32; 3] {
    [v[0], -v[2], v[1]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use std::fs;
    use std::path::Path;
    use ue_asset::package::UAssetHeader;
    use wrcg_formats::route::RoutePoint;

    fn make_curved_route() -> Vec<RoutePoint> {
        // 40 m straight along +X, then a 90-degree right bend of radius 25 m, then 30 m straight along -Y.
        let mut pts = Vec::new();
        let mut s = 0.0f64;
        for i in 0..=40 {
            pts.push(RoutePoint {
                s_m: s,
                pos: DVec3::new(f64::from(i), 0.0, 0.0),
            });
            s += 1.0;
        }
        let r = 25.0f64;
        let steps = 39usize;
        for k in 1..=steps {
            let theta = (k as f64 / steps as f64) * std::f64::consts::FRAC_PI_2;
            let x = 40.0 + r * theta.sin();
            let y = -r * (1.0 - theta.cos());
            let prev = pts[pts.len() - 1].pos;
            let pos = DVec3::new(x, y, 0.0);
            s += prev.distance(pos);
            pts.push(RoutePoint { s_m: s, pos });
        }
        for i in 1..=30 {
            let prev = pts[pts.len() - 1].pos;
            let pos = DVec3::new(40.0 + r, -r - f64::from(i), f64::from(i) * 0.08);
            s += prev.distance(pos);
            pts.push(RoutePoint { s_m: s, pos });
        }
        pts
    }

    #[test]
    fn coordinate_transform_and_physics_order_invariants() {
        assert_eq!(PHYSICS_ORDER.len(), 39);
        assert_eq!(phys_material_index("PM_SurfaceGrass"), Some(0));
        assert_eq!(
            phys_material_index("/Game/Environments/WrcgShared/PhysicalMaterials/PM_WrcgWood"),
            Some(38)
        );
        assert_eq!(phys_material_index("PM_NonExistent"), None);

        // Legacy 39-entry indices remain 100% invariant in the unified ACR 0.7 catalog.
        for (idx, &pkg) in PHYSICS_ORDER.iter().enumerate() {
            assert_eq!(acr07_phys_material_index(pkg), Some(idx));
            assert_eq!(catalog_package_path(idx), Some(pkg));
        }

        let ue = [125.5f32, -42.25, 18.75];
        let dm = ue_z_up_to_dm_y_up(ue);
        assert_eq!(dm, [125.5, 18.75, 42.25]);
        assert_eq!(dm_y_up_to_ue_z_up(dm), ue);
    }

    #[test]
    fn regional_acr07_physical_material_resolution() {
        // Regional grass variants
        assert_eq!(
            wrcg_surface_to_regional_physmat("grass_verge", AcrRegion::Finland),
            "PM_SurfaceGrassFinland"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("meadow", AcrRegion::Greece),
            "PM_SurfaceGrassGreece"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("grass", AcrRegion::Wales),
            "PM_SurfaceGrassWales"
        );
        // Generic stays strictly in legacy 39-entry PHYSICS_ORDER
        assert_eq!(wrcg_surface_to_physmat("grass"), "PM_SurfaceGrass");
        assert!(phys_material_index(wrcg_surface_to_physmat("grass")).is_some());

        // Regional winter / snow / ice / snowbank / tree trunk variants
        assert_eq!(
            wrcg_surface_to_regional_physmat("snow", AcrRegion::Sweden),
            "PM_SurfaceSnowSweden"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("deep_snow", AcrRegion::Sweden),
            "PM_SurfaceDeepSnowSweden"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("snowbank", AcrRegion::Sweden),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("deep_snow", AcrRegion::Livigno),
            "PM_SurfaceDeepSnowLivigno"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("ice_patch", AcrRegion::Livigno),
            "PM_SurfaceIceLivigno"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("snow_wall", AcrRegion::Sweden),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("wall_snow", AcrRegion::Generic),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("tree_trunk", AcrRegion::Wales),
            "PM_WallWoodTreeTrunks"
        );

        // Every ACR 0.7 regional material resolves to a valid package path in the unified catalog.
        for &pkg in &ACR07_REGIONAL_MATERIALS {
            let idx = acr07_phys_material_index(pkg).expect("regional material must exist");
            assert!(idx >= PHYSICS_ORDER.len());
            assert_eq!(phys_material_package_path(pkg), Some(pkg));
        }

        // Stage hint inference
        assert_eq!(AcrRegion::from_stage_hint("SE2_SWEDEN"), AcrRegion::Sweden);
        assert_eq!(AcrRegion::from_stage_hint("GB_WALESGB"), AcrRegion::Wales);
        assert_eq!(AcrRegion::from_stage_hint("FI_FINLAND"), AcrRegion::Finland);
        assert_eq!(
            AcrRegion::from_stage_hint("GR_ACROPOLIS"),
            AcrRegion::Greece
        );
        assert_eq!(AcrRegion::from_stage_hint("Livigno"), AcrRegion::Livigno);
    }

    #[test]
    fn wall_material_reclassification_matches_wr_fixes_and_acr07_snow() {
        let flat_pos = [0.0f32, 0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 0.0, 10.0];
        let idx = [0u32, 1, 2];
        assert_eq!(
            classify_wall_material("PM_SurfaceConcrete", &flat_pos, &idx),
            "PM_SurfaceConcrete"
        );

        let wall_pos = [0.0f32, 0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 10.0, 0.0];
        assert_eq!(
            classify_wall_material("PM_SurfaceConcrete", &wall_pos, &idx),
            "PM_WallConcrete"
        );
        assert_eq!(
            classify_wall_material("PM_SurfaceMetal", &wall_pos, &idx),
            "PM_WallMetalGuardrail"
        );
        assert_eq!(
            classify_wall_material("PM_WrcgWood", &wall_pos, &idx),
            "PM_WallWood"
        );
        assert_eq!(
            classify_wall_material("PM_SurfaceSnowBankSweden", &wall_pos, &idx),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            classify_wall_material("PM_SurfaceSnowSweden", &wall_pos, &idx),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            classify_wall_material("PM_SurfaceDeepSnowSweden", &wall_pos, &idx),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            classify_wall_material("PM_SurfaceDeepSnowLivigno", &wall_pos, &idx),
            "PM_SurfaceDeepSnowLivigno"
        );
        // Even direct PM_WallSnow inputs (flat, vertical, or empty) are remapped safely.
        assert_eq!(
            classify_wall_material("PM_WallSnow", &wall_pos, &idx),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            classify_wall_material("PM_WallSnow", &flat_pos, &idx),
            "PM_SurfaceSnowBankSweden"
        );
        assert_eq!(
            classify_wall_material("PM_WallSnow", &[], &[]),
            "PM_SurfaceSnowBankSweden"
        );
        for pm in ACR07_STOCK_PHYS_MATERIALS {
            assert_ne!(
                classify_wall_material(pm, &wall_pos, &idx),
                "PM_WallSnow",
                "classify_wall_material must never emit PM_WallSnow for '{pm}'"
            );
            assert_ne!(
                classify_wall_material(pm, &flat_pos, &idx),
                "PM_WallSnow",
                "classify_wall_material must never emit PM_WallSnow for flat '{pm}'"
            );
        }
    }

    #[test]
    fn vertex_color_masks_encode_trajectory_wetness_and_verge_transition() {
        let route = make_curved_route();
        let cfg = VertexColorMaskConfig {
            road_half_width_m: 3.5,
            verge_transition_m: 2.5,
            ..Default::default()
        };
        let samples = build_route_color_samples(&route, cfg.shift_m);

        // Straight section at x = 20 m: center (y=0), outer gutter (y=3.0), far verge (y=8.0)
        // Corner apex at bend midpoint (~45 deg into right turn): inside vs outside
        // Steep uphill straight at end (flatness lower -> less puddle pooling)
        let verts = [
            [20.0f32, 0.0, 0.0], // 0: straight centerline
            [20.0, -3.0, 0.0],   // 1: straight outer road gutter
            [20.0, -8.0, 0.0],   // 2: off-road verge
            [65.0, -45.0, 1.6],  // 3: steep uphill centerline (8% grade)
        ];
        let colors = compute_mesh_vertex_colors(&verts, &samples, cfg);
        assert_eq!(colors.len(), verts.len() * 4);
        for &c in &colors {
            assert!((0.0..=1.0).contains(&c), "color channel {c} out of [0,1]");
        }

        let c_center = &colors[0..4];
        let c_gutter = &colors[4..8];
        let c_verge = &colors[8..12];
        let c_steep = &colors[12..16];

        // R (ideal trajectory grip) peaks at centerline, fades toward gutter, zero on verge.
        assert!(c_center[0] > 0.9, "center R={}", c_center[0]);
        assert!(c_center[0] > c_gutter[0]);
        assert!(c_verge[0] < 0.05);

        // B (wetness/puddle pooling) is higher in flat outer gutter than on crowned center or steep grade.
        assert!(
            c_gutter[2] > c_center[2],
            "expected gutter B ({}) > center B ({})",
            c_gutter[2],
            c_center[2]
        );
        assert!(
            c_center[2] > c_steep[2],
            "expected flat center B ({}) > steep uphill B ({})",
            c_center[2],
            c_steep[2]
        );

        // A (road-to-verge transition) is 1.0 inside carriageway and 0.0 past verge band.
        assert!((c_center[3] - 1.0).abs() < 1e-4);
        assert!((c_gutter[3] - 1.0).abs() < 1e-4);
        assert!(c_verge[3] < 0.01);
    }

    fn build_sample_6_slot_sweden_bakeddata(route: &[RoutePoint]) -> BakedDataUexp {
        let mut builder = BakedCollisionBuilder::with_region(AcrRegion::Sweden);
        builder.set_route_vertex_colors(route, VertexColorMaskConfig::default());

        let road_idx = builder
            .add_ue_mesh_for_layer(
                "None",
                "PersistentLevel.SwedenRoad000",
                &[[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, -3.0, 0.0]],
                vec![0, 1, 2],
                "PM_SurfaceSnowSweden",
                true,
            )
            .unwrap();
        assert_eq!(
            catalog_package_path(road_idx),
            Some("/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceSnowSweden")
        );

        builder
            .add_capsule_collider(
                "None",
                "PersistentLevel.TreeTrunk001",
                "PM_WallWoodTreeTrunks",
                SimpleCapsuleCollider::from_half_height(
                    [1500.0, 450.0, 200.0],
                    [0.0, 0.0, 0.0],
                    22.0,
                    250.0,
                ),
            )
            .unwrap();
        builder
            .add_box_collider(
                "DL_Forward",
                "PersistentLevel.StartBarrier001",
                "PM_WallPlasticBarrier",
                SimpleBoxCollider::from_half_extents(
                    [100.0, 380.0, 50.0],
                    [0.0, 90.0, 0.0],
                    [120.0, 25.0, 45.0],
                ),
            )
            .unwrap();
        builder
            .add_simple_collider(
                "DL_Reverse",
                "PersistentLevel.SnowBoulder001",
                "PM_SurfaceSnowBankSweden",
                Vec::new(),
                vec![SimpleSphereCollider::new([500.0, -400.0, 60.0], 80.0)],
                Vec::new(),
            )
            .unwrap();

        let fwd_idx = builder.add_route_spline(
            "DL_Forward",
            "CenterSpline_Fwd",
            route,
            [0.0, 0.0, 0.0],
            SplineBuildSpec {
                reverse: false,
                ..Default::default()
            },
        );
        let rev_idx = builder.add_route_spline(
            "DL_Reverse",
            "CenterSpline_Rev",
            route,
            [0.0, 0.0, 0.0],
            SplineBuildSpec {
                reverse: true,
                ..Default::default()
            },
        );
        assert_eq!((fwd_idx, rev_idx), (0, 1));
        builder.build()
    }

    #[test]
    fn full_6_slot_acr07_bakeddata_round_trip_simple_splines_and_layers() {
        let route = make_curved_route();
        let baked = build_sample_6_slot_sweden_bakeddata(&route);

        assert_eq!(baked.header_bytes, vec![0x00, 0x0D]);
        assert_eq!(baked.meshes.len(), 1);
        assert_eq!(baked.meshes[0].colors.len(), 12);
        assert_eq!(baked.simple_colliders.len(), 3);
        assert_eq!(baked.total_simple_primitives(), 3);
        assert_eq!(baked.simple_data_layer_strides.len(), 3);
        assert_eq!(baked.splines.len(), 2);
        assert_eq!(baked.splines[0].sample_count(), route.len());
        assert!(baked.splines[0].total_length_cm() > 10_000.0);
        assert!(
            baked.splines[0]
                .payloads
                .iter()
                .any(|p| p.corner_section != 0)
        );
        let fwd_corner_sum: i32 = baked.splines[0]
            .payloads
            .iter()
            .map(|p| i32::from(p.corner_section))
            .sum();
        let rev_corner_sum: i32 = baked.splines[1]
            .payloads
            .iter()
            .map(|p| i32::from(p.corner_section))
            .sum();
        assert_eq!(fwd_corner_sum, -rev_corner_sum);
        assert_eq!(baked.spline_data_layer_indices.len(), 2);

        let bytes = baked.to_bytes();
        let parsed = BakedDataUexp::parse(&bytes).unwrap();
        assert_eq!(parsed.meshes, baked.meshes);
        assert_eq!(parsed.simple_colliders, baked.simple_colliders);
        assert_eq!(
            parsed.mesh_data_layer_strides,
            baked.mesh_data_layer_strides
        );
        assert_eq!(
            parsed.simple_data_layer_strides,
            baked.simple_data_layer_strides
        );
        assert_eq!(parsed.splines, baked.splines);
        assert_eq!(
            parsed.spline_data_layer_indices,
            baked.spline_data_layer_indices
        );
        assert_eq!(parsed.to_bytes(), bytes);

        let (uasset_bytes, uexp_bytes) = baked
            .to_package_bytes(
                "/Game/Environments/TestSweden/DataAssets/DA_TestSwedenBakedData",
                "DA_TestSwedenBakedData",
                "/Game/Levels/TestSweden",
                "TestSweden",
            )
            .unwrap();
        let hdr = UAssetHeader::parse(&uasset_bytes).unwrap();
        assert!(hdr.names.iter().any(|n| n == "PM_SurfaceSnowSweden"));
        assert!(hdr.names.iter().any(|n| n == "PM_WallWoodTreeTrunks"));
        assert!(hdr.names.iter().any(|n| n == "PM_SurfaceSnowBankSweden"));
        assert!(!hdr.names.iter().any(|n| n == "PM_WallSnow"));
        assert!(hdr.names.iter().any(|n| n == "DL_Forward"));
        assert!(hdr.names.iter().any(|n| n == "DL_Reverse"));
        assert!(hdr.names.iter().any(|n| n == "CenterSpline_Fwd"));
        assert_eq!(hdr.exports[0].serial_size, (uexp_bytes.len() - 4) as i64);
        let reparsed = BakedDataUexp::parse(&uexp_bytes).unwrap();
        assert_eq!(reparsed.simple_colliders.len(), 3);
        assert_eq!(reparsed.splines.len(), 2);
    }

    #[test]
    fn synthetic_baked_collision_builder_round_trip() {
        let mut builder = BakedCollisionBuilder::new();
        let road_idx = builder
            .add_ue_mesh(
                "PersistentLevel.Road000",
                &[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 100.0, 0.0]],
                vec![0, 1, 2],
                "PM_SurfaceTarmacSmooth",
                true,
            )
            .unwrap();
        assert_eq!(road_idx, 6);

        let wall_idx = builder
            .add_ue_mesh(
                "PersistentLevel.Guardrail001",
                &[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 0.0, 80.0]],
                vec![0, 1, 2],
                "PM_SurfaceMetal",
                true,
            )
            .unwrap();
        assert_eq!(wall_idx, 15);

        let baked = builder.build();
        let bytes = baked.to_bytes();
        let parsed = BakedDataUexp::parse(&bytes).unwrap();
        assert_eq!(parsed, baked);
        assert_eq!(parsed.meshes.len(), 2);
        assert_eq!(parsed.total_vertices(), 6);
        assert_eq!(parsed.total_triangles(), 2);

        let (uasset_bytes, uexp_bytes) = baked
            .to_package_bytes(
                "/Game/Environments/TestStage/DataAssets/DA_TestStageBakedData",
                "DA_TestStageBakedData",
                "/Game/Levels/TestStage",
                "TestStage",
            )
            .unwrap();
        let hdr = UAssetHeader::parse(&uasset_bytes).unwrap();
        assert_eq!(
            hdr.folder_name,
            "/Game/Environments/TestStage/DataAssets/DA_TestStageBakedData"
        );
        assert_eq!(hdr.exports.len(), 1);
        assert_eq!(hdr.exports[0].serial_size, (uexp_bytes.len() - 4) as i64);
        let reparsed = BakedDataUexp::parse(&uexp_bytes).unwrap();
        assert_eq!(reparsed.meshes.len(), 2);
        assert_eq!(
            reparsed.strides,
            vec![CollidersStride {
                index: 0,
                colliders_num: 2,
            }]
        );
    }

    #[test]
    fn default_baked_collision_builder_emits_stock_constant_colors_and_coalesced_strides() {
        let mut builder = BakedCollisionBuilder::with_region(AcrRegion::Wales);
        for i in 0..3u32 {
            let x = (i as f32) * 10.0;
            builder
                .add_ue_mesh(
                    format!("PersistentLevel.Road_{i}"),
                    &[[x, 0.0, 0.0], [x + 5.0, 0.0, 0.0], [x, 5.0, 0.0]],
                    vec![0, 1, 2],
                    "PM_SurfaceGravelHard",
                    false,
                )
                .unwrap();
        }
        let baked = builder.build();
        assert_eq!(baked.meshes.len(), 3);
        for mesh in &baked.meshes {
            assert_eq!(mesh.colors, vec![0.0, 0.0, 0.0, 1.0]);
        }
        assert_eq!(
            baked.strides,
            vec![CollidersStride {
                index: 0,
                colliders_num: 3,
            }]
        );
        let bytes = baked.to_bytes();
        let parsed = BakedDataUexp::parse(&bytes).unwrap();
        assert_eq!(parsed, baked);
        assert_eq!(parsed.to_bytes(), bytes);
    }

    #[test]
    fn oracle_panzerplatte_bakeddata_header_and_byte_exact_round_trip() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../../work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/DataAssets",
        );
        let uasset_path = base.join("DA_WrcgDePanzerplatteBakedData.uasset");
        let uexp_path = base.join("DA_WrcgDePanzerplatteBakedData.uexp");
        if !uasset_path.is_file() || !uexp_path.is_file() {
            return;
        }

        let hdr = inspect_baked_uasset(&uasset_path).unwrap();
        assert_eq!(hdr.legacy_file_version, -9);
        assert_eq!(
            hdr.folder_name,
            "/Game/Environments/WrcgDePanzerplatte/DataAssets/DA_WrcgDePanzerplatteBakedData"
        );
        assert_eq!(hdr.name_map.len(), 56);
        assert_eq!(hdr.export_count, 1);
        assert_eq!(hdr.export_offset, 4181);
        assert_eq!(hdr.import_count, 47);
        assert_eq!(hdr.import_offset, 2677);
        assert!(hdr.name_map.iter().any(|n| n == "BakedDataContainer"));
        assert!(hdr.name_map.iter().any(|n| n == "DMPhysicalMaterial"));

        let raw_uexp = fs::read(&uexp_path).unwrap();
        let parsed = BakedDataUexp::parse(&raw_uexp).unwrap();
        assert_eq!(parsed.header_bytes, vec![0x00, 0x02, 0x01, 0x03]);
        assert_eq!(parsed.meshes.len(), 557);
        assert_eq!(parsed.strides.len(), 557);
        assert_eq!(parsed.total_vertices(), 424_105);
        assert_eq!(parsed.total_triangles(), 800_687);
        assert_eq!(
            parsed.meshes[0].owner_sub_path,
            "PersistentLevel.WrcgDePanzerplatteRoad000"
        );

        let reserialized = parsed.to_bytes();
        assert_eq!(
            reserialized.len(),
            raw_uexp.len(),
            "Reserialized BakedData .uexp length mismatch"
        );
        if let Some((idx, (a, b))) = reserialized
            .iter()
            .zip(raw_uexp.iter())
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            panic!(
                "First byte mismatch at offset 0x{idx:X} ({idx}): reserialized=0x{a:02X}, oracle=0x{b:02X}"
            );
        }
    }

    #[test]
    fn oracle_acr07_main_menu_wales_4_slot_byte_exact_round_trip() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../../work/acr/native-compat/3522ae7b55456b98c3e858fcce36f9bb85b3c1517c6842c848b28afd9ca56bbc/templates/acr/Content/Environments/MainMenuWales",
        );
        let uasset_path = base.join("DA_MainMenuWalesBakedData.uasset");
        let uexp_path = base.join("DA_MainMenuWalesBakedData.uexp");
        if !uasset_path.is_file() || !uexp_path.is_file() {
            return;
        }

        let hdr = inspect_baked_uasset(&uasset_path).unwrap();
        assert_eq!(hdr.legacy_file_version, -9);
        assert!(hdr.name_map.iter().any(|n| n == "PM_SurfaceGrassWales"));
        assert!(hdr.name_map.iter().any(|n| n == "PM_WallWoodTreeTrunks"));

        let raw_uexp = fs::read(&uexp_path).unwrap();
        let parsed = BakedDataUexp::parse(&raw_uexp).unwrap();
        assert_eq!(parsed.header_bytes, vec![0x00, 0x09]);
        assert_eq!(parsed.meshes.len(), 16);
        assert_eq!(parsed.simple_colliders.len(), 2_398);
        assert_eq!(parsed.total_simple_primitives(), 90 + 2_678);
        assert_eq!(parsed.mesh_data_layer_strides.len(), 1);
        assert_eq!(parsed.simple_data_layer_strides.len(), 1);
        assert_eq!(parsed.simple_data_layer_strides[0].strides.len(), 65);

        let reserialized = parsed.to_bytes();
        assert_eq!(
            reserialized.len(),
            raw_uexp.len(),
            "Reserialized MainMenuWales BakedData .uexp length mismatch"
        );
        if let Some((idx, (a, b))) = reserialized
            .iter()
            .zip(raw_uexp.iter())
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            panic!(
                "First byte mismatch at offset 0x{idx:X} ({idx}): reserialized=0x{a:02X}, oracle=0x{b:02X}"
            );
        }
    }

    #[test]
    fn surface_classifier_rejects_ice_substrings_and_matches_real_winter_tokens() {
        let non_winter_props = [
            "POLICE_CAR",
            "SERVICE_TENT",
            "OFFICE_BLDG",
            "NOTICE_BOARD",
            "DEVICE_PANEL",
            "PRICE_BOARD",
            "DATA:/PROPS/VEHICLES/POLICE_VAN_01.PSI",
            "DATA:/PROPS/SERVICE_PARK/SERVICE_GARAGE.PSI",
            "DATA:/PROPS/BUILDINGS/POST_OFFICE.PSI",
        ];
        for prop in non_winter_props {
            for region in [
                AcrRegion::Generic,
                AcrRegion::Alsace,
                AcrRegion::Wales,
                AcrRegion::Sweden,
                AcrRegion::Livigno,
            ] {
                let pm = wrcg_surface_to_regional_physmat(prop, region);
                assert!(
                    !pm.contains("Snow") && !pm.contains("Ice"),
                    "Summer prop '{prop}' in {region:?} must NEVER resolve to snow/ice, got {pm}"
                );
                assert!(is_verified_acr07_stock_physmat(pm));
            }
        }
        assert_eq!(
            wrcg_surface_to_regional_physmat("SERVICE_TENT", AcrRegion::Alsace),
            "PM_WallCloth"
        );

        for winter in ["ice_patch", "BLACK_ICE", "GLACE_01", "IceRoad", "ICY_CURVE"] {
            assert_eq!(
                wrcg_surface_to_regional_physmat(winter, AcrRegion::Generic),
                "PM_SurfaceIceLivigno",
                "Expected verified ice PM for '{winter}'"
            );
        }
        for snow in [
            "snow",
            "SNOW_02",
            "NEIGE_ROAD",
            "SnowySlope",
            "CCAMCBLOCKSNOW",
            "CCAMCBLOCKSNOWOFF",
            "CCAMCBLOCKWETSNOW",
        ] {
            assert_eq!(
                wrcg_surface_to_regional_physmat(snow, AcrRegion::Generic),
                "PM_SurfaceSnowSweden",
                "Expected verified snow PM for '{snow}'"
            );
            assert_eq!(
                wrcg_surface_to_regional_physmat(snow, AcrRegion::Livigno),
                "PM_SurfaceDeepSnowLivigno"
            );
        }
    }

    #[test]
    fn surface_classifier_only_emits_verified_acr07_stock_pm_across_all_regions() {
        let samples = [
            "tarmac",
            "asphalt",
            "road",
            "concrete",
            "cobble",
            "kerb",
            "snowbank",
            "snow_bank",
            "wall_snow",
            "snow_wall",
            "deep_snow",
            "deepsnow",
            "ice",
            "glace",
            "snow",
            "neige",
            "hard_gravel",
            "gravel",
            "dirt",
            "sand",
            "rock",
            "guardrail",
            "tree_trunk",
            "metal",
            "wood_plank",
            "plastic_barrier",
            "hay_bale",
            "tire_stack",
            "cloth_banner",
            "bush",
            "grass",
            "unknown_prop",
        ];
        for region in [
            AcrRegion::Generic,
            AcrRegion::Alsace,
            AcrRegion::Finland,
            AcrRegion::Greece,
            AcrRegion::Livigno,
            AcrRegion::MonteCarlo,
            AcrRegion::Sweden,
            AcrRegion::Wales,
        ] {
            for surf in samples {
                let pm = wrcg_surface_to_regional_physmat(surf, region);
                assert!(
                    is_verified_acr07_stock_physmat(pm),
                    "Surface '{surf}' in {region:?} returned unverified PM '{pm}'"
                );
                assert_ne!(pm, "PM_SurfaceSnow");
                assert_ne!(pm, "PM_SurfaceDeepSnow");
                assert_ne!(pm, "PM_WrcgWood");
                assert_ne!(pm, "PM_WallSnow");
            }
        }
    }

    #[test]
    fn strip_empty_grid_splines_omits_slots_4_and_5_matching_acr07_4_slot_layout() {
        let route = make_curved_route();
        let mut baked = build_sample_6_slot_sweden_bakeddata(&route);
        assert_eq!(baked.header_bytes, vec![0x00, 0x0D]);
        assert_eq!(baked.splines.len(), 2);

        // All synthesized splines have empty `grid_elements_data` -> strip omits Slots 4 & 5.
        baked.strip_empty_grid_splines();
        assert_eq!(baked.splines.len(), 0);
        assert_eq!(baked.spline_data_layer_indices.len(), 0);
        assert_eq!(baked.header_bytes, vec![0x00, 0x09]);
        let parsed = BakedDataUexp::parse(&baked.to_bytes()).unwrap();
        assert_eq!(parsed.header_bytes, vec![0x00, 0x09]);
        assert_eq!(parsed.splines.len(), 0);
        assert_eq!(parsed.spline_data_layer_indices.len(), 0);
        assert_eq!(parsed.meshes.len(), 1);
        assert_eq!(parsed.simple_colliders.len(), 3);

        // If a spline HAS populated `grid_elements_data`, it is preserved while empty ones are dropped.
        let mut mixed = build_sample_6_slot_sweden_bakeddata(&route);
        mixed.splines[1]
            .base_spline_data
            .grid_elements_data
            .push(GridElementHeightData {
                grid_elements_height_data: vec![GridElementData {
                    closest_indices: vec![0, 1],
                }],
            });
        mixed.strip_empty_grid_splines();
        assert_eq!(mixed.splines.len(), 1);
        assert_eq!(mixed.spline_data_layer_indices.len(), 1);
        assert_eq!(mixed.spline_data_layer_indices[0].spline_indices, vec![0]);
    }
}
