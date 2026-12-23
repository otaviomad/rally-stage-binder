use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::package::{FullImportEntry, UAssetHeader};

/// Specification for cloning a donor UE 5.6 `MaterialInstanceConstant` in pure binary.
#[derive(Debug, Clone, Default)]
pub struct MaterialCloneSpec {
    /// Target UE package path (e.g. `"/Game/Environments/MyStage/Materials/MI_Road"`).
    pub target_package_path: String,
    /// Target UE object name (e.g. `"MI_Road"`).
    pub target_object_name: String,
    /// Texture parameter overrides: `param_name -> (target_tex_package_path, target_tex_object_name)`.
    pub texture_overrides: BTreeMap<String, (String, String)>,
    /// Direct donor texture import replacements by donor texture object name:
    /// `donor_tex_object_name -> (target_tex_package_path, target_tex_object_name)`.
    pub texture_import_replacements: BTreeMap<String, (String, String)>,
    /// Scalar parameter overrides: `param_name -> f32`.
    pub scalar_overrides: BTreeMap<String, f32>,
    /// Vector (`FLinearColor`) parameter overrides: `param_name -> [r, g, b, a]`.
    pub vector_overrides: BTreeMap<String, [f32; 4]>,
    /// Static switch parameter settings (e.g. `Simple_Use_Occlusion_Texture`, `EnableSnowLayer`).
    pub static_switch_overrides: BTreeMap<String, bool>,
}

/// Discovered parameter binding inside a cooked UE 5.6 `MaterialInstanceConstant` `.uexp`.
#[derive(Debug, Clone, PartialEq)]
pub enum MaterialParamValue {
    Scalar {
        offset: usize,
        value: f32,
    },
    Vector {
        offset: usize,
        value: [f32; 4],
    },
    Texture {
        offset: usize,
        import_index: i32,
        package_path: String,
        object_name: String,
    },
}

/// Pure-Rust binary UE 5.6 `MaterialInstanceConstant` donor cloner & inspector.
/// Updates `FolderName`, `NameMap`, `ImportMap` texture references, and scalar/vector/texture
/// parameter overrides in-place while preserving the stock cooked shader resource tail byte-for-byte!
#[derive(Debug, Clone)]
pub struct MaterialInstanceCloner {
    pub header: UAssetHeader,
    pub raw_uexp: Vec<u8>,
}

impl MaterialInstanceCloner {
    pub fn open_donor(uasset_path: &Path) -> Result<Self> {
        let uasset = fs::read(uasset_path)
            .with_context(|| format!("Failed to read donor {}", uasset_path.display()))?;
        let uexp_path = uasset_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read donor {}", uexp_path.display()))?;
        Self::from_donor_bytes(&uasset, uexp)
    }

    pub fn from_donor_bytes(uasset: &[u8], uexp: Vec<u8>) -> Result<Self> {
        let header = UAssetHeader::parse(uasset)?;
        if header.exports.is_empty() {
            bail!("Donor MaterialInstanceConstant has no exports");
        }
        Ok(Self {
            header,
            raw_uexp: uexp,
        })
    }

    /// Inspect all scalar, vector, and texture parameter entries in the donor `.uexp`.
    pub fn inspect_parameters(&self) -> BTreeMap<String, MaterialParamValue> {
        let mut out = BTreeMap::new();
        // MaterialInstanceConstant properties live in the prefix of .uexp (well before the cooked shader tail).
        let scan_limit = self.raw_uexp.len().min(16_384);
        if scan_limit < 20 {
            return out;
        }

        // In UE 5.6 unversioned MIC properties, every FMaterialParameterInfo starts with:
        // 00 07 (UnversionedHeader: skip=0, is_last=1, val=3 -> Name, Association, Index)
        // followed by: Name(i32 idx, i32 num=0), Association(u8 in 0..=2), Index(i32 == -1 or small >=0)
        for pos in 0..scan_limit.saturating_sub(20) {
            if self.raw_uexp[pos] != 0x00 || self.raw_uexp[pos + 1] != 0x07 {
                continue;
            }
            let name_idx = LittleEndian::read_i32(&self.raw_uexp[pos + 2..pos + 6]);
            let name_num = LittleEndian::read_i32(&self.raw_uexp[pos + 6..pos + 10]);
            let assoc = self.raw_uexp[pos + 10];
            let layer_idx = LittleEndian::read_i32(&self.raw_uexp[pos + 11..pos + 15]);
            if name_num != 0 || assoc > 2 || !(-1..=64).contains(&layer_idx) {
                continue;
            }
            let Some(param_name) = self.header.name_at(name_idx) else {
                continue;
            };
            // Check preceding 2 bytes for outer struct UnversionedHeader:
            // - ScalarParameterValue / TextureParameterValue / VectorParameterValue with non-zero value: 00 07 (3 slots: ParameterInfo, ParameterValue, ExpressionGUID)
            // - With zero ParameterValue (e.g. scalar=0.0): 80 07 02 (skip=0, has_zero=1, is_last=1, val=3, mask=0x02)
            let val_pos = pos + 15;
            if val_pos + 20 > self.raw_uexp.len() {
                continue;
            }

            // Distinguish Texture (negative import index referencing a Texture2D import),
            // Vector (16-byte LinearColor before 16-byte GUID), or Scalar (4-byte f32 before 16-byte GUID).
            let maybe_imp = LittleEndian::read_i32(&self.raw_uexp[val_pos..val_pos + 4]);
            if let Some((pkg, obj)) = self.resolve_texture_import(maybe_imp) {
                out.insert(
                    param_name.to_string(),
                    MaterialParamValue::Texture {
                        offset: val_pos,
                        import_index: maybe_imp,
                        package_path: pkg,
                        object_name: obj,
                    },
                );
                continue;
            }

            // Check if this entry is a VectorParameterValue (16B LinearColor + 16B GUID = 32B)
            // vs ScalarParameterValue (4B f32 + 16B GUID = 20B).
            // If `val_pos + 32` is immediately followed by another `00 07` or `80 07` struct header,
            // or if `val_pos + 20` is NOT followed by a valid header while `val_pos + 32` is, classify as Vector.
            let is_vector = is_vector_param_slot(&self.raw_uexp, val_pos, &self.header);
            if is_vector && val_pos + 32 <= self.raw_uexp.len() {
                let r =
                    f32::from_bits(LittleEndian::read_u32(&self.raw_uexp[val_pos..val_pos + 4]));
                let g = f32::from_bits(LittleEndian::read_u32(
                    &self.raw_uexp[val_pos + 4..val_pos + 8],
                ));
                let b = f32::from_bits(LittleEndian::read_u32(
                    &self.raw_uexp[val_pos + 8..val_pos + 12],
                ));
                let a = f32::from_bits(LittleEndian::read_u32(
                    &self.raw_uexp[val_pos + 12..val_pos + 16],
                ));
                out.insert(
                    param_name.to_string(),
                    MaterialParamValue::Vector {
                        offset: val_pos,
                        value: [r, g, b, a],
                    },
                );
            } else {
                let v =
                    f32::from_bits(LittleEndian::read_u32(&self.raw_uexp[val_pos..val_pos + 4]));
                out.insert(
                    param_name.to_string(),
                    MaterialParamValue::Scalar {
                        offset: val_pos,
                        value: v,
                    },
                );
            }
        }
        out
    }

    fn resolve_texture_import(&self, import_index: i32) -> Option<(String, String)> {
        if import_index >= 0 {
            return None;
        }
        let imp = self.header.imports.get((-import_index - 1) as usize)?;
        let cls = self.header.name_at(imp.class_name.0)?;
        if cls != "Texture2D" && cls != "Texture" && cls != "TextureCube" {
            return None;
        }
        let obj = self.header.name_at(imp.object_name.0)?.to_string();
        let pkg = if imp.outer_index < 0 {
            self.header
                .imports
                .get((-imp.outer_index - 1) as usize)
                .and_then(|o| self.header.name_at(o.object_name.0))
                .unwrap_or("")
                .to_string()
        } else {
            String::new()
        };
        Some((pkg, obj))
    }

    /// Clone the donor `MaterialInstanceConstant` into a new pure-binary `.uasset` + `.uexp` pair.
    /// Preserves the stock cooked shader resource tail byte-for-byte intact!
    pub fn clone_binary(&self, spec: &MaterialCloneSpec) -> Result<(Vec<u8>, Vec<u8>)> {
        if spec.target_package_path.is_empty() || spec.target_object_name.is_empty() {
            bail!(
                "MaterialCloneSpec requires non-empty target_package_path and target_object_name"
            );
        }

        let mut header = self.header.clone();
        let mut uexp = self.raw_uexp.clone();
        let params = self.inspect_parameters();

        // 1. Update FolderName and Export[0].ObjectName without shifting existing export-data NameMap indices!
        let old_folder = header.folder_name.clone();
        header.folder_name.clone_from(&spec.target_package_path);

        // Update old folder name in NameMap if present outside export-data prefix, else add new name
        if let Some(old_f_idx) = header.find_name(&old_folder) {
            if old_f_idx >= header.names_referenced_from_export_data_count {
                header.names[old_f_idx as usize].clone_from(&spec.target_package_path);
            } else {
                header.add_header_name(&spec.target_package_path);
            }
        } else {
            header.add_header_name(&spec.target_package_path);
        }

        let old_obj_idx = header.exports[0].object_name.0;
        if old_obj_idx >= header.names_referenced_from_export_data_count
            && (old_obj_idx as usize) < header.names.len()
        {
            header.names[old_obj_idx as usize].clone_from(&spec.target_object_name);
        } else {
            let new_obj_idx = header.add_header_name(&spec.target_object_name);
            header.exports[0].object_name = (new_obj_idx, 0);
        }

        // 2. Apply texture overrides (by parameter name -> updates the bound ImportMap Texture2D + outer Package)
        for (param_name, (new_pkg, new_obj)) in &spec.texture_overrides {
            if let Some(MaterialParamValue::Texture { import_index, .. }) = params.get(param_name) {
                retarget_texture_import(&mut header, *import_index, new_pkg, new_obj)?;
            } else {
                bail!(
                    "Texture parameter '{}' not found in donor MaterialInstanceConstant '{}'",
                    param_name,
                    self.header.folder_name
                );
            }
        }

        // 3. Apply direct donor texture import replacements (by donor Texture2D object name)
        for (donor_obj, (new_pkg, new_obj)) in &spec.texture_import_replacements {
            let mut matched = false;
            for idx in 0..header.imports.len() {
                let imp_cls = header
                    .name_at(header.imports[idx].class_name.0)
                    .unwrap_or("");
                let imp_obj = header
                    .name_at(header.imports[idx].object_name.0)
                    .unwrap_or("");
                if (imp_cls == "Texture2D" || imp_cls == "Texture") && imp_obj == donor_obj {
                    let import_index = -(idx as i32 + 1);
                    retarget_texture_import(&mut header, import_index, new_pkg, new_obj)?;
                    matched = true;
                }
            }
            if !matched {
                bail!(
                    "Donor texture import '{}' not found in '{}'",
                    donor_obj,
                    self.header.folder_name
                );
            }
        }

        // 4. Apply scalar parameter overrides in-place in .uexp
        for (param_name, &new_val) in &spec.scalar_overrides {
            if let Some(MaterialParamValue::Scalar { offset, .. }) = params.get(param_name) {
                LittleEndian::write_u32(&mut uexp[*offset..*offset + 4], new_val.to_bits());
            } else {
                bail!(
                    "Scalar parameter '{}' not found in donor '{}'",
                    param_name,
                    self.header.folder_name
                );
            }
        }

        // 5. Apply vector (LinearColor) parameter overrides in-place in .uexp
        for (param_name, &rgba) in &spec.vector_overrides {
            if let Some(MaterialParamValue::Vector { offset, .. }) = params.get(param_name) {
                for (k, &c) in rgba.iter().enumerate() {
                    LittleEndian::write_u32(
                        &mut uexp[*offset + k * 4..*offset + (k + 1) * 4],
                        c.to_bits(),
                    );
                }
            } else {
                bail!(
                    "Vector parameter '{}' not found in donor '{}'",
                    param_name,
                    self.header.folder_name
                );
            }
        }

        // Enforce UE 5.6 NameMap prefix invariant
        if header.names_referenced_from_export_data_count > header.names.len() as i32 {
            header.names_referenced_from_export_data_count = header.names.len() as i32;
        }

        // Serialize .uasset with exact updated TotalHeaderSize, SerialOffset, and BulkDataStartOffset
        let uasset = header.serialize(uexp.len());
        Ok((uasset, uexp))
    }

    pub fn clone_to_files(&self, spec: &MaterialCloneSpec, out_uasset: &Path) -> Result<()> {
        let (uasset, uexp) = self.clone_binary(spec)?;
        if let Some(parent) = out_uasset.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_uasset, &uasset)?;
        fs::write(out_uasset.with_extension("uexp"), &uexp)?;
        Ok(())
    }
}

fn retarget_texture_import(
    header: &mut UAssetHeader,
    import_index: i32,
    new_pkg: &str,
    new_obj: &str,
) -> Result<()> {
    if import_index >= 0 {
        bail!("Expected negative import index, got {import_index}");
    }
    let idx = (-import_index - 1) as usize;
    if idx >= header.imports.len() {
        bail!("Texture import index {import_index} out of bounds");
    }
    let outer_idx = header.imports[idx].outer_index;

    let new_obj_name_idx = header.add_header_name(new_obj);
    let new_pkg_name_idx = header.add_header_name(new_pkg);

    header.imports[idx].object_name = (new_obj_name_idx, 0);
    if outer_idx < 0 {
        let oidx = (-outer_idx - 1) as usize;
        if oidx < header.imports.len() {
            header.imports[oidx].object_name = (new_pkg_name_idx, 0);
        }
    } else {
        // Ensure an outer Package import exists
        let n_core = header.add_header_name("/Script/CoreUObject");
        let n_pkg = header.add_header_name("Package");
        let new_outer = -(header.imports.len() as i32 + 1);
        header
            .imports
            .push(FullImportEntry::new(n_core, n_pkg, 0, new_pkg_name_idx));
        header.imports[idx].outer_index = new_outer;
    }
    Ok(())
}

/// Heuristic to distinguish a 16-byte `FLinearColor` (`VectorParameterValue`) from a 4-byte `f32`
/// (`ScalarParameterValue`) by checking whether all 4 floats are finite normal-range color values
/// and whether the next parameter struct header aligns at +32 vs +20.
fn is_vector_param_slot(uexp: &[u8], val_pos: usize, header: &UAssetHeader) -> bool {
    // Check if +20 immediately starts another valid FMaterialParameterInfo (`00 07` or `80 07 02`)
    let starts_param_at = |p: usize| -> bool {
        if p + 17 <= uexp.len()
            && uexp[p] == 0x00
            && uexp[p + 1] == 0x07
            && uexp[p + 2] == 0x00
            && uexp[p + 3] == 0x07
        {
            let ni = LittleEndian::read_i32(&uexp[p + 4..p + 8]);
            return header.name_at(ni).is_some();
        }
        if p + 18 <= uexp.len()
            && uexp[p] == 0x80
            && uexp[p + 1] == 0x07
            && uexp[p + 3] == 0x00
            && uexp[p + 4] == 0x07
        {
            let ni = LittleEndian::read_i32(&uexp[p + 5..p + 9]);
            return header.name_at(ni).is_some();
        }
        false
    };

    if starts_param_at(val_pos + 20) {
        return false;
    }
    if starts_param_at(val_pos + 32) {
        return true;
    }
    // Check if 4 consecutive f32s look like a LinearColor (all finite, reasonable range, alpha in [0, 10])
    if val_pos + 32 <= uexp.len() {
        let f0 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos..val_pos + 4]));
        let f1 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos + 4..val_pos + 8]));
        let f2 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos + 8..val_pos + 12]));
        let f3 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos + 12..val_pos + 16]));
        if f0.is_finite()
            && f1.is_finite()
            && f2.is_finite()
            && f3.is_finite()
            && (-1000.0..=1000.0).contains(&f0)
            && (-1000.0..=1000.0).contains(&f1)
            && (-1000.0..=1000.0).contains(&f2)
            && (0.0..=10.0).contains(&f3)
            && (f0.abs() > 1e-6 || f0 == 0.0)
            && (f1.abs() > 1e-6 || f1 == 0.0)
            && (f2.abs() > 1e-6 || f2 == 0.0)
            && (f3.abs() > 1e-6 || f3 == 0.0)
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::verify_package_identity;
    use std::path::PathBuf;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn oracle_clone_road_material_preserves_shader_tail_and_updates_textures() {
        let root = workspace_root();
        let mat_path = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Materials/MI_WrcgRoadSimple.uasset",
        );
        if !mat_path.is_file() {
            return;
        }

        let cloner = MaterialInstanceCloner::open_donor(&mat_path).unwrap();
        let params = cloner.inspect_parameters();
        assert!(params.contains_key("Simple_BaseColor_Texture"));
        assert!(params.contains_key("Simple_Normal_Texture"));
        assert!(params.contains_key("Simple_OcclRoughMet_Texture"));

        let mut spec = MaterialCloneSpec {
            target_package_path: "/Game/Environments/TestStage/Materials/MI_CustomRoad".to_string(),
            target_object_name: "MI_CustomRoad".to_string(),
            ..Default::default()
        };
        spec.texture_overrides.insert(
            "Simple_BaseColor_Texture".to_string(),
            (
                "/Game/Environments/TestStage/Textures/T_CustomRoad_B".to_string(),
                "T_CustomRoad_B".to_string(),
            ),
        );
        spec.texture_overrides.insert(
            "Simple_Normal_Texture".to_string(),
            (
                "/Game/Environments/TestStage/Textures/T_CustomRoad_N".to_string(),
                "T_CustomRoad_N".to_string(),
            ),
        );

        let (out_uasset, out_uexp) = cloner.clone_binary(&spec).unwrap();
        // Stock cooked shader resource tail (and entire .uexp since only imports changed!) is 100% byte-identical
        assert_eq!(out_uexp, cloner.raw_uexp);

        // Verify cloned .uasset header & updated texture references
        let cloned = MaterialInstanceCloner::from_donor_bytes(&out_uasset, out_uexp).unwrap();
        assert_eq!(cloned.header.folder_name, spec.target_package_path);
        let cloned_params = cloned.inspect_parameters();
        match cloned_params.get("Simple_BaseColor_Texture") {
            Some(MaterialParamValue::Texture {
                package_path,
                object_name,
                ..
            }) => {
                assert_eq!(
                    package_path,
                    "/Game/Environments/TestStage/Textures/T_CustomRoad_B"
                );
                assert_eq!(object_name, "T_CustomRoad_B");
            }
            other => panic!("Expected Texture param, got {other:?}"),
        }

        // Verify package identity check passes
        let tmp = std::env::temp_dir().join("ue_asset_mat_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Environments/TestStage/Materials/MI_CustomRoad.uasset");
        cloner.clone_to_files(&spec, &dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_clone_decal_material_matches_real_vector_and_scalar_overrides() {
        let root = workspace_root();
        let decals_dir = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Decals/Materials",
        );
        let donor_path = decals_dir.join("MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_100_100_100.uasset");
        let oracle_path = decals_dir.join("MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_44_44_44.uexp");
        if !donor_path.is_file() || !oracle_path.is_file() {
            return;
        }

        let cloner = MaterialInstanceCloner::open_donor(&donor_path).unwrap();
        let params = cloner.inspect_parameters();
        assert!(params.contains_key("BaseColorMultiply"));
        assert!(params.contains_key("NormalStrength"));

        let oracle_uexp = fs::read(&oracle_path).unwrap();
        let oracle_r = f32::from_bits(LittleEndian::read_u32(&oracle_uexp[325..329]));

        let mut spec = MaterialCloneSpec {
            target_package_path:
                "/Game/Environments/WrcgDePanzerplatte/Decals/Materials/MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_44_44_44"
                    .to_string(),
            target_object_name: "MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_44_44_44".to_string(),
            ..Default::default()
        };
        spec.vector_overrides.insert(
            "BaseColorMultiply".to_string(),
            [oracle_r, oracle_r, oracle_r, 0.0],
        );

        let (_uasset, out_uexp) = cloner.clone_binary(&spec).unwrap();
        // Exact byte-for-byte match against real cooked UE 5.6 oracle MI_Decal_*_44_44_44.uexp!
        assert_eq!(out_uexp, oracle_uexp);

        // Also test scalar override round-trip
        spec.scalar_overrides
            .insert("NormalStrength".to_string(), 1.75);
        let (u2, e2) = cloner.clone_binary(&spec).unwrap();
        let c2 = MaterialInstanceCloner::from_donor_bytes(&u2, e2).unwrap();
        match c2.inspect_parameters().get("NormalStrength") {
            Some(MaterialParamValue::Scalar { value, .. }) => {
                assert!((*value - 1.75).abs() < 1e-6);
            }
            other => panic!("Expected Scalar NormalStrength, got {other:?}"),
        }
    }
}
