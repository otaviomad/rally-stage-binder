use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use stage_core::fs_ops::sha256_file;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use crate::properties::PropertyValue;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaSnapshot {
    pub props: Vec<Vec<Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaChange {
    pub previous: SchemaSnapshot,
    pub current: SchemaSnapshot,
}

impl SchemaChange {
    pub fn removed_property_names_lowercase(&self) -> HashSet<String> {
        let prev: HashSet<String> = self
            .previous
            .props
            .iter()
            .filter_map(|p| {
                p.get(2)
                    .and_then(|v| v.as_str())
                    .map(str::to_ascii_lowercase)
            })
            .collect();
        let curr: HashSet<String> = self
            .current
            .props
            .iter()
            .filter_map(|p| {
                p.get(2)
                    .and_then(|v| v.as_str())
                    .map(str::to_ascii_lowercase)
            })
            .collect();
        prev.difference(&curr).cloned().collect()
    }
}

/// Native compatibility database loaded from `_internal/wr_assets/native_compat/compatibility.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatDatabase {
    #[serde(default)]
    pub schema_id: String,
    pub global_catalog_sha256: String,
    pub current_mapping_sha256: String,
    #[serde(default)]
    pub legacy_mapping_sha256: String,
    #[serde(default)]
    pub changes: BTreeMap<String, SchemaChange>,
    #[serde(default)]
    pub affected_classes: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub physics_order: Vec<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl CompatDatabase {
    pub fn load(root: &Path) -> Result<Self> {
        let path = root
            .join("_internal")
            .join("wr_assets")
            .join("native_compat")
            .join("compatibility.json");
        let text = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("Invalid JSON in {}", path.display()))
    }

    /// Verify ACR's stock `global.utoc` against the pinned native ABI catalog hash.
    pub fn verify_acr_catalog(&self, acr_paks_dir: &Path) -> Result<()> {
        let global = acr_paks_dir.join("global.utoc");
        let actual = sha256_file(&global)?;
        if actual != self.global_catalog_sha256 {
            bail!(
                "ACR global.utoc SHA-256 mismatch (found {actual}, expected {}). \
                 This ACR build needs an updated serialization mapping.",
                self.global_catalog_sha256
            );
        }
        Ok(())
    }

    /// Recursively strip retired properties from typed binary property maps (zero JSON needed!).
    pub fn sanitize_properties(
        &self,
        class_name: &str,
        props: &mut BTreeMap<String, PropertyValue>,
    ) -> usize {
        let mut removed_count = 0usize;
        if let Some(schemas) = self.affected_classes.get(class_name) {
            for schema in schemas {
                if let Some(change) = self.changes.get(schema) {
                    let retired = change.removed_property_names_lowercase();
                    let before = props.len();
                    props.retain(|k, _| !retired.contains(&k.to_ascii_lowercase()));
                    removed_count += before - props.len();
                }
            }
        }
        for val in props.values_mut() {
            removed_count += self.sanitize_value(val);
        }
        removed_count
    }

    fn sanitize_value(&self, val: &mut PropertyValue) -> usize {
        let mut count = 0usize;
        match val {
            PropertyValue::Struct {
                struct_type,
                fields,
            } => {
                if let Some(change) = self.changes.get(struct_type.as_str()) {
                    let retired = change.removed_property_names_lowercase();
                    let before = fields.len();
                    fields.retain(|k, _| !retired.contains(&k.to_ascii_lowercase()));
                    count += before - fields.len();
                }
                for child in fields.values_mut() {
                    count += self.sanitize_value(child);
                }
            }
            PropertyValue::Array(items) => {
                for item in items {
                    count += self.sanitize_value(item);
                }
            }
            PropertyValue::Map(pairs) => {
                for (k, v) in pairs {
                    count += self.sanitize_value(k);
                    count += self.sanitize_value(v);
                }
            }
            _ => {}
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn load_shipped_compatibility_json() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let db = CompatDatabase::load(&root).unwrap();
        assert_eq!(db.global_catalog_sha256.len(), 64);
        assert!(!db.changes.is_empty());
        assert!(!db.affected_classes.is_empty());
    }
}
