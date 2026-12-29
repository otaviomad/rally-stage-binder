use anyhow::{Context, Result, bail};
use std::fs;
use std::path::PathBuf;

use crate::pkg::PkgCollection;
use crate::values::resolve_data_uri;

/// Virtual filesystem abstraction over WRC Generations install (`WIN32/PKG/CHUNK_*`, loose files)
/// and the local extracted cache (`work/wrcg_fs/`).
#[derive(Debug, Clone)]
pub struct WrcgFs {
    pub install_root: PathBuf,
    pub cache_root: PathBuf,
}

impl WrcgFs {
    pub fn new(install_root: PathBuf, cache_root: PathBuf) -> Self {
        Self {
            install_root,
            cache_root,
        }
    }

    /// Resolve a virtual path or `DATA:/...` URI against cache first, then loose install files.
    pub fn resolve(&self, uri_or_rel: &str) -> Option<PathBuf> {
        let rel = resolve_data_uri(uri_or_rel);
        let in_cache = self.cache_root.join(&rel);
        if in_cache.is_file() {
            return Some(in_cache);
        }
        let in_install = self.install_root.join(&rel);
        if in_install.is_file() {
            return Some(in_install);
        }
        None
    }

    pub fn read_bytes(&self, uri_or_rel: &str) -> Result<Vec<u8>> {
        let path = self.resolve(uri_or_rel).ok_or_else(|| {
            anyhow::anyhow!(
                "WRCG asset '{}' not found in cache ({}) or install ({})",
                uri_or_rel,
                self.cache_root.display(),
                self.install_root.display()
            )
        })?;
        fs::read(&path).with_context(|| format!("Failed to read {}", path.display()))
    }

    /// Enumerate all `WIN32/PKG/CHUNK_*/CHUNK_*_PART*.PKG` archive files in the WRCG installation.
    pub fn list_pkg_archives(&self) -> Result<Vec<PathBuf>> {
        let pkg_root = self.install_root.join("WIN32").join("PKG");
        if !pkg_root.is_dir() {
            bail!("WRCG PKG directory not found: {}", pkg_root.display());
        }
        let mut pkgs = Vec::new();
        for chunk_dir in fs::read_dir(&pkg_root)? {
            let chunk_path = chunk_dir?.path();
            if !chunk_path.is_dir() {
                continue;
            }
            for part in fs::read_dir(&chunk_path)? {
                let p = part?.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("pkg"))
                {
                    pkgs.push(p);
                }
            }
        }
        pkgs.sort();
        Ok(pkgs)
    }

    /// Open a [`PkgCollection`] over `<install_root>/WIN32/PKG` when the WRCG install is present.
    pub fn open_pkg_collection(&self) -> Result<PkgCollection> {
        let pkg_root = self.install_root.join("WIN32").join("PKG");
        if !pkg_root.is_dir() {
            bail!("WRCG PKG directory not found: {}", pkg_root.display());
        }
        PkgCollection::open_dir(pkg_root)
    }

    /// Read bytes from local cache or loose install first, falling back seamlessly to `pkgs`.
    pub fn read_bytes_with_pkg(
        &self,
        uri_or_rel: &str,
        pkgs: Option<&PkgCollection>,
    ) -> Result<Vec<u8>> {
        if let Some(path) = self.resolve(uri_or_rel) {
            return fs::read(&path).with_context(|| format!("Failed to read {}", path.display()));
        }
        if let Some(collection) = pkgs {
            return collection.extract(uri_or_rel);
        }
        bail!(
            "WRCG asset '{}' not found in cache ({}) or install ({})",
            uri_or_rel,
            self.cache_root.display(),
            self.install_root.display()
        )
    }

    /// Validate that a level's required extracted payloads (`.PLM`/`.PRM`/`.PRO`/`.GIS`) are non-empty.
    pub fn validate_cached_level(&self, level: &str) -> Result<PathBuf> {
        let plm = self
            .cache_root
            .join("WIN32")
            .join("LEVELS")
            .join(level)
            .join(format!("{level}.PLM"));
        if !plm.is_file() || fs::metadata(&plm)?.len() == 0 {
            bail!(
                "Missing or empty cached PLM for level {level}: {}",
                plm.display()
            );
        }
        Ok(plm)
    }
}
