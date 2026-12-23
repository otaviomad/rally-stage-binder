use anyhow::{Result, bail};
use stage_core::fs_ops::sha256_bytes;

use crate::package::PACKAGE_TAG;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaterialPatchResult {
    AlreadyCurrent,
    Patched { offset: usize, size: usize },
    NotApplicable,
}

/// Pure-Rust port of `_internal/wr_material_resources.py:repair_payload`:
/// Splices updated stock donor shader bytes into a `MaterialInstanceConstant` `.uexp`
/// at `len - trailer - size` (where trailer is 4-byte UE package magic `0x9E2A83C1` or 0),
/// verifying exact `previous_sha256` before patching.
pub fn patch_material_uexp(
    uexp: &mut [u8],
    previous_sha256: &str,
    current_bytes: &[u8],
) -> Result<MaterialPatchResult> {
    let size = current_bytes.len();
    if size < 1024 || uexp.len() < size {
        return Ok(MaterialPatchResult::NotApplicable);
    }
    let current_sha = sha256_bytes(current_bytes);
    let tag_bytes = PACKAGE_TAG.to_le_bytes();

    for trailer in [4usize, 0usize] {
        if trailer == 4 && (uexp.len() < 4 || uexp[uexp.len() - 4..] != tag_bytes) {
            continue;
        }
        if uexp.len() < size + trailer {
            continue;
        }
        let offset = uexp.len() - trailer - size;
        let slice = &uexp[offset..offset + size];
        let digest = sha256_bytes(slice);
        if digest == current_sha {
            return Ok(MaterialPatchResult::AlreadyCurrent);
        }
        if digest == previous_sha256 {
            uexp[offset..offset + size].copy_from_slice(current_bytes);
            if sha256_bytes(&uexp[offset..offset + size]) != current_sha {
                bail!("Post-patch SHA-256 verification failed");
            }
            return Ok(MaterialPatchResult::Patched { offset, size });
        }
    }
    Ok(MaterialPatchResult::NotApplicable)
}
