use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use stage_core::fs_ops::{hex_lower, sha256_file};
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::toc::{CompressionBlock, IoStoreToc};

const MEM_BLOCK_ALIGN: u64 = 65536;
const NORMAL_BLOCK_ALIGN: u64 = 16;
const COMPRESS_BATCH_BLOCKS: usize = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionReport {
    pub source_ucas_bytes: u64,
    pub output_ucas_bytes: u64,
    pub blocks_total: usize,
    pub blocks_compressed: usize,
    pub payload_sha256: String,
    pub utoc_sha256: String,
    pub ucas_sha256: String,
}

/// Returns true if a TOC needs lossless repacking: either uncompressed or has any compressed bootstrap block.
pub fn needs_repack(toc: &IoStoreToc) -> bool {
    if !toc.is_compressed() {
        return true;
    }
    toc.bootstrap_blocks
        .iter()
        .any(|&idx| toc.blocks[idx].method_index != 0)
}

/// Verify that two `IoStore` containers decode to bit-identical payloads across every block,
/// preserving chunk identity, virtual offsets, directory index, chunk hashes, and memory-mapped flags.
pub fn compare_containers(source_toc_path: &Path, dest_toc_path: &Path) -> Result<String> {
    let old = IoStoreToc::open(source_toc_path)?;
    let new = IoStoreToc::open(dest_toc_path)?;

    if old.block_start != new.block_start
        || old.chunk_count != new.chunk_count
        || old.block_count != new.block_count
    {
        bail!("Container structural header mismatch between source and compressed output");
    }

    // Header before blocks must match except method_count/method_length (36..44) and container_flags (80)
    let mut before = old.data[..old.block_start].to_vec();
    let after = &new.data[..new.block_start];
    before[36..44].copy_from_slice(&after[36..44]);
    before[80] = after[80];
    if before != after {
        bail!("Changed chunk identity, virtual offset, or container header");
    }

    if old.data[old.methods_end..old.meta_start] != new.data[new.methods_end..new.meta_start] {
        bail!("Changed IoStore DirectoryIndex");
    }

    for i in 0..old.chunk_count {
        let a = &old.data[old.meta_start + i * 24..old.meta_start + (i + 1) * 24];
        let b = &new.data[new.meta_start + i * 24..new.meta_start + (i + 1) * 24];
        if a[0..20] != b[0..20] || a[21..24] != b[21..24] || (a[20] & !1) != (b[20] & !1) {
            bail!("Changed chunk hash or memory-mapping flags on chunk {i}");
        }
    }

    let mut ucas_a = File::open(old.ucas_path())?;
    let mut ucas_b = File::open(new.ucas_path())?;
    let mut hasher = Sha256::new();
    for i in 0..old.block_count {
        let raw_a = old.read_block(&mut ucas_a, i, None)?;
        let raw_b = new.read_block(&mut ucas_b, i, None)?;
        if raw_a != raw_b {
            bail!("Decompressed payload mismatch in block {i}");
        }
        hasher.update(&raw_a);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn encode_blocks_parallel(
    toc: &IoStoreToc,
    src_ucas: &mut File,
    dst_ucas: &mut BufWriter<File>,
    level: u32,
) -> Result<(Vec<CompressionBlock>, usize)> {
    let mut new_blocks = Vec::with_capacity(toc.block_count);
    let mut cur_offset: u64 = 0;
    let mut blocks_compressed = 0usize;

    for batch_start in (0..toc.block_count).step_by(COMPRESS_BATCH_BLOCKS) {
        let batch_end = (batch_start + COMPRESS_BATCH_BLOCKS).min(toc.block_count);
        let mut raw_batch: Vec<(usize, Vec<u8>, bool)> =
            Vec::with_capacity(batch_end - batch_start);

        for idx in batch_start..batch_end {
            let raw = toc.read_block(src_ucas, idx, None)?;
            let keep_uncompressed =
                toc.memory_blocks.contains(&idx) || toc.bootstrap_blocks.contains(&idx);
            raw_batch.push((idx, raw, keep_uncompressed));
        }

        let encoded: Vec<(usize, Vec<u8>, u32, u8)> = raw_batch
            .into_par_iter()
            .map(|(idx, raw, keep_uncompressed)| {
                let raw_len = raw.len() as u32;
                if keep_uncompressed || raw.is_empty() {
                    return (idx, raw, raw_len, 0u8);
                }
                let mut enc =
                    ZlibEncoder::new(Vec::with_capacity(raw.len()), Compression::new(level));
                if enc.write_all(&raw).is_ok()
                    && let Ok(comp) = enc.finish()
                    && comp.len() < raw.len()
                {
                    return (idx, comp, raw_len, 1u8);
                }
                (idx, raw, raw_len, 0u8)
            })
            .collect();

        for (idx, payload, raw_len, method) in encoded {
            let align = if toc.memory_blocks.contains(&idx) {
                MEM_BLOCK_ALIGN
            } else {
                NORMAL_BLOCK_ALIGN
            };
            let aligned = (cur_offset + align - 1) & !(align - 1);
            if aligned > cur_offset {
                let pad = (aligned - cur_offset) as usize;
                let zeros = vec![0u8; pad];
                dst_ucas.write_all(&zeros)?;
                cur_offset = aligned;
            }
            dst_ucas.write_all(&payload)?;
            if method != 0 {
                blocks_compressed += 1;
            }
            new_blocks.push(CompressionBlock {
                offset: cur_offset,
                compressed_size: payload.len() as u32,
                uncompressed_size: raw_len,
                method_index: method,
            });
            cur_offset += payload.len() as u64;
        }
    }
    dst_ucas.flush()?;
    Ok((new_blocks, blocks_compressed))
}

fn rebuild_compressed_toc(toc: &IoStoreToc, new_blocks: &[CompressionBlock]) -> Vec<u8> {
    let mut out_toc = Vec::with_capacity(toc.data.len() + 32);
    out_toc.extend_from_slice(&toc.data[..toc.block_start]);
    // Set method_count = 1, method_length = 32, container_flags |= 1
    LittleEndian::write_u32(&mut out_toc[36..40], 1);
    LittleEndian::write_u32(&mut out_toc[40..44], 32);
    out_toc[80] |= 1;

    for blk in new_blocks {
        out_toc.extend_from_slice(&blk.encode());
    }

    // CompressionMethods: "Zlib" padded to 32 bytes
    let mut method_slot = [0u8; 32];
    method_slot[..4].copy_from_slice(b"Zlib");
    out_toc.extend_from_slice(&method_slot);

    // DirectoryIndex verbatim
    out_toc.extend_from_slice(&toc.data[toc.methods_end..toc.meta_start]);

    // Updated ChunkMetas (update bit 0 compressed flag per chunk)
    for (i, ch) in toc.chunks.iter().enumerate() {
        let mut meta = [0u8; 24];
        meta.copy_from_slice(&toc.data[toc.meta_start + i * 24..toc.meta_start + (i + 1) * 24]);
        let any_comp = (ch.first_block..ch.end_block).any(|b| new_blocks[b].method_index != 0);
        meta[20] = (meta[20] & !1) | u8::from(any_comp);
        out_toc.extend_from_slice(&meta);
    }
    out_toc
}

/// Losslessly compress an unsigned, single-partition UE 5.6 `IoStore` container with multi-threaded Rayon Zlib.
/// Keeps `memory_blocks` (64 KiB aligned) and `bootstrap_blocks` (`ScriptObjects`/`ContainerHeader`) uncompressed.
pub fn compress_container(
    source_toc_path: &Path,
    dest_toc_path: &Path,
    level: u32,
) -> Result<CompressionReport> {
    let toc = IoStoreToc::open(source_toc_path)?;
    for m in &toc.methods {
        if m != "Zlib" {
            bail!("compress_container supports only uncompressed or Zlib inputs (found '{m}')");
        }
    }

    let source_ucas_path = toc.ucas_path();
    let source_ucas_bytes = fs::metadata(&source_ucas_path)?.len();

    if let Some(parent) = dest_toc_path.parent() {
        fs::create_dir_all(parent)?;
    }

    // Copy .pak verbatim if present
    let src_pak = source_toc_path.with_extension("pak");
    if src_pak.is_file() {
        fs::copy(&src_pak, dest_toc_path.with_extension("pak"))?;
    }

    // Read & compress blocks in parallel batches to bound peak RAM
    let dest_ucas_path = dest_toc_path.with_extension("ucas");
    let mut src_ucas = File::open(&source_ucas_path)?;
    let mut dst_ucas = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&dest_ucas_path)?);
    let (new_blocks, blocks_compressed) =
        encode_blocks_parallel(&toc, &mut src_ucas, &mut dst_ucas, level)?;
    drop(dst_ucas);

    let out_toc = rebuild_compressed_toc(&toc, &new_blocks);
    fs::write(dest_toc_path, &out_toc)
        .with_context(|| format!("Failed to write compressed TOC {}", dest_toc_path.display()))?;

    // Bit-exact readback verification
    let payload_sha256 = compare_containers(source_toc_path, dest_toc_path)?;
    let output_ucas_bytes = fs::metadata(&dest_ucas_path)?.len();

    Ok(CompressionReport {
        source_ucas_bytes,
        output_ucas_bytes,
        blocks_total: toc.block_count,
        blocks_compressed,
        payload_sha256,
        utoc_sha256: sha256_file(dest_toc_path)?,
        ucas_sha256: sha256_file(&dest_ucas_path)?,
    })
}

/// Losslessly repair a container whose bootstrap chunks (`ScriptObjects`/`ContainerHeader`) were compressed:
/// appends uncompressed copies of those blocks to `.ucas` (16-byte aligned) and patches the TOC entries.
pub fn repair_bootstrap(source_toc_path: &Path, dest_toc_path: &Path) -> Result<String> {
    let toc = IoStoreToc::open(source_toc_path)?;
    if let Some(parent) = dest_toc_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let src_pak = source_toc_path.with_extension("pak");
    if src_pak.is_file() {
        fs::copy(&src_pak, dest_toc_path.with_extension("pak"))?;
    }
    let dst_ucas_path = dest_toc_path.with_extension("ucas");
    fs::copy(toc.ucas_path(), &dst_ucas_path)?;

    let mut src_ucas = File::open(toc.ucas_path())?;
    let mut dst_ucas = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&dst_ucas_path)?;
    let mut cur_offset = dst_ucas.seek(SeekFrom::End(0))?;

    let mut out_toc = toc.data.clone();
    let mut blocks = toc.blocks.clone();

    let mut bad_blocks: Vec<usize> = toc
        .bootstrap_blocks
        .iter()
        .copied()
        .filter(|&b| blocks[b].method_index != 0)
        .collect();
    bad_blocks.sort_unstable();

    for b in bad_blocks {
        let raw = toc.read_block(&mut src_ucas, b, None)?;
        let aligned = (cur_offset + NORMAL_BLOCK_ALIGN - 1) & !(NORMAL_BLOCK_ALIGN - 1);
        if aligned > cur_offset {
            let pad = vec![0u8; (aligned - cur_offset) as usize];
            dst_ucas.write_all(&pad)?;
            cur_offset = aligned;
        }
        dst_ucas.write_all(&raw)?;
        blocks[b] = CompressionBlock {
            offset: cur_offset,
            compressed_size: raw.len() as u32,
            uncompressed_size: raw.len() as u32,
            method_index: 0,
        };
        cur_offset += raw.len() as u64;
        let enc = blocks[b].encode();
        out_toc[toc.block_start + b * 12..toc.block_start + (b + 1) * 12].copy_from_slice(&enc);
    }
    dst_ucas.flush()?;

    // Update compressed bit on chunks
    for (i, ch) in toc.chunks.iter().enumerate() {
        let any_comp = (ch.first_block..ch.end_block).any(|b| blocks[b].method_index != 0);
        let flag_off = toc.meta_start + i * 24 + 20;
        out_toc[flag_off] = (out_toc[flag_off] & !1) | u8::from(any_comp);
    }

    fs::write(dest_toc_path, &out_toc)?;
    compare_containers(source_toc_path, dest_toc_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toc::{
        CHUNK_TYPE_EXPORT_BUNDLE_DATA, CHUNK_TYPE_SCRIPT_OBJECTS, TOC_HEADER_SIZE, TOC_MAGIC,
        TOC_VERSION_UE5_6,
    };
    use std::path::PathBuf;

    /// Build a minimal synthetic valid UE 5.6 `IoStore` TOC v8 + UCAS for unit testing.
    fn make_synthetic_iostore(dir: &Path, stem: &str, compress_bootstrap: bool) -> PathBuf {
        let toc_path = dir.join(format!("{stem}.utoc"));
        let ucas_path = dir.join(format!("{stem}.ucas"));

        let block_size: u32 = 65536;
        let payload_bootstrap = b"BOOTSTRAP_METADATA_BLOCK_REPEAT_REPEAT_REPEAT_REPEAT".repeat(64);
        let payload_asset = b"UNREAL_ASSET_PAYLOAD_DATA_PATTERN_0123456789ABCDEF".repeat(200);

        let mut ucas = Vec::new();
        let mut blocks = Vec::new();
        let mut methods = Vec::new();
        let mut container_flags = 0u8;

        // Block 0: bootstrap chunk
        if compress_bootstrap {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&payload_bootstrap).unwrap();
            let comp = enc.finish().unwrap();
            blocks.push(CompressionBlock {
                offset: 0,
                compressed_size: comp.len() as u32,
                uncompressed_size: payload_bootstrap.len() as u32,
                method_index: 1,
            });
            ucas.extend_from_slice(&comp);
            methods.push("Zlib");
            container_flags |= 1;
        } else {
            blocks.push(CompressionBlock {
                offset: 0,
                compressed_size: payload_bootstrap.len() as u32,
                uncompressed_size: payload_bootstrap.len() as u32,
                method_index: 0,
            });
            ucas.extend_from_slice(&payload_bootstrap);
        }

        // Align to 16
        while ucas.len() % 16 != 0 {
            ucas.push(0);
        }

        // Block 1: normal asset chunk
        let blk1_off = ucas.len() as u64;
        blocks.push(CompressionBlock {
            offset: blk1_off,
            compressed_size: payload_asset.len() as u32,
            uncompressed_size: payload_asset.len() as u32,
            method_index: 0,
        });
        ucas.extend_from_slice(&payload_asset);
        fs::write(&ucas_path, &ucas).unwrap();

        // Build TOC v8
        let chunk_count: u32 = 2;
        let block_count: u32 = 2;
        let method_count: u32 = methods.len() as u32;
        let method_length: u32 = if method_count > 0 { 32 } else { 0 };
        let mut header = vec![0u8; TOC_HEADER_SIZE];
        header[0..16].copy_from_slice(TOC_MAGIC);
        header[16] = TOC_VERSION_UE5_6;
        LittleEndian::write_u32(&mut header[20..24], TOC_HEADER_SIZE as u32);
        LittleEndian::write_u32(&mut header[24..28], chunk_count);
        LittleEndian::write_u32(&mut header[28..32], block_count);
        LittleEndian::write_u32(&mut header[32..36], 12);
        LittleEndian::write_u32(&mut header[36..40], method_count);
        LittleEndian::write_u32(&mut header[40..44], method_length);
        LittleEndian::write_u32(&mut header[44..48], block_size);
        LittleEndian::write_u32(&mut header[48..52], 0); // directory_size = 0
        LittleEndian::write_u32(&mut header[52..56], 1); // partitions = 1
        header[80] = container_flags;

        let mut toc = header;
        // ChunkIds (2 * 12B)
        let mut id0 = [0u8; 12];
        id0[0] = 1;
        id0[11] = CHUNK_TYPE_SCRIPT_OBJECTS;
        let mut id1 = [0u8; 12];
        id1[0] = 2;
        id1[11] = CHUNK_TYPE_EXPORT_BUNDLE_DATA;
        toc.extend_from_slice(&id0);
        toc.extend_from_slice(&id1);

        // ChunkOffsetLengths (2 * 10B big-endian)
        let mut write_ol = |off: u64, len: u64| {
            let ob = off.to_be_bytes();
            let lb = len.to_be_bytes();
            toc.extend_from_slice(&ob[3..8]);
            toc.extend_from_slice(&lb[3..8]);
        };
        write_ol(0, payload_bootstrap.len() as u64);
        write_ol(u64::from(block_size), payload_asset.len() as u64);

        // CompressionBlocks
        for b in &blocks {
            toc.extend_from_slice(&b.encode());
        }
        // Methods
        for m in &methods {
            let mut slot = [0u8; 32];
            slot[..m.len()].copy_from_slice(m.as_bytes());
            toc.extend_from_slice(&slot);
        }
        // ChunkMetas (2 * 24B)
        let mut m0 = [0u8; 24];
        m0[20] = u8::from(compress_bootstrap);
        let m1 = [0u8; 24];
        toc.extend_from_slice(&m0);
        toc.extend_from_slice(&m1);

        fs::write(&toc_path, &toc).unwrap();
        toc_path
    }

    #[test]
    fn compress_and_bootstrap_repair_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "ue_iostore_test_{}",
            stage_core::fs_ops::random_hex(6)
        ));
        fs::create_dir_all(&dir).unwrap();

        // 1) Uncompressed -> compressed (bootstrap must remain uncompressed!)
        let src = make_synthetic_iostore(&dir, "raw_stage", false);
        let dst = dir.join("comp_stage.utoc");
        let report = compress_container(&src, &dst, 6).unwrap();
        assert!(report.output_ucas_bytes < report.source_ucas_bytes);
        assert_eq!(report.blocks_compressed, 1);

        let parsed = IoStoreToc::open(&dst).unwrap();
        assert!(!needs_repack(&parsed));
        assert_eq!(parsed.blocks[0].method_index, 0); // bootstrap untouched
        assert_eq!(parsed.blocks[1].method_index, 1); // asset compressed

        // 2) Broken container with compressed bootstrap -> repair_bootstrap fixes it
        let broken = make_synthetic_iostore(&dir, "broken_boot", true);
        let parsed_broken = IoStoreToc::open(&broken).unwrap();
        assert!(needs_repack(&parsed_broken));

        let fixed = dir.join("fixed_boot.utoc");
        repair_bootstrap(&broken, &fixed).unwrap();
        let parsed_fixed = IoStoreToc::open(&fixed).unwrap();
        assert!(!needs_repack(&parsed_fixed));
        assert_eq!(parsed_fixed.blocks[0].method_index, 0);

        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
    }
}
