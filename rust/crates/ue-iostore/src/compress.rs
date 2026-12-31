use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use flate2::{Compress, Compression, Decompress, FlushCompress, Status};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use stage_core::fs_ops::hex_lower;
use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::toc::{CompressionBlock, IoStoreToc};

const MEM_BLOCK_ALIGN: u64 = 65536;
const NORMAL_BLOCK_ALIGN: u64 = 16;
const COMPRESS_BATCH_BLOCKS: usize = 256;
const UCAS_WRITER_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Controls post-compression readback verification against the source container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerifyMode {
    /// Read back both containers, decompress every block in parallel, and verify bit-exact equality.
    #[default]
    FullReadback,
    /// Skip the readback pass; `payload_sha256` is still computed in-flight from the source blocks.
    SkipReadback,
}

/// Options controlling container compression, verification, and output hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressOptions {
    pub level: u32,
    pub verify: VerifyMode,
    pub compute_output_sha256: bool,
}

impl CompressOptions {
    pub const fn new(level: u32) -> Self {
        Self {
            level,
            verify: VerifyMode::FullReadback,
            compute_output_sha256: true,
        }
    }
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self::new(6)
    }
}

struct ThreadCompressor {
    level: u32,
    compress: Compress,
    scratch: Vec<u8>,
}

struct ThreadDecompressor {
    zlib: Decompress,
    scratch_a: Vec<u8>,
    scratch_b: Vec<u8>,
}

thread_local! {
    static THREAD_COMPRESSOR: RefCell<Option<ThreadCompressor>> = const { RefCell::new(None) };
    static THREAD_DECOMPRESSOR: RefCell<Option<ThreadDecompressor>> = const { RefCell::new(None) };
}

struct HashingWriter<W> {
    inner: W,
    hasher: Option<Sha256>,
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        if let Some(hasher) = &mut self.hasher {
            hasher.update(&buf[..written]);
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct BatchBlock {
    idx: usize,
    buf: Vec<u8>,
    keep_uncompressed: bool,
    method: u8,
}

struct EncodedBatch {
    new_blocks: Vec<CompressionBlock>,
    blocks_compressed: usize,
    output_ucas_bytes: u64,
    payload_sha256: Option<String>,
}

fn with_thread_decompressor<R>(f: impl FnOnce(&mut ThreadDecompressor) -> R) -> R {
    THREAD_DECOMPRESSOR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let state = slot.get_or_insert_with(|| ThreadDecompressor {
            zlib: Decompress::new(true),
            scratch_a: Vec::new(),
            scratch_b: Vec::new(),
        });
        f(state)
    })
}

fn try_compress_block_in_place(raw: &mut Vec<u8>, level: u32) -> bool {
    THREAD_COMPRESSOR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let state = slot.get_or_insert_with(|| ThreadCompressor {
            level,
            compress: Compress::new(Compression::new(level), true),
            scratch: Vec::with_capacity(raw.len()),
        });
        if state.level == level {
            state.compress.reset();
        } else {
            state.level = level;
            state.compress = Compress::new(Compression::new(level), true);
        }

        state.scratch.clear();
        state.scratch.reserve(raw.len());

        let status = state
            .compress
            .compress_vec(raw, &mut state.scratch, FlushCompress::Finish);
        if matches!(status, Ok(Status::StreamEnd))
            && state.compress.total_in() == raw.len() as u64
            && state.scratch.len() < raw.len()
        {
            raw.clear();
            raw.extend_from_slice(&state.scratch);
            true
        } else {
            false
        }
    })
}

fn compress_batch(items: Vec<BatchBlock>, level: u32) -> Vec<(BatchBlock, u32)> {
    items
        .into_par_iter()
        .map(|mut item| {
            let raw_len = item.buf.len() as u32;
            if !item.keep_uncompressed
                && !item.buf.is_empty()
                && try_compress_block_in_place(&mut item.buf, level)
            {
                item.method = 1;
            }
            (item, raw_len)
        })
        .collect()
}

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
    compare_containers_with_progress(source_toc_path, dest_toc_path, 0, 0, &|_, _| {})
}

fn compare_containers_with_progress(
    source_toc_path: &Path,
    dest_toc_path: &Path,
    progress_offset: usize,
    progress_total: usize,
    on_progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<String> {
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
    let mut pool_a: Vec<Vec<u8>> = Vec::with_capacity(COMPRESS_BATCH_BLOCKS);
    let mut pool_b: Vec<Vec<u8>> = Vec::with_capacity(COMPRESS_BATCH_BLOCKS);

    for batch_start in (0..old.block_count).step_by(COMPRESS_BATCH_BLOCKS) {
        let batch_end = (batch_start + COMPRESS_BATCH_BLOCKS).min(old.block_count);
        let mut raw_batch = Vec::with_capacity(batch_end - batch_start);
        for idx in batch_start..batch_end {
            let mut buf_a = pool_a.pop().unwrap_or_default();
            let mut buf_b = pool_b.pop().unwrap_or_default();
            old.read_raw_block(&mut ucas_a, idx, &mut buf_a)?;
            new.read_raw_block(&mut ucas_b, idx, &mut buf_b)?;
            raw_batch.push((idx, buf_a, buf_b));
        }

        let verified = raw_batch
            .into_par_iter()
            .map(|(idx, mut buf_a, buf_b)| -> Result<(Vec<u8>, Vec<u8>)> {
                let old_comp = old.blocks[idx].method_index != 0;
                let new_comp = new.blocks[idx].method_index != 0;
                with_thread_decompressor(|dec| {
                    if old_comp {
                        old.decompress_raw_block(
                            idx,
                            &buf_a,
                            &mut dec.scratch_a,
                            None,
                            Some(&mut dec.zlib),
                        )?;
                    } else if buf_a.len() != old.blocks[idx].uncompressed_size as usize {
                        bail!("Uncompressed block {idx} length mismatch");
                    }
                    if new_comp {
                        new.decompress_raw_block(
                            idx,
                            &buf_b,
                            &mut dec.scratch_b,
                            None,
                            Some(&mut dec.zlib),
                        )?;
                    } else if buf_b.len() != new.blocks[idx].uncompressed_size as usize {
                        bail!("Uncompressed block {idx} length mismatch");
                    }
                    let slice_a = if old_comp {
                        &dec.scratch_a[..]
                    } else {
                        &buf_a[..]
                    };
                    let slice_b = if new_comp {
                        &dec.scratch_b[..]
                    } else {
                        &buf_b[..]
                    };
                    if slice_a != slice_b {
                        bail!("Decompressed payload mismatch in block {idx}");
                    }
                    if old_comp {
                        buf_a.clear();
                        buf_a.extend_from_slice(&dec.scratch_a);
                    }
                    Ok((buf_a, buf_b))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        for (buf_a, buf_b) in verified {
            hasher.update(&buf_a);
            pool_a.push(buf_a);
            pool_b.push(buf_b);
        }

        if progress_total > 0 {
            on_progress(progress_offset + batch_end, progress_total);
        }
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn encode_blocks_parallel(
    toc: &IoStoreToc,
    src_ucas: &mut File,
    dst_ucas: &mut BufWriter<HashingWriter<File>>,
    options: CompressOptions,
    progress_total: usize,
    on_progress: &(dyn Fn(usize, usize) + Sync),
) -> Result<EncodedBatch> {
    let mut new_blocks = Vec::with_capacity(toc.block_count);
    let mut cur_offset: u64 = 0;
    let mut blocks_compressed = 0usize;
    let mut payload_hasher = (options.verify == VerifyMode::SkipReadback).then(Sha256::new);
    let mut raw_pool: Vec<Vec<u8>> = Vec::with_capacity(COMPRESS_BATCH_BLOCKS);
    let zeros = vec![0u8; MEM_BLOCK_ALIGN as usize];

    for batch_start in (0..toc.block_count).step_by(COMPRESS_BATCH_BLOCKS) {
        let batch_end = (batch_start + COMPRESS_BATCH_BLOCKS).min(toc.block_count);
        let mut raw_batch: Vec<BatchBlock> = Vec::with_capacity(batch_end - batch_start);
        let mut batch_has_compressed = false;

        for idx in batch_start..batch_end {
            let mut buf = raw_pool.pop().unwrap_or_default();
            toc.read_raw_block(src_ucas, idx, &mut buf)?;
            if toc.blocks[idx].method_index != 0 {
                batch_has_compressed = true;
            }
            let keep_uncompressed =
                toc.memory_blocks.contains(&idx) || toc.bootstrap_blocks.contains(&idx);
            raw_batch.push(BatchBlock {
                idx,
                buf,
                keep_uncompressed,
                method: 0,
            });
        }

        let ready_batch = if batch_has_compressed {
            raw_batch
                .into_par_iter()
                .map(|mut item| -> Result<BatchBlock> {
                    if toc.blocks[item.idx].method_index != 0 {
                        with_thread_decompressor(|dec| -> Result<()> {
                            toc.decompress_raw_block(
                                item.idx,
                                &item.buf,
                                &mut dec.scratch_a,
                                None,
                                Some(&mut dec.zlib),
                            )?;
                            item.buf.clear();
                            item.buf.extend_from_slice(&dec.scratch_a);
                            Ok(())
                        })?;
                    } else if item.buf.len() != toc.blocks[item.idx].uncompressed_size as usize {
                        bail!("Uncompressed block {} length mismatch", item.idx);
                    }
                    Ok(item)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            for item in &raw_batch {
                if item.buf.len() != toc.blocks[item.idx].uncompressed_size as usize {
                    bail!("Uncompressed block {} length mismatch", item.idx);
                }
            }
            raw_batch
        };

        if let Some(hasher) = &mut payload_hasher {
            for item in &ready_batch {
                hasher.update(&item.buf);
            }
        }

        let encoded = compress_batch(ready_batch, options.level);

        for (item, raw_len) in encoded {
            let align = if toc.memory_blocks.contains(&item.idx) {
                MEM_BLOCK_ALIGN
            } else {
                NORMAL_BLOCK_ALIGN
            };
            let aligned = (cur_offset + align - 1) & !(align - 1);
            if aligned > cur_offset {
                let pad = (aligned - cur_offset) as usize;
                dst_ucas.write_all(&zeros[..pad])?;
                cur_offset = aligned;
            }
            dst_ucas.write_all(&item.buf)?;
            if item.method != 0 {
                blocks_compressed += 1;
            }
            new_blocks.push(CompressionBlock {
                offset: cur_offset,
                compressed_size: item.buf.len() as u32,
                uncompressed_size: raw_len,
                method_index: item.method,
            });
            cur_offset += item.buf.len() as u64;
            raw_pool.push(item.buf);
        }

        on_progress(batch_end, progress_total);
    }
    dst_ucas.flush()?;
    Ok(EncodedBatch {
        new_blocks,
        blocks_compressed,
        output_ucas_bytes: cur_offset,
        payload_sha256: payload_hasher.map(|h| hex_lower(&h.finalize())),
    })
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
    compress_container_with_progress(
        source_toc_path,
        dest_toc_path,
        CompressOptions::new(level),
        &|_, _| {},
    )
}

/// Losslessly compress an unsigned, single-partition UE 5.6 `IoStore` container with explicit
/// verification/hashing options and monotonic `(done, total)` progress reporting.
pub fn compress_container_with_progress(
    source_toc_path: &Path,
    dest_toc_path: &Path,
    options: CompressOptions,
    on_progress: &(dyn Fn(usize, usize) + Sync),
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

    let progress_total = match options.verify {
        VerifyMode::FullReadback => toc.block_count * 2,
        VerifyMode::SkipReadback => toc.block_count,
    };
    if toc.block_count == 0 {
        on_progress(0, 0);
    }

    // Read & compress blocks in parallel batches to bound peak RAM while hashing `.ucas` in-flight
    let dest_ucas_path = dest_toc_path.with_extension("ucas");
    let mut src_ucas = File::open(&source_ucas_path)?;
    let writer = HashingWriter {
        inner: File::create(&dest_ucas_path)?,
        hasher: options.compute_output_sha256.then(Sha256::new),
    };
    let mut dst_ucas = BufWriter::with_capacity(UCAS_WRITER_BUFFER_BYTES, writer);
    let encoded = encode_blocks_parallel(
        &toc,
        &mut src_ucas,
        &mut dst_ucas,
        options,
        progress_total,
        on_progress,
    )?;
    let hashing_writer = dst_ucas
        .into_inner()
        .map_err(io::IntoInnerError::into_error)
        .with_context(|| {
            format!(
                "Failed to flush compressed UCAS {}",
                dest_ucas_path.display()
            )
        })?;
    let ucas_sha256 = hashing_writer
        .hasher
        .map(|h| hex_lower(&h.finalize()))
        .unwrap_or_default();
    drop(hashing_writer.inner);

    let out_toc = rebuild_compressed_toc(&toc, &encoded.new_blocks);
    fs::write(dest_toc_path, &out_toc)
        .with_context(|| format!("Failed to write compressed TOC {}", dest_toc_path.display()))?;
    let utoc_sha256 = if options.compute_output_sha256 {
        hex_lower(&Sha256::digest(&out_toc))
    } else {
        String::new()
    };

    let payload_sha256 = match options.verify {
        VerifyMode::FullReadback => compare_containers_with_progress(
            source_toc_path,
            dest_toc_path,
            toc.block_count,
            progress_total,
            on_progress,
        )?,
        VerifyMode::SkipReadback => encoded.payload_sha256.unwrap_or_default(),
    };

    Ok(CompressionReport {
        source_ucas_bytes,
        output_ucas_bytes: encoded.output_ucas_bytes,
        blocks_total: toc.block_count,
        blocks_compressed: encoded.blocks_compressed,
        payload_sha256,
        utoc_sha256,
        ucas_sha256,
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
    use flate2::write::ZlibEncoder;
    use stage_core::fs_ops::sha256_file;
    use std::path::PathBuf;
    use std::sync::Mutex;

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

    /// Build a multi-block synthetic UE 5.6 container spanning multiple compression batches.
    fn make_multiblock_iostore(dir: &Path, stem: &str, asset_blocks: usize) -> PathBuf {
        let toc_path = dir.join(format!("{stem}.utoc"));
        let ucas_path = dir.join(format!("{stem}.ucas"));

        let block_size: u32 = 65536;
        let payload_bootstrap = b"BOOTSTRAP_METADATA_BLOCK_REPEAT_REPEAT_REPEAT_REPEAT".repeat(64);

        let mut ucas = Vec::new();
        let mut blocks = Vec::new();

        // Chunk 0 / Block 0: bootstrap chunk (must stay uncompressed)
        blocks.push(CompressionBlock {
            offset: 0,
            compressed_size: payload_bootstrap.len() as u32,
            uncompressed_size: payload_bootstrap.len() as u32,
            method_index: 0,
        });
        ucas.extend_from_slice(&payload_bootstrap);

        // Chunk 1 / Blocks 1..=asset_blocks: mix of compressible and incompressible blocks
        let mut asset_len: u64 = 0;
        for i in 0..asset_blocks {
            while ucas.len() % 16 != 0 {
                ucas.push(0);
            }
            let payload: Vec<u8> = if i % 5 == 0 {
                // Pseudo-random incompressible full block (xorshift64)
                let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (i as u64 + 1);
                let mut out = Vec::with_capacity(block_size as usize);
                for _ in 0..block_size {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    out.push((state & 0xFF) as u8);
                }
                out
            } else {
                // Compressible full block (last block partial to cover tail handling)
                let len = if i + 1 == asset_blocks {
                    12_345
                } else {
                    block_size as usize
                };
                (0..len).map(|b| ((b + i * 7) % 19) as u8).collect()
            };
            let off = ucas.len() as u64;
            blocks.push(CompressionBlock {
                offset: off,
                compressed_size: payload.len() as u32,
                uncompressed_size: payload.len() as u32,
                method_index: 0,
            });
            asset_len += payload.len() as u64;
            ucas.extend_from_slice(&payload);
        }
        fs::write(&ucas_path, &ucas).unwrap();

        let chunk_count: u32 = 2;
        let block_count: u32 = blocks.len() as u32;
        let mut header = vec![0u8; TOC_HEADER_SIZE];
        header[0..16].copy_from_slice(TOC_MAGIC);
        header[16] = TOC_VERSION_UE5_6;
        LittleEndian::write_u32(&mut header[20..24], TOC_HEADER_SIZE as u32);
        LittleEndian::write_u32(&mut header[24..28], chunk_count);
        LittleEndian::write_u32(&mut header[28..32], block_count);
        LittleEndian::write_u32(&mut header[32..36], 12);
        LittleEndian::write_u32(&mut header[44..48], block_size);
        LittleEndian::write_u32(&mut header[52..56], 1);

        let mut toc = header;
        let mut id0 = [0u8; 12];
        id0[0] = 1;
        id0[11] = CHUNK_TYPE_SCRIPT_OBJECTS;
        let mut id1 = [0u8; 12];
        id1[0] = 2;
        id1[11] = CHUNK_TYPE_EXPORT_BUNDLE_DATA;
        toc.extend_from_slice(&id0);
        toc.extend_from_slice(&id1);

        let mut write_ol = |off: u64, len: u64| {
            let ob = off.to_be_bytes();
            let lb = len.to_be_bytes();
            toc.extend_from_slice(&ob[3..8]);
            toc.extend_from_slice(&lb[3..8]);
        };
        write_ol(0, payload_bootstrap.len() as u64);
        write_ol(u64::from(block_size), asset_len);

        for b in &blocks {
            toc.extend_from_slice(&b.encode());
        }
        toc.extend_from_slice(&[0u8; 24]);
        toc.extend_from_slice(&[0u8; 24]);

        fs::write(&toc_path, &toc).unwrap();
        toc_path
    }

    #[test]
    fn compress_with_progress_reports_monotonic_and_matches_disk_hashes() {
        let dir = std::env::temp_dir().join(format!(
            "ue_iostore_prog_{}",
            stage_core::fs_ops::random_hex(6)
        ));
        fs::create_dir_all(&dir).unwrap();

        let src = make_multiblock_iostore(&dir, "multi_src", 300);
        let dst_full = dir.join("multi_full.utoc");
        let events = Mutex::new(Vec::<(usize, usize)>::new());

        let report_full = compress_container_with_progress(
            &src,
            &dst_full,
            CompressOptions::new(6),
            &|done, total| {
                events.lock().unwrap().push((done, total));
            },
        )
        .unwrap();

        let recorded = events.into_inner().unwrap();
        let expected_total = report_full.blocks_total * 2;
        assert!(
            recorded.len() >= 4,
            "expected multi-batch progress callbacks for encode+verify"
        );
        let mut prev_done = 0usize;
        for &(done, total) in &recorded {
            assert_eq!(total, expected_total);
            assert!(
                done >= prev_done,
                "progress regressed: {done} < {prev_done}"
            );
            assert!(done <= total);
            prev_done = done;
        }
        assert_eq!(
            recorded.last().copied(),
            Some((expected_total, expected_total))
        );

        // In-flight hashes match full on-disk SHA-256 hashes and standalone compare_containers
        assert_eq!(
            report_full.ucas_sha256,
            sha256_file(&dst_full.with_extension("ucas")).unwrap()
        );
        assert_eq!(report_full.utoc_sha256, sha256_file(&dst_full).unwrap());
        assert_eq!(
            report_full.payload_sha256,
            compare_containers(&src, &dst_full).unwrap()
        );

        // SkipReadback produces identical payload/output hashes with monotonic single-phase progress
        let dst_fast = dir.join("multi_fast.utoc");
        let fast_events = Mutex::new(Vec::<(usize, usize)>::new());
        let report_fast = compress_container_with_progress(
            &src,
            &dst_fast,
            CompressOptions {
                level: 6,
                verify: VerifyMode::SkipReadback,
                compute_output_sha256: true,
            },
            &|done, total| {
                fast_events.lock().unwrap().push((done, total));
            },
        )
        .unwrap();
        let fast_recorded = fast_events.into_inner().unwrap();
        assert_eq!(
            fast_recorded.last().copied(),
            Some((report_fast.blocks_total, report_fast.blocks_total))
        );
        assert_eq!(report_fast.payload_sha256, report_full.payload_sha256);
        assert_eq!(report_fast.ucas_sha256, report_full.ucas_sha256);
        assert_eq!(report_fast.utoc_sha256, report_full.utoc_sha256);

        // Repacking an already-compressed source preserves exact payload SHA-256
        let dst_repack = dir.join("multi_repack.utoc");
        let report_repack = compress_container_with_progress(
            &dst_full,
            &dst_repack,
            CompressOptions {
                level: 6,
                verify: VerifyMode::SkipReadback,
                compute_output_sha256: false,
            },
            &|_, _| {},
        )
        .unwrap();
        assert_eq!(report_repack.payload_sha256, report_full.payload_sha256);
        assert_eq!(report_repack.ucas_sha256, "");
        assert_eq!(report_repack.utoc_sha256, "");
        assert_eq!(
            compare_containers(&src, &dst_repack).unwrap(),
            report_full.payload_sha256
        );

        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
    }

    #[test]
    fn full_readback_detects_corrupted_block() {
        let dir = std::env::temp_dir().join(format!(
            "ue_iostore_corrupt_{}",
            stage_core::fs_ops::random_hex(6)
        ));
        fs::create_dir_all(&dir).unwrap();

        let src = make_multiblock_iostore(&dir, "corrupt_src", 270);
        let dst = dir.join("corrupt_dst.utoc");
        let report = compress_container(&src, &dst, 6).unwrap();
        assert!(report.blocks_compressed > 0);
        assert_eq!(
            compare_containers(&src, &dst).unwrap(),
            report.payload_sha256
        );

        // Flip a byte inside a compressed block in the second batch
        let parsed = IoStoreToc::open(&dst).unwrap();
        let target_blk = parsed
            .blocks
            .iter()
            .skip(COMPRESS_BATCH_BLOCKS)
            .find(|b| b.method_index != 0)
            .unwrap();
        let ucas_path = dst.with_extension("ucas");
        let mut ucas = fs::read(&ucas_path).unwrap();
        let flip_at = target_blk.offset as usize + (target_blk.compressed_size as usize / 2);
        ucas[flip_at] ^= 0xFF;
        fs::write(&ucas_path, &ucas).unwrap();

        assert!(compare_containers(&src, &dst).is_err());

        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
    }
}
