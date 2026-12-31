use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use flate2::{Decompress, FlushDecompress, Status};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::oodle::OodleDecoder;

pub const TOC_MAGIC: &[u8; 16] = b"-==--==--==--==-";
pub const TOC_HEADER_SIZE: usize = 144;
pub const TOC_VERSION_UE5_6: u8 = 8;

/// `EIoChunkType` values in UE 5.6 (stored in byte 11 of each 12-byte `FIoChunkId`).
pub const CHUNK_TYPE_EXPORT_BUNDLE_DATA: u8 = 1;
pub const CHUNK_TYPE_BULK_DATA: u8 = 2;
pub const CHUNK_TYPE_OPTIONAL_BULK_DATA: u8 = 3;
pub const CHUNK_TYPE_MEMORY_MAPPED_BULK_DATA: u8 = 4;
pub const CHUNK_TYPE_SCRIPT_OBJECTS: u8 = 5;
pub const CHUNK_TYPE_CONTAINER_HEADER: u8 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkId {
    pub raw: [u8; 12],
}

impl ChunkId {
    #[inline]
    pub fn chunk_type(&self) -> u8 {
        self.raw[11]
    }

    #[inline]
    pub fn is_bootstrap(&self) -> bool {
        matches!(
            self.chunk_type(),
            CHUNK_TYPE_SCRIPT_OBJECTS | CHUNK_TYPE_CONTAINER_HEADER
        )
    }

    pub fn hex(&self) -> String {
        stage_core::fs_ops::hex_lower(&self.raw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkOffsetLength {
    pub offset: u64,
    pub length: u64,
    pub first_block: usize,
    pub end_block: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionBlock {
    pub offset: u64,
    pub compressed_size: u32,
    pub uncompressed_size: u32,
    pub method_index: u8,
}

impl CompressionBlock {
    pub fn encode(&self) -> [u8; 12] {
        let mut out = [0u8; 12];
        let off = self.offset.to_le_bytes();
        out[0..5].copy_from_slice(&off[0..5]);
        let comp = self.compressed_size.to_le_bytes();
        out[5..8].copy_from_slice(&comp[0..3]);
        let raw = self.uncompressed_size.to_le_bytes();
        out[8..11].copy_from_slice(&raw[0..3]);
        out[11] = self.method_index;
        out
    }

    pub fn decode(entry: &[u8]) -> Self {
        let mut off_b = [0u8; 8];
        off_b[0..5].copy_from_slice(&entry[0..5]);
        let offset = u64::from_le_bytes(off_b);

        let mut comp_b = [0u8; 4];
        comp_b[0..3].copy_from_slice(&entry[5..8]);
        let compressed_size = u32::from_le_bytes(comp_b);

        let mut raw_b = [0u8; 4];
        raw_b[0..3].copy_from_slice(&entry[8..11]);
        let uncompressed_size = u32::from_le_bytes(raw_b);

        let method_index = entry[11];
        Self {
            offset,
            compressed_size,
            uncompressed_size,
            method_index,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkMeta {
    pub chunk_hash: [u8; 20],
    pub flags: u8,
    pub padding: [u8; 3],
}

impl ChunkMeta {
    #[inline]
    pub fn is_compressed(&self) -> bool {
        (self.flags & 1) != 0
    }

    #[inline]
    pub fn is_memory_mapped(&self) -> bool {
        (self.flags & 2) != 0
    }
}

#[derive(Debug, Clone)]
pub struct DirectoryEntry {
    pub path: String,
    pub chunk_index: u32,
    pub chunk_id: ChunkId,
}

/// Complete in-memory parsed representation of a UE 5.6 `IoStore` `.utoc` v8 file.
#[derive(Debug, Clone)]
pub struct IoStoreToc {
    pub path: PathBuf,
    pub data: Vec<u8>,
    pub version: u8,
    pub container_flags: u8,
    pub chunk_count: usize,
    pub block_count: usize,
    pub method_count: usize,
    pub method_length: usize,
    pub block_size: u64,
    pub directory_size: usize,
    pub partition_count: u32,
    pub block_start: usize,
    pub methods_start: usize,
    pub methods_end: usize,
    pub meta_start: usize,
    pub methods: Vec<String>,
    pub chunk_ids: Vec<ChunkId>,
    pub chunks: Vec<ChunkOffsetLength>,
    pub blocks: Vec<CompressionBlock>,
    pub metas: Vec<ChunkMeta>,
    pub memory_blocks: HashSet<usize>,
    pub bootstrap_blocks: HashSet<usize>,
}

impl IoStoreToc {
    pub fn open(path: &Path) -> Result<Self> {
        let data =
            fs::read(path).with_context(|| format!("Failed to read TOC {}", path.display()))?;
        Self::parse(path.to_path_buf(), data)
    }

    pub fn parse(path: PathBuf, data: Vec<u8>) -> Result<Self> {
        if data.len() < TOC_HEADER_SIZE || &data[0..16] != TOC_MAGIC {
            bail!("Invalid IoStore header magic in {}", path.display());
        }
        let version = data[16];
        let header_size = LittleEndian::read_u32(&data[20..24]) as usize;
        let chunk_count = LittleEndian::read_u32(&data[24..28]) as usize;
        let block_count = LittleEndian::read_u32(&data[28..32]) as usize;
        let entry_size = LittleEndian::read_u32(&data[32..36]) as usize;
        let method_count = LittleEndian::read_u32(&data[36..40]) as usize;
        let method_length = LittleEndian::read_u32(&data[40..44]) as usize;
        let block_size = u64::from(LittleEndian::read_u32(&data[44..48]));
        let directory_size = LittleEndian::read_u32(&data[48..52]) as usize;
        let partition_count = LittleEndian::read_u32(&data[52..56]);

        if header_size != TOC_HEADER_SIZE || entry_size != 12 || version != TOC_VERSION_UE5_6 {
            bail!(
                "Unsupported IoStore layout in {} (version={version}, header={header_size}, entry={entry_size}; expected UE5.6 v8)",
                path.display()
            );
        }
        let container_flags = data[80];
        if partition_count != 1 || (container_flags & 6) != 0 {
            bail!(
                "Signed, encrypted, or multi-partition IoStore containers are unsupported: {}",
                path.display()
            );
        }
        if block_size == 0 {
            bail!("Invalid IoStore block_size=0 in {}", path.display());
        }

        let seeds = LittleEndian::read_u32(&data[84..88]) as usize;
        let overflow = LittleEndian::read_u32(&data[96..100]) as usize;

        let block_start = header_size + chunk_count * 22 + (seeds + overflow) * 4;
        let methods_start = block_start + block_count * 12;
        let methods_end = methods_start + method_count * method_length;
        let meta_start = methods_end + directory_size;
        let expected_len = meta_start + chunk_count * 24;
        if data.len() != expected_len {
            bail!(
                "Unexpected TOC length in {} (actual={}, expected={})",
                path.display(),
                data.len(),
                expected_len
            );
        }

        let mut methods = Vec::with_capacity(method_count);
        for i in 0..method_count {
            let slice =
                &data[methods_start + i * method_length..methods_start + (i + 1) * method_length];
            let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            methods.push(String::from_utf8_lossy(&slice[..nul]).into_owned());
        }

        let blocks = parse_compression_blocks(
            &data,
            block_start,
            block_count,
            block_size,
            methods.len(),
            &path,
        )?;
        let parsed = parse_chunk_tables(
            &data,
            header_size,
            meta_start,
            chunk_count,
            block_count,
            block_size,
            &path,
        )?;

        Ok(Self {
            path,
            data,
            version,
            container_flags,
            chunk_count,
            block_count,
            method_count,
            method_length,
            block_size,
            directory_size,
            partition_count,
            block_start,
            methods_start,
            methods_end,
            meta_start,
            methods,
            chunk_ids: parsed.chunk_ids,
            chunks: parsed.chunks,
            blocks,
            metas: parsed.metas,
            memory_blocks: parsed.memory_blocks,
            bootstrap_blocks: parsed.bootstrap_blocks,
        })
    }

    pub fn is_compressed(&self) -> bool {
        (self.container_flags & 1) != 0
    }

    pub fn ucas_path(&self) -> PathBuf {
        self.path.with_extension("ucas")
    }

    /// Read the raw (possibly compressed) bytes of a single compression block, reusing `out`.
    pub(crate) fn read_raw_block(
        &self,
        ucas: &mut File,
        index: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let blk = self.blocks[index];
        ucas.seek(SeekFrom::Start(blk.offset))?;
        let need = blk.compressed_size as usize;
        out.resize(need, 0);
        ucas.read_exact(out)
            .with_context(|| format!("Truncated .ucas reading block {index}"))?;
        Ok(())
    }

    /// Decompress a raw block read by [`Self::read_raw_block`] into `out`.
    pub(crate) fn decompress_raw_block(
        &self,
        index: usize,
        raw: &[u8],
        out: &mut Vec<u8>,
        oodle: Option<&OodleDecoder>,
        zlib: Option<&mut Decompress>,
    ) -> Result<()> {
        let blk = self.blocks[index];
        let expected = blk.uncompressed_size as usize;
        if blk.method_index == 0 {
            if raw.len() != expected {
                bail!("Uncompressed block {index} length mismatch");
            }
            out.clear();
            out.extend_from_slice(raw);
            return Ok(());
        }

        let method = self
            .methods
            .get((blk.method_index - 1) as usize)
            .map_or("", String::as_str);
        match method {
            "Zlib" => {
                out.clear();
                out.reserve(expected);
                let mut owned_dec;
                let dec = if let Some(d) = zlib {
                    d.reset(true);
                    d
                } else {
                    owned_dec = Decompress::new(true);
                    &mut owned_dec
                };
                let status = dec
                    .decompress_vec(raw, out, FlushDecompress::Finish)
                    .with_context(|| format!("Failed to decompress Zlib block {index}"))?;
                if !matches!(status, Status::StreamEnd) || out.len() != expected {
                    bail!(
                        "Zlib block {index} length mismatch (status={status:?}, got {}, expected {expected})",
                        out.len()
                    );
                }
                Ok(())
            }
            "Oodle" => {
                let decoder = oodle.copied().unwrap_or_default();
                let decoded = decoder.decompress(raw, expected)?;
                out.clear();
                out.extend_from_slice(&decoded);
                Ok(())
            }
            other => bail!("Unsupported IoStore compression method '{other}' on block {index}"),
        }
    }

    /// Read and decompress a single compression block from an open `.ucas` handle.
    pub fn read_block(
        &self,
        ucas: &mut File,
        index: usize,
        oodle: Option<&OodleDecoder>,
    ) -> Result<Vec<u8>> {
        let blk = self.blocks[index];
        let mut raw = Vec::with_capacity(blk.compressed_size as usize);
        self.read_raw_block(ucas, index, &mut raw)?;
        if blk.method_index == 0 {
            if raw.len() != blk.uncompressed_size as usize {
                bail!("Uncompressed block {index} length mismatch");
            }
            return Ok(raw);
        }
        let mut out = Vec::with_capacity(blk.uncompressed_size as usize);
        self.decompress_raw_block(index, &raw, &mut out, oodle, None)?;
        Ok(out)
    }

    /// Read the full decompressed bytes of chunk `chunk_index` from `.ucas`.
    pub fn read_chunk(
        &self,
        ucas: &mut File,
        chunk_index: usize,
        oodle: Option<&OodleDecoder>,
    ) -> Result<Vec<u8>> {
        let info = self.chunks[chunk_index];
        if info.length == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(info.length as usize);
        let skip_first = (info.offset % self.block_size) as usize;
        for b in info.first_block..info.end_block {
            let raw = self.read_block(ucas, b, oodle)?;
            let slice = if b == info.first_block {
                &raw[skip_first..]
            } else {
                &raw[..]
            };
            let need = (info.length as usize).saturating_sub(out.len());
            out.extend_from_slice(&slice[..need.min(slice.len())]);
        }
        Ok(out)
    }

    /// Parse the UE5 `IoStore` `DirectoryIndex` buffer directly (replaces `retoc list`).
    /// Returns `(mount_point, Vec<DirectoryEntry>)`.
    pub fn parse_directory_index(&self) -> Result<(String, Vec<DirectoryEntry>)> {
        if self.directory_size == 0 {
            return Ok((String::new(), Vec::new()));
        }
        let dir_bytes = &self.data[self.methods_end..self.meta_start];
        let mut cur = 0usize;

        let mount_point = read_fstring(dir_bytes, &mut cur)?;
        let dir_count = read_u32(dir_bytes, &mut cur)? as usize;
        let mut dirs = Vec::with_capacity(dir_count);
        for _ in 0..dir_count {
            let name_idx = read_u32(dir_bytes, &mut cur)?;
            let first_child = read_u32(dir_bytes, &mut cur)?;
            let next_sibling = read_u32(dir_bytes, &mut cur)?;
            let first_file = read_u32(dir_bytes, &mut cur)?;
            dirs.push((name_idx, first_child, next_sibling, first_file));
        }

        let file_count = read_u32(dir_bytes, &mut cur)? as usize;
        let mut files = Vec::with_capacity(file_count);
        for _ in 0..file_count {
            let name_idx = read_u32(dir_bytes, &mut cur)?;
            let next_file = read_u32(dir_bytes, &mut cur)?;
            let user_data = read_u32(dir_bytes, &mut cur)?;
            files.push((name_idx, next_file, user_data));
        }

        let str_count = read_u32(dir_bytes, &mut cur)? as usize;
        let mut strings = Vec::with_capacity(str_count);
        for _ in 0..str_count {
            strings.push(read_fstring(dir_bytes, &mut cur)?);
        }

        let mut entries = Vec::with_capacity(file_count);
        if !dirs.is_empty() {
            let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
            while let Some((dir_idx, prefix)) = stack.pop() {
                if dir_idx >= dirs.len() {
                    continue;
                }
                let (name_idx, first_child, next_sibling, first_file) = dirs[dir_idx];
                if next_sibling != u32::MAX && (next_sibling as usize) < dirs.len() {
                    // Sibling shares parent prefix
                    let parent_prefix = prefix.clone();
                    stack.push((next_sibling as usize, parent_prefix));
                }
                let seg = if name_idx != u32::MAX && (name_idx as usize) < strings.len() {
                    strings[name_idx as usize].as_str()
                } else {
                    ""
                };
                let cur_prefix = match (prefix.is_empty(), seg.is_empty()) {
                    (true, true) => String::new(),
                    (true, false) => seg.to_string(),
                    (false, true) => prefix,
                    (false, false) => format!("{prefix}/{seg}"),
                };

                let mut fi = first_file;
                let mut guard = 0usize;
                while fi != u32::MAX && (fi as usize) < files.len() && guard <= files.len() {
                    guard += 1;
                    let (f_name_idx, next_f, chunk_idx) = files[fi as usize];
                    let fname = strings.get(f_name_idx as usize).map_or("", String::as_str);
                    let full = if cur_prefix.is_empty() {
                        format!("{mount_point}{fname}")
                    } else {
                        format!("{mount_point}{cur_prefix}/{fname}")
                    };
                    let normalized = normalize_mounted_path(&full);
                    if (chunk_idx as usize) < self.chunk_ids.len() {
                        entries.push(DirectoryEntry {
                            path: normalized,
                            chunk_index: chunk_idx,
                            chunk_id: self.chunk_ids[chunk_idx as usize],
                        });
                    }
                    fi = next_f;
                }

                if first_child != u32::MAX && (first_child as usize) < dirs.len() {
                    stack.push((first_child as usize, cur_prefix));
                }
            }
        }

        entries.sort_by(|a, b| a.path.cmp(&b.path));
        Ok((mount_point, entries))
    }

    pub fn path_to_chunk_map(&self) -> Result<BTreeMap<String, usize>> {
        let (_, entries) = self.parse_directory_index()?;
        let mut map = BTreeMap::new();
        for e in entries {
            map.insert(e.path, e.chunk_index as usize);
        }
        Ok(map)
    }
}

struct ParsedChunks {
    chunk_ids: Vec<ChunkId>,
    chunks: Vec<ChunkOffsetLength>,
    metas: Vec<ChunkMeta>,
    memory_blocks: HashSet<usize>,
    bootstrap_blocks: HashSet<usize>,
}

fn parse_compression_blocks(
    data: &[u8],
    block_start: usize,
    block_count: usize,
    block_size: u64,
    method_count: usize,
    path: &Path,
) -> Result<Vec<CompressionBlock>> {
    let mut blocks = Vec::with_capacity(block_count);
    for i in 0..block_count {
        let entry = &data[block_start + i * 12..block_start + (i + 1) * 12];
        let blk = CompressionBlock::decode(entry);
        if u64::from(blk.uncompressed_size) > block_size
            || blk.method_index as usize > method_count
            || (blk.method_index == 0 && blk.compressed_size != blk.uncompressed_size)
        {
            bail!("Invalid compression block {i} in {}", path.display());
        }
        blocks.push(blk);
    }
    Ok(blocks)
}

fn parse_chunk_tables(
    data: &[u8],
    header_size: usize,
    meta_start: usize,
    chunk_count: usize,
    block_count: usize,
    block_size: u64,
    path: &Path,
) -> Result<ParsedChunks> {
    let mut chunk_ids = Vec::with_capacity(chunk_count);
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut metas = Vec::with_capacity(chunk_count);
    let mut memory_blocks = HashSet::new();
    let mut bootstrap_blocks = HashSet::new();

    let offsets_start = header_size + chunk_count * 12;
    for i in 0..chunk_count {
        let mut raw_id = [0u8; 12];
        raw_id.copy_from_slice(&data[header_size + i * 12..header_size + (i + 1) * 12]);
        let cid = ChunkId { raw: raw_id };

        let oe = &data[offsets_start + i * 10..offsets_start + (i + 1) * 10];
        let mut off_be = [0u8; 8];
        off_be[3..8].copy_from_slice(&oe[0..5]);
        let offset = u64::from_be_bytes(off_be);
        let mut len_be = [0u8; 8];
        len_be[3..8].copy_from_slice(&oe[5..10]);
        let length = u64::from_be_bytes(len_be);

        let first = (offset / block_size) as usize;
        let end = if length == 0 {
            first
        } else {
            (offset + length).div_ceil(block_size) as usize
        };
        if length > 0 && (first >= end || end > block_count) {
            bail!(
                "Invalid chunk {i} block range [{first}..{end}) in {}",
                path.display()
            );
        }

        let me = &data[meta_start + i * 24..meta_start + (i + 1) * 24];
        let mut chunk_hash = [0u8; 20];
        chunk_hash.copy_from_slice(&me[0..20]);
        let meta = ChunkMeta {
            chunk_hash,
            flags: me[20],
            padding: [me[21], me[22], me[23]],
        };

        if cid.is_bootstrap() {
            for b in first..end {
                bootstrap_blocks.insert(b);
            }
        }
        if meta.is_memory_mapped() {
            for b in first..end {
                memory_blocks.insert(b);
            }
        }

        chunk_ids.push(cid);
        chunks.push(ChunkOffsetLength {
            offset,
            length,
            first_block: first,
            end_block: end,
        });
        metas.push(meta);
    }

    Ok(ParsedChunks {
        chunk_ids,
        chunks,
        metas,
        memory_blocks,
        bootstrap_blocks,
    })
}

fn normalize_mounted_path(raw: &str) -> String {
    let mut s = raw.replace('\\', "/");
    while let Some(rest) = s.strip_prefix("../") {
        s = rest.to_string();
    }
    while let Some(rest) = s.strip_prefix('/') {
        s = rest.to_string();
    }
    s
}

fn read_u32(buf: &[u8], cur: &mut usize) -> Result<u32> {
    if *cur + 4 > buf.len() {
        bail!("Unexpected EOF reading u32 in IoStore DirectoryIndex");
    }
    let v = LittleEndian::read_u32(&buf[*cur..*cur + 4]);
    *cur += 4;
    Ok(v)
}

fn read_i32(buf: &[u8], cur: &mut usize) -> Result<i32> {
    if *cur + 4 > buf.len() {
        bail!("Unexpected EOF reading i32 in IoStore DirectoryIndex");
    }
    let v = LittleEndian::read_i32(&buf[*cur..*cur + 4]);
    *cur += 4;
    Ok(v)
}

fn read_fstring(buf: &[u8], cur: &mut usize) -> Result<String> {
    let len = read_i32(buf, cur)?;
    if len == 0 {
        return Ok(String::new());
    }
    if len > 0 {
        let n = len as usize;
        if *cur + n > buf.len() {
            bail!("Unexpected EOF reading UTF-8 FString (len={n})");
        }
        let slice = &buf[*cur..*cur + n];
        *cur += n;
        let trimmed = slice.strip_suffix(&[0]).unwrap_or(slice);
        Ok(String::from_utf8_lossy(trimmed).into_owned())
    } else {
        let n_units = (-len) as usize;
        let n_bytes = n_units * 2;
        if *cur + n_bytes > buf.len() {
            bail!("Unexpected EOF reading UTF-16 FString (units={n_units})");
        }
        let mut units = Vec::with_capacity(n_units);
        for i in 0..n_units {
            units.push(LittleEndian::read_u16(&buf[*cur + i * 2..*cur + i * 2 + 2]));
        }
        *cur += n_bytes;
        if units.last() == Some(&0) {
            units.pop();
        }
        Ok(String::from_utf16_lossy(&units))
    }
}
