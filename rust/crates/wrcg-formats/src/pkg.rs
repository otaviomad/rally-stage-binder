use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Length of the leading binary signature/preamble before the XOR-obfuscated `PPKG` header.
pub const PPKG_PREAMBLE_LEN: usize = 0x180;

const PPKG_HEADER_LEN: usize = 48;
const PPKG_KEY_LEN: usize = 32;
const PPKG_ENTRY_TAIL_LEN: usize = 88;

/// Resolve the 32-byte repeating XOR key for a `PPKG` archive from either the optional
/// `WRCG_PKG_KEY` environment variable (32 ASCII bytes) or by self-deriving it from the
/// 32 zero-padded bytes at `raw_hdr[16..48]`, validating the decrypted `PPKG` magic and version.
pub fn resolve_ppkg_xor_key(raw_hdr: &[u8; PPKG_HEADER_LEN]) -> Result<[u8; PPKG_KEY_LEN]> {
    let mut key = [0u8; PPKG_KEY_LEN];
    if let Ok(env_key) = std::env::var("WRCG_PKG_KEY") {
        let bytes = env_key.as_bytes();
        if bytes.len() != PPKG_KEY_LEN {
            bail!(
                "WRCG_PKG_KEY must be exactly {PPKG_KEY_LEN} bytes, got {}",
                bytes.len()
            );
        }
        key.copy_from_slice(bytes);
    } else {
        // Plaintext `hdr[16..48]` is 32 consecutive zero bytes in all WRCG v4 PPKG headers, so
        // `raw_hdr[16..32]` holds `key[16..32]` and `raw_hdr[32..48]` holds `key[0..16]`.
        key[0..16].copy_from_slice(&raw_hdr[32..48]);
        key[16..32].copy_from_slice(&raw_hdr[16..32]);
    }

    let mut dec = *raw_hdr;
    xor_in_place(&mut dec, 0, &key);
    if &dec[0..4] != b"PPKG" {
        bail!(
            "Invalid PPKG header magic after key resolution: {:02X?}",
            &dec[0..4]
        );
    }
    let version = LittleEndian::read_u32(&dec[4..8]);
    let toc_size = LittleEndian::read_u32(&dec[12..16]);
    if version != 4 || toc_size == 0 {
        bail!("Unsupported PPKG header (version={version}, toc_size={toc_size})");
    }
    Ok(key)
}

/// Decompress a single raw LZ4 block into `dst`.
///
/// Appends directly onto `dst` so dependent LZ4 frames can reference up to 64 KiB of
/// previously decoded output without copying a separate dictionary buffer.
pub fn decompress_lz4_block(src: &[u8], dst: &mut Vec<u8>) -> Result<()> {
    let mut ip = 0usize;
    while ip < src.len() {
        let token = src[ip];
        ip += 1;

        // Literal length
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if ip >= src.len() {
                    bail!("Truncated LZ4 literal length");
                }
                let extra = src[ip] as usize;
                ip += 1;
                lit_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }

        if ip + lit_len > src.len() {
            bail!(
                "Truncated LZ4 literals (need {lit_len}, have {})",
                src.len() - ip
            );
        }
        dst.extend_from_slice(&src[ip..ip + lit_len]);
        ip += lit_len;

        // End of block: the last sequence has no match part.
        if ip == src.len() {
            break;
        }

        if ip + 2 > src.len() {
            bail!("Truncated LZ4 match offset");
        }
        let offset = LittleEndian::read_u16(&src[ip..ip + 2]) as usize;
        ip += 2;
        if offset == 0 || offset > dst.len() {
            bail!(
                "Invalid LZ4 match offset {offset} (output len {})",
                dst.len()
            );
        }

        // Match length (minmatch = 4)
        let mut match_len = (token & 0x0F) as usize + 4;
        if (token & 0x0F) == 15 {
            loop {
                if ip >= src.len() {
                    bail!("Truncated LZ4 match length");
                }
                let extra = src[ip] as usize;
                ip += 1;
                match_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }

        // Byte-by-byte copy handles overlapping RLE matches (offset < match_len).
        let start = dst.len() - offset;
        dst.reserve(match_len);
        for i in 0..match_len {
            let b = dst[start + i];
            dst.push(b);
        }
    }
    Ok(())
}

/// Decompress an LZ4 Frame stream (`0x184D2204`, spec v1.6.1) in pure Rust.
pub fn decompress_lz4_frame(src: &[u8]) -> Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut out = Vec::new();

    while pos < src.len() {
        if pos + 4 > src.len() {
            bail!("Truncated LZ4 frame magic at offset {pos}");
        }
        let magic = LittleEndian::read_u32(&src[pos..pos + 4]);
        pos += 4;

        // Skippable frame (0x184D2A50..=0x184D2A5F)
        if (0x184D_2A50..=0x184D_2A5F).contains(&magic) {
            if pos + 4 > src.len() {
                bail!("Truncated LZ4 skippable frame size");
            }
            let skip = LittleEndian::read_u32(&src[pos..pos + 4]) as usize;
            pos += 4;
            if pos + skip > src.len() {
                bail!("Truncated LZ4 skippable frame payload");
            }
            pos += skip;
            continue;
        }

        if magic != 0x184D_2204 {
            bail!("Invalid LZ4 frame magic: 0x{magic:08X}");
        }

        if pos + 2 > src.len() {
            bail!("Truncated LZ4 frame descriptor");
        }
        let flg = src[pos];
        // Skip BD descriptor byte at `pos + 1`.
        pos += 2;

        let version = flg >> 6;
        if version != 1 {
            bail!("Unsupported LZ4 frame version {version}");
        }
        let has_block_checksum = (flg & 0x10) != 0;
        let has_content_size = (flg & 0x08) != 0;
        let has_content_checksum = (flg & 0x04) != 0;
        let has_dict_id = (flg & 0x01) != 0;

        if has_content_size {
            if pos + 8 > src.len() {
                bail!("Truncated LZ4 frame content size");
            }
            let expected = LittleEndian::read_u64(&src[pos..pos + 8]);
            if let Ok(cap) = usize::try_from(expected) {
                out.reserve(cap.min(64 * 1024 * 1024));
            }
            pos += 8;
        }
        if has_dict_id {
            if pos + 4 > src.len() {
                bail!("Truncated LZ4 frame dict id");
            }
            pos += 4;
        }
        // Header checksum (1 byte)
        if pos >= src.len() {
            bail!("Truncated LZ4 frame header checksum");
        }
        pos += 1;

        // Data blocks
        loop {
            if pos + 4 > src.len() {
                bail!("Truncated LZ4 block size header");
            }
            let block_hdr = LittleEndian::read_u32(&src[pos..pos + 4]);
            pos += 4;
            if block_hdr == 0 {
                break; // EndMark
            }
            let is_uncompressed = (block_hdr & 0x8000_0000) != 0;
            let block_size = (block_hdr & 0x7FFF_FFFF) as usize;
            if pos + block_size > src.len() {
                bail!(
                    "Truncated LZ4 block data (need {block_size}, have {})",
                    src.len() - pos
                );
            }
            let block_data = &src[pos..pos + block_size];
            pos += block_size;
            if has_block_checksum {
                if pos + 4 > src.len() {
                    bail!("Truncated LZ4 block checksum");
                }
                pos += 4;
            }
            if is_uncompressed {
                out.extend_from_slice(block_data);
            } else {
                decompress_lz4_block(block_data, &mut out)?;
            }
        }

        if has_content_checksum {
            if pos + 4 > src.len() {
                bail!("Truncated LZ4 content checksum");
            }
            pos += 4;
        }
    }

    Ok(out)
}

/// Metadata for a single file entry stored inside a KT Engine `PPKG` archive.
#[derive(Debug, Clone)]
pub struct PkgEntry {
    /// Virtual path as stored in the archive (e.g. `COMMON\SCRIPTS\INPUTACTIONS.LUA`).
    pub path: String,
    pub hash: u32,
    /// Absolute byte offset in the `.PKG` file pointing to the `PKGB` payload marker.
    pub offset: u64,
    pub filetime: u64,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    /// Compression type (`0` = Stored, `2` = LZ4 Frame).
    pub compression: u32,
}

/// Reader for a single Kylotonn KT Engine `PPKG` archive (`CHUNK_*_PART*.PKG` / `CHUNK_*.PKG`).
#[derive(Debug, Clone)]
pub struct PkgArchive {
    pub archive_path: PathBuf,
    pub version: u32,
    entries: Vec<PkgEntry>,
    index: HashMap<String, usize>,
}

impl PkgArchive {
    /// Open a `.PKG` archive and parse its XOR-obfuscated `PPKG` header and Table of Contents.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let archive_path = path.as_ref().to_path_buf();
        let mut file = File::open(&archive_path)
            .with_context(|| format!("Failed to open PKG archive {}", archive_path.display()))?;

        file.seek(SeekFrom::Start(PPKG_PREAMBLE_LEN as u64))
            .with_context(|| format!("PKG archive too short: {}", archive_path.display()))?;

        let mut hdr = [0u8; PPKG_HEADER_LEN];
        file.read_exact(&mut hdr)
            .with_context(|| format!("Truncated PPKG header in {}", archive_path.display()))?;
        let xor_key = resolve_ppkg_xor_key(&hdr)
            .with_context(|| format!("Invalid PPKG header in {}", archive_path.display()))?;
        xor_in_place(&mut hdr, 0, &xor_key);

        let version = LittleEndian::read_u32(&hdr[4..8]);
        let file_count = LittleEndian::read_u32(&hdr[8..12]) as usize;
        let toc_size = LittleEndian::read_u32(&hdr[12..16]) as usize;

        let mut toc = vec![0u8; toc_size];
        file.read_exact(&mut toc)
            .with_context(|| format!("Truncated PPKG TOC in {}", archive_path.display()))?;
        xor_in_place(&mut toc, PPKG_HEADER_LEN, &xor_key);

        let mut entries = Vec::with_capacity(file_count);
        let mut index = HashMap::with_capacity(file_count);
        let mut pos = 0usize;

        for i in 0..file_count {
            if pos + 4 > toc.len() {
                bail!("Truncated PPKG TOC at entry {i} (name_len)");
            }
            let name_len = LittleEndian::read_u32(&toc[pos..pos + 4]) as usize;
            pos += 4;
            if pos + name_len + PPKG_ENTRY_TAIL_LEN > toc.len() {
                bail!("Truncated PPKG TOC at entry {i} (name/metadata)");
            }
            let raw_name = String::from_utf8_lossy(&toc[pos..pos + name_len]).into_owned();
            pos += name_len;

            let tail = &toc[pos..pos + PPKG_ENTRY_TAIL_LEN];
            pos += PPKG_ENTRY_TAIL_LEN;

            let hash = LittleEndian::read_u32(&tail[0..4]);
            let offset = LittleEndian::read_u64(&tail[4..12]);
            let filetime = LittleEndian::read_u64(&tail[12..20]);
            let compressed_size = LittleEndian::read_u64(&tail[20..28]);
            let uncompressed_size = LittleEndian::read_u64(&tail[28..36]);
            let compression = LittleEndian::read_u32(&tail[36..40]);

            let norm = normalize_virtual_path(&raw_name);
            index.insert(norm, entries.len());
            entries.push(PkgEntry {
                path: raw_name,
                hash,
                offset,
                filetime,
                compressed_size,
                uncompressed_size,
                compression,
            });
        }

        Ok(Self {
            archive_path,
            version,
            entries,
            index,
        })
    }

    pub fn entries(&self) -> &[PkgEntry] {
        &self.entries
    }

    pub fn find(&self, virtual_path: &str) -> Option<&PkgEntry> {
        let key = normalize_virtual_path(virtual_path);
        self.index.get(&key).map(|&idx| &self.entries[idx])
    }

    /// Extract the decompressed bytes for a specific [`PkgEntry`].
    pub fn extract_entry(&self, entry: &PkgEntry) -> Result<Vec<u8>> {
        let mut file = File::open(&self.archive_path)
            .with_context(|| format!("Failed to open {}", self.archive_path.display()))?;
        file.seek(SeekFrom::Start(entry.offset))?;

        let mut marker = [0u8; 4];
        file.read_exact(&mut marker)?;
        if &marker != b"PKGB" {
            bail!(
                "Expected PKGB marker at offset {} for '{}' in {}, found {:02X?}",
                entry.offset,
                entry.path,
                self.archive_path.display(),
                marker
            );
        }

        let comp_len = usize::try_from(entry.compressed_size)
            .map_err(|_| anyhow::anyhow!("Entry compressed_size overflows usize"))?;
        let mut payload = vec![0u8; comp_len];
        file.read_exact(&mut payload).with_context(|| {
            format!(
                "Truncated payload for '{}' in {}",
                entry.path,
                self.archive_path.display()
            )
        })?;

        let out = match entry.compression {
            0 => payload,
            2 => decompress_lz4_frame(&payload).with_context(|| {
                format!(
                    "LZ4F decompression failed for '{}' in {}",
                    entry.path,
                    self.archive_path.display()
                )
            })?,
            other => bail!(
                "Unsupported PPKG compression method {other} for '{}'",
                entry.path
            ),
        };

        if out.len() as u64 != entry.uncompressed_size {
            bail!(
                "Size mismatch extracting '{}': expected {} bytes, got {}",
                entry.path,
                entry.uncompressed_size,
                out.len()
            );
        }
        Ok(out)
    }

    /// Extract a file by virtual path (case-insensitive, `/` or `\` separators).
    pub fn extract(&self, virtual_path: &str) -> Result<Vec<u8>> {
        let entry = self.find(virtual_path).ok_or_else(|| {
            anyhow::anyhow!(
                "Virtual path '{}' not found in {}",
                virtual_path,
                self.archive_path.display()
            )
        })?;
        self.extract_entry(entry)
    }
}

/// Multi-archive index over all `CHUNK_*/*.PKG` files under `<install>/WIN32/PKG`.
#[derive(Debug, Clone)]
pub struct PkgCollection {
    archives: Vec<PkgArchive>,
    index: HashMap<String, (usize, usize)>,
}

impl PkgCollection {
    pub fn open_dir(pkg_root: impl AsRef<Path>) -> Result<Self> {
        let root = pkg_root.as_ref();
        let mut pkg_paths = Vec::new();
        for chunk_dir in fs::read_dir(root)
            .with_context(|| format!("Failed to read PKG directory {}", root.display()))?
        {
            let chunk_path = chunk_dir?.path();
            if !chunk_path.is_dir() {
                continue;
            }
            for item in fs::read_dir(&chunk_path)? {
                let p = item?.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("pkg"))
                {
                    pkg_paths.push(p);
                }
            }
        }
        pkg_paths.sort();

        let mut archives = Vec::with_capacity(pkg_paths.len());
        let mut index = HashMap::new();
        for p in pkg_paths {
            let arc = PkgArchive::open(&p)?;
            let arc_idx = archives.len();
            for (entry_idx, entry) in arc.entries().iter().enumerate() {
                index.insert(normalize_virtual_path(&entry.path), (arc_idx, entry_idx));
            }
            archives.push(arc);
        }
        Ok(Self { archives, index })
    }

    pub fn archives(&self) -> &[PkgArchive] {
        &self.archives
    }

    /// Resolve a virtual path or `DATA:/...` URI against the indexed `.PKG` TOC entries.
    #[must_use]
    pub fn find_entry(&self, virtual_path: &str) -> Option<&PkgEntry> {
        let trimmed = virtual_path.trim();
        let norm = normalize_virtual_path(trimmed);
        if let Some(&(arc_idx, entry_idx)) = self.index.get(&norm) {
            return Some(&self.archives[arc_idx].entries()[entry_idx]);
        }
        // `DATA:/GRAPH/...` maps to `WIN32/GRAPH/...` (or `COMMON/...`) inside WRCG .PKG TOCs.
        if !norm.starts_with("WIN32/") && !norm.starts_with("COMMON/") {
            let win32 = format!("WIN32/{norm}");
            if let Some(&(arc_idx, entry_idx)) = self.index.get(&win32) {
                return Some(&self.archives[arc_idx].entries()[entry_idx]);
            }
            let common = format!("COMMON/{norm}");
            if let Some(&(arc_idx, entry_idx)) = self.index.get(&common) {
                return Some(&self.archives[arc_idx].entries()[entry_idx]);
            }
        }
        None
    }

    /// Return sorted normalized virtual paths matching `prefix` (case-insensitive, `/` or `\` separators).
    #[must_use]
    pub fn paths_with_prefix(&self, prefix: &str) -> Vec<String> {
        let norm_prefix = normalize_virtual_path(prefix);
        let mut out: Vec<String> = self
            .index
            .keys()
            .filter(|k| k.starts_with(&norm_prefix))
            .cloned()
            .collect();
        out.sort();
        out
    }

    pub fn extract(&self, virtual_path: &str) -> Result<Vec<u8>> {
        let trimmed = virtual_path.trim();
        let norm = normalize_virtual_path(trimmed);
        let loc = self.index.get(&norm).copied().or_else(|| {
            if !norm.starts_with("WIN32/") && !norm.starts_with("COMMON/") {
                self.index
                    .get(&format!("WIN32/{norm}"))
                    .or_else(|| self.index.get(&format!("COMMON/{norm}")))
                    .copied()
            } else {
                None
            }
        });
        let (arc_idx, entry_idx) = loc.ok_or_else(|| {
            anyhow::anyhow!("Virtual path '{virtual_path}' not found in PKG collection")
        })?;
        let arc = &self.archives[arc_idx];
        arc.extract_entry(&arc.entries()[entry_idx])
    }
}

fn xor_in_place(buf: &mut [u8], key_offset: usize, key: &[u8; PPKG_KEY_LEN]) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b ^= key[(i + key_offset) % PPKG_KEY_LEN];
    }
}

fn normalize_virtual_path(path: &str) -> String {
    let trimmed = path
        .trim()
        .strip_prefix("DATA:/")
        .or_else(|| path.trim().strip_prefix("data:/"))
        .unwrap_or(path.trim())
        .trim_start_matches(['/', '\\']);
    trimmed.replace('\\', "/").to_ascii_uppercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_block_literals_and_rle_match() {
        // Token: 4 literals ("ABCD"), match_len = 8 + 4 = 12, offset = 2 ("CD" repeated 6 times)
        let block = [
            0x48u8, b'A', b'B', b'C', b'D', // 4 literals, match_len_code = 8
            0x02, 0x00, // offset = 2
        ];
        let mut out = Vec::new();
        decompress_lz4_block(&block, &mut out).unwrap();
        assert_eq!(out, b"ABCDCDCDCDCDCDCD");
    }

    #[test]
    fn lz4_frame_uncompressed_and_compressed_blocks() {
        let mut frame = Vec::new();
        // Magic
        frame.extend_from_slice(&0x184D_2204u32.to_le_bytes());
        // FLG = 0x60 (ver 01, B.Indep=1), BD = 0x40 (64KB), HC = 0x00 (unchecked)
        frame.extend_from_slice(&[0x60, 0x40, 0x00]);
        // Block 1: uncompressed "Hello " (6 bytes, high bit set)
        frame.extend_from_slice(&(0x8000_0000u32 | 6).to_le_bytes());
        frame.extend_from_slice(b"Hello ");
        // Block 2: compressed "World!!!" -> 6 literals "World!" + match offset 1, len 2 (wait: minmatch=4)
        // Let's emit 6 literals "World!" then match offset 1, len 4 -> "World!!!!!"
        let blk = [0x60u8, b'W', b'o', b'r', b'l', b'd', b'!', 0x01, 0x00];
        frame.extend_from_slice(&(blk.len() as u32).to_le_bytes());
        frame.extend_from_slice(&blk);
        // EndMark
        frame.extend_from_slice(&0u32.to_le_bytes());

        let decoded = decompress_lz4_frame(&frame).unwrap();
        assert_eq!(decoded, b"Hello World!!!!!");
    }

    #[test]
    fn resolve_ppkg_xor_key_self_derives_and_rejects_corrupt_header() {
        let synthetic_key = *b"0123456789ABCDEFfedcba9876543210";
        let mut plain = [0u8; PPKG_HEADER_LEN];
        plain[0..4].copy_from_slice(b"PPKG");
        LittleEndian::write_u32(&mut plain[4..8], 4);
        LittleEndian::write_u32(&mut plain[8..12], 123);
        LittleEndian::write_u32(&mut plain[12..16], 4096);
        // Bytes 16..48 remain zero-padded as in all WRCG PPKG headers.

        let mut obf = plain;
        xor_in_place(&mut obf, 0, &synthetic_key);
        let derived = resolve_ppkg_xor_key(&obf).expect("self-derive key from synthetic header");
        assert_eq!(derived, synthetic_key);

        // Corrupt magic byte -> must reject cleanly
        let mut bad_magic = obf;
        bad_magic[0] ^= 0xFF;
        assert!(resolve_ppkg_xor_key(&bad_magic).is_err());

        // Unsupported version (version = 99) -> must reject cleanly
        let mut bad_ver = plain;
        LittleEndian::write_u32(&mut bad_ver[4..8], 99);
        xor_in_place(&mut bad_ver, 0, &synthetic_key);
        assert!(resolve_ppkg_xor_key(&bad_ver).is_err());
    }

    #[test]
    fn pkg_oracle_extract_byte_exact_from_chunk0() {
        let pkg_path = PathBuf::from(
            r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game\WIN32\PKG\CHUNK_0\CHUNK_0_PART0000.PKG",
        );
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..");
        let oracle_root = workspace_root.join("work").join("wrcg_fs");

        if !pkg_path.is_file() || !oracle_root.is_dir() {
            eprintln!("Skipping PKG oracle test (game install or work/wrcg_fs missing)");
            return;
        }

        let arc = PkgArchive::open(&pkg_path).unwrap();
        assert_eq!(arc.version, 4);
        assert!(arc.entries().len() > 3000);

        let oracle_files = [
            "COMMON/SCRIPTS/INPUTACTIONS.LUA",
            "COMMON/SCRIPTS/INPUTKEYBINDINGS.LUA",
            "COMMON/SCRIPTS/LOCALISATION.LUA",
            "COMMON/SETTINGS/DLC.LUA",
        ];

        let mut verified = 0usize;
        for rel in oracle_files {
            let oracle_path = oracle_root.join(rel);
            if !oracle_path.is_file() {
                continue;
            }
            let expected = fs::read(&oracle_path).unwrap();
            let actual = arc.extract(rel).unwrap();
            assert_eq!(
                actual, expected,
                "Byte-exact mismatch extracting {rel} from CHUNK_0_PART0000.PKG"
            );
            verified += 1;
        }
        assert!(
            verified >= 3,
            "Expected at least 3 oracle files to be verified, got {verified}"
        );
    }
}
