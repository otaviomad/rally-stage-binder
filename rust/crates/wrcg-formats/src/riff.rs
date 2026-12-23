use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};

/// Parsed KT Engine RIFF chunk (used by `.PRM`, `.P3D`, `.PAN`).
#[derive(Debug, Clone)]
pub struct RiffChunk {
    pub id: [u8; 4],
    pub form: Option<[u8; 4]>,
    /// Offset of the chunk payload (8 bytes after chunk header start).
    pub payload_offset: usize,
    pub size: usize,
    pub children: Vec<RiffChunk>,
}

impl RiffChunk {
    pub fn id_str(&self) -> &str {
        std::str::from_utf8(&self.id).unwrap_or("????")
    }

    pub fn form_str(&self) -> Option<&str> {
        self.form.as_ref().and_then(|f| std::str::from_utf8(f).ok())
    }

    pub fn payload<'a>(&self, raw: &'a [u8]) -> &'a [u8] {
        let end = (self.payload_offset + self.size).min(raw.len());
        &raw[self.payload_offset..end]
    }
}

/// Parse a top-level RIFF container, returning `(form_type, child_chunks)`.
pub fn parse_riff_container(raw: &[u8]) -> Result<([u8; 4], Vec<RiffChunk>)> {
    if raw.len() < 12 || &raw[0..4] != b"RIFF" {
        bail!("Not a RIFF container (expected 'RIFF' magic)");
    }
    let riff_size = LittleEndian::read_u32(&raw[4..8]) as usize;
    let mut form = [0u8; 4];
    form.copy_from_slice(&raw[8..12]);
    let limit = (8 + riff_size).min(raw.len());
    let children = parse_chunk_list(raw, 12, limit)?;
    Ok((form, children))
}

fn parse_chunk_list(raw: &[u8], mut pos: usize, limit: usize) -> Result<Vec<RiffChunk>> {
    let mut out = Vec::new();
    while pos + 8 <= limit {
        let mut id = [0u8; 4];
        id.copy_from_slice(&raw[pos..pos + 4]);
        let size = LittleEndian::read_u32(&raw[pos + 4..pos + 8]) as usize;
        let payload_offset = pos + 8;
        if payload_offset + size > raw.len() {
            break;
        }
        let (form, children) = if &id == b"LIST" && size >= 4 {
            let mut f = [0u8; 4];
            f.copy_from_slice(&raw[payload_offset..payload_offset + 4]);
            let kids = parse_chunk_list(raw, payload_offset + 4, payload_offset + size)?;
            (Some(f), kids)
        } else {
            (None, Vec::new())
        };
        out.push(RiffChunk {
            id,
            form,
            payload_offset,
            size,
            children,
        });
        // Word-aligned advance
        pos = payload_offset + size + (size & 1);
    }
    Ok(out)
}

/// Port of `_internal/wr_skinned.py:sections`:
/// Splits a multi-section `.PRM` `LIST/MeLi` chunk containing sequential `(Mesh, LdLi)` pairs
/// into standalone valid single-pair RIFF PRM buffers with patched RIFF lengths.
pub fn split_meli_sections(raw: &[u8]) -> Result<Vec<Vec<u8>>> {
    let (form, top) = parse_riff_container(raw)?;
    let Some(meli) = top
        .iter()
        .find(|c| &c.id == b"LIST" && c.form.as_ref() == Some(b"MeLi"))
    else {
        return Ok(vec![raw.to_vec()]);
    };

    // Collect (Mesh, LdLi) pairs inside MeLi
    let mut pairs = Vec::new();
    let kids = &meli.children;
    let mut i = 0;
    while i < kids.len() {
        if kids[i].id_str() == "Mesh" {
            let mesh_start = kids[i].payload_offset - 8;
            let mut end = kids[i].payload_offset + kids[i].size + (kids[i].size & 1);
            if i + 1 < kids.len() && kids[i + 1].id_str() == "LdLi" {
                end = kids[i + 1].payload_offset + kids[i + 1].size + (kids[i + 1].size & 1);
                i += 2;
            } else {
                i += 1;
            }
            pairs.push(&raw[mesh_start..end.min(raw.len())]);
        } else {
            i += 1;
        }
    }
    if pairs.len() <= 1 {
        return Ok(vec![raw.to_vec()]);
    }

    let meli_header_start = meli.payload_offset - 8;
    let meli_end = (meli.payload_offset + meli.size + (meli.size & 1)).min(raw.len());
    let prefix = &raw[12..meli_header_start];
    let suffix = &raw[meli_end..];

    let mut results = Vec::with_capacity(pairs.len());
    for pair_bytes in pairs {
        let mut buf = Vec::with_capacity(12 + prefix.len() + 12 + pair_bytes.len() + suffix.len());
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&0u32.to_le_bytes()); // patched below
        buf.extend_from_slice(&form);
        buf.extend_from_slice(prefix);

        // Rebuild LIST/MeLi header for this single pair
        buf.extend_from_slice(b"LIST");
        let meli_len = (4 + pair_bytes.len()) as u32;
        buf.extend_from_slice(&meli_len.to_le_bytes());
        buf.extend_from_slice(b"MeLi");
        buf.extend_from_slice(pair_bytes);
        if buf.len() % 2 == 1 {
            buf.push(0);
        }
        buf.extend_from_slice(suffix);

        let total_riff_size = (buf.len() - 8) as u32;
        LittleEndian::write_u32(&mut buf[4..8], total_riff_size);
        results.push(buf);
    }
    Ok(results)
}

/// Strip up to 8 trailing `0x00` padding bytes from an `RMat` chunk payload
/// (matching `_internal/wr_skinned.py:patch_rmat`).
pub fn trim_rmat_zero_padding(rmat_bytes: &[u8], parsed_end: usize) -> Result<&[u8]> {
    if parsed_end > rmat_bytes.len() {
        bail!(
            "RMat parsed_end {parsed_end} exceeds chunk len {}",
            rmat_bytes.len()
        );
    }
    let rem = &rmat_bytes[parsed_end..];
    if rem.len() <= 8 && rem.iter().all(|&b| b == 0) {
        Ok(&rmat_bytes[..parsed_end])
    } else {
        bail!(
            "RMat chunk has {} unexpected trailing non-zero bytes",
            rem.len()
        );
    }
}
