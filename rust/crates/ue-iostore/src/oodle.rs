use anyhow::{Result, bail};
use oozextract::Extractor;
use std::cell::RefCell;

thread_local! {
    static THREAD_EXTRACTOR: RefCell<Extractor> = RefCell::new(Extractor::new());
}

/// Pure-Rust Oodle decompressor (`oozextract`, MIT) supporting Kraken, Mermaid,
/// Selkie, Leviathan, LZNA, and Bitknit `.ucas` compression blocks with zero
/// external DLLs and zero `unsafe` code.
#[derive(Debug, Default, Clone, Copy)]
pub struct OodleDecoder;

impl OodleDecoder {
    pub const fn new() -> Self {
        Self
    }

    pub fn decompress(&self, compressed: &[u8], uncompressed_len: usize) -> Result<Vec<u8>> {
        if uncompressed_len == 0 {
            return Ok(Vec::new());
        }
        if compressed.is_empty() {
            bail!(
                "Oodle compressed input is empty (expected {uncompressed_len} uncompressed bytes)"
            );
        }
        let mut out = vec![0u8; uncompressed_len];
        let res = THREAD_EXTRACTOR.with(|cell| {
            let mut extractor = cell.borrow_mut();
            let result = extractor.read_from_slice(compressed, &mut out);
            if result.is_err() {
                // Reset scratch state if a malformed stream failed mid-block.
                *extractor = Extractor::new();
            }
            result
        });
        let written = res.map_err(|e| {
            anyhow::anyhow!(
                "Pure-Rust Oodle decompression failed (expected {uncompressed_len} bytes): {e}"
            )
        })?;
        if written != uncompressed_len {
            bail!(
                "Oodle decompression length mismatch (returned {written}, expected {uncompressed_len})"
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toc::IoStoreToc;
    use std::fs::File;
    use std::path::Path;

    #[test]
    fn decompress_synthetic_oodle_kraken_streams_and_rejects_corrupt() {
        let decoder = OodleDecoder::new();

        // 1) Empty payload -> empty output
        assert_eq!(decoder.decompress(&[], 0).unwrap(), Vec::<u8>::new());

        // 2) Oodle Kraken uncompressed block header: [0x4C, 0x06] (uncompressed=1, Kraken=6)
        let payload = b"Stage Studio pure-Rust Oodle Kraken verification payload 0123456789";
        let mut raw_stream = Vec::with_capacity(2 + payload.len());
        raw_stream.extend_from_slice(&[0x4C, 0x06]);
        raw_stream.extend_from_slice(payload);
        let decoded = decoder.decompress(&raw_stream, payload.len()).unwrap();
        assert_eq!(decoded, payload);

        // 3) Oodle Kraken compressed Memset quantum:
        //    Block header [0x8C, 0x06] (restart=1, uncompressed=0, Kraken=6)
        //    Large quantum header: 24-bit BE v = (1 << 18) | 0x3FFFF = 0x07_FFFF -> Memset(0x5A)
        let memset_len = 4096usize;
        let memset_stream = [0x8C_u8, 0x06, 0x07, 0xFF, 0xFF, 0x5A];
        let memset_out = decoder.decompress(&memset_stream, memset_len).unwrap();
        assert_eq!(memset_out.len(), memset_len);
        assert!(memset_out.iter().all(|&b| b == 0x5A));

        // 4) Malformed / truncated input must return an error without poisoning later calls.
        assert!(decoder.decompress(&[], 16).is_err());
        assert!(decoder.decompress(&[0xFF, 0xFF, 0x00], 64).is_err());

        // Subsequent valid decompression on the same thread still succeeds cleanly.
        let decoded_after_err = decoder.decompress(&raw_stream, payload.len()).unwrap();
        assert_eq!(decoded_after_err, payload);
    }

    #[test]
    fn oracle_decompress_stock_acr_oodle_blocks() {
        let toc_path = Path::new(
            r"D:\SteamLibrary\steamapps\common\Assetto Corsa Rally\acr\Content\Paks\pakchunk0-Windows.utoc",
        );
        if !toc_path.is_file() {
            return;
        }

        let toc = IoStoreToc::open(toc_path).unwrap();
        let oodle_method_idx = toc
            .methods
            .iter()
            .position(|m| m == "Oodle")
            .map(|i| (i + 1) as u8);
        let Some(oodle_method_idx) = oodle_method_idx else {
            return;
        };

        let mut ucas = File::open(toc.ucas_path()).unwrap();
        let decoder = OodleDecoder::new();

        // Find real compressed Oodle blocks (compressed_size < uncompressed_size) and decode them.
        let oodle_blocks: Vec<usize> = toc
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.method_index == oodle_method_idx
                    && b.compressed_size > 0
                    && b.compressed_size < b.uncompressed_size
            })
            .take(8)
            .map(|(i, _)| i)
            .collect();
        assert!(
            !oodle_blocks.is_empty(),
            "Expected Oodle-compressed blocks in pakchunk0-Windows.utoc"
        );

        for idx in oodle_blocks {
            let expected_len = toc.blocks[idx].uncompressed_size as usize;
            let via_explicit = toc.read_block(&mut ucas, idx, Some(&decoder)).unwrap();
            let via_default = toc.read_block(&mut ucas, idx, None).unwrap();
            assert_eq!(via_explicit.len(), expected_len);
            assert_eq!(via_explicit, via_default);
        }
    }
}
