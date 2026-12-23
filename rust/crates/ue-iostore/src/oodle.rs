use anyhow::{Context, Result, bail};
use libloading::Library;
use std::ffi::c_void;
use std::path::Path;

type OodleDecompressFn = unsafe extern "C" fn(
    comp_buf: *const u8,
    comp_buf_size: isize,
    raw_buf: *mut u8,
    raw_len: isize,
    fuzz_safe: i32,
    check_crc: i32,
    verbosity: i32,
    dec_buf_base: *mut c_void,
    dec_buf_size: isize,
    fp_callback: *mut c_void,
    callback_user_data: *mut c_void,
    decoder_memory: *mut c_void,
    decoder_memory_size: isize,
    thread_phase: i32,
) -> isize;

/// Dynamic FFI wrapper around `bin/retoc/oo2core_9_win64.dll` for decompressing
/// Oodle-compressed stock ACR `.ucas` blocks directly inside Rust.
pub struct OodleDecoder {
    _lib: Library,
    decompress_fn: OodleDecompressFn,
}

#[expect(
    unsafe_code,
    reason = "OodleLZ_Decompress is stateless across threads when threadPhase=0"
)]
// SAFETY: `OodleDecoder` holds an immutable DLL handle and invokes `OodleLZ_Decompress` with
// `threadPhase = 0` and caller-owned buffers only.
unsafe impl Send for OodleDecoder {}
#[expect(
    unsafe_code,
    reason = "OodleLZ_Decompress is stateless across threads when threadPhase=0"
)]
// SAFETY: Concurrent calls pass disjoint caller-owned input/output slices and no shared mutable state.
unsafe impl Sync for OodleDecoder {}

impl OodleDecoder {
    pub fn load(dll_path: &Path) -> Result<Self> {
        #[expect(
            unsafe_code,
            reason = "Dynamic FFI loading of oo2core_9_win64.dll via libloading"
        )]
        // SAFETY: Loading a native DLL and resolving `OodleLZ_Decompress` matches the documented
        // Oodle C ABI; `_lib` keeps the DLL mapped for the lifetime of `self.decompress_fn`.
        unsafe {
            let lib = Library::new(dll_path)
                .with_context(|| format!("Failed to load Oodle DLL {}", dll_path.display()))?;
            let sym = lib
                .get::<OodleDecompressFn>(b"OodleLZ_Decompress\0")
                .context("Missing OodleLZ_Decompress export in Oodle DLL")?;
            let decompress_fn = *sym;
            Ok(Self {
                _lib: lib,
                decompress_fn,
            })
        }
    }

    pub fn decompress(&self, compressed: &[u8], uncompressed_len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; uncompressed_len];
        #[expect(unsafe_code, reason = "C ABI call into OodleLZ_Decompress")]
        // SAFETY: `compressed` and `out` are valid contiguous byte slices matching their passed
        // lengths, and `fuzzSafe = 1` guards against malformed compressed streams.
        let written = unsafe {
            (self.decompress_fn)(
                compressed.as_ptr(),
                compressed.len() as isize,
                out.as_mut_ptr(),
                uncompressed_len as isize,
                1, // fuzzSafe = yes
                0, // checkCRC = no
                0, // verbosity = none
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0, // threadPhase = unthreaded
            )
        };
        if written < 0 || written as usize != uncompressed_len {
            bail!("OodleLZ_Decompress failed (returned {written}, expected {uncompressed_len})");
        }
        Ok(out)
    }
}
