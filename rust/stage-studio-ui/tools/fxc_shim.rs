//! Minimal pure-Rust `fxc.exe` shim powered by Windows' built-in `d3dcompiler_47.dll`.
//! Allows building `gpui-fast-d3d11` on `x86_64-pc-windows-gnu` without installing Visual Studio
//! or the Windows SDK by invoking `D3DCompileFromFile` directly.

use std::env;
use std::ffi::{CString, OsStr, c_char, c_void};
use std::fs;
use std::io::{BufWriter, Write};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::ptr;
use std::slice;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
}

type D3DCompileFromFileFn = unsafe extern "system" fn(
    p_file_name: *const u16,
    p_defines: *const c_void,
    p_include: *const c_void,
    p_entrypoint: *const c_char,
    p_target: *const c_char,
    flags1: u32,
    flags2: u32,
    pp_code: *mut *mut c_void,
    pp_error_msgs: *mut *mut c_void,
) -> i32;

#[repr(C)]
struct ID3DBlobVtbl {
    _query_interface: *const c_void,
    _add_ref: *const c_void,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_buffer_pointer: unsafe extern "system" fn(*mut c_void) -> *const u8,
    get_buffer_size: unsafe extern "system" fn(*mut c_void) -> usize,
}

unsafe fn blob_bytes(blob: *mut c_void) -> Vec<u8> {
    if blob.is_null() {
        return Vec::new();
    }
    unsafe {
        let vtbl = *(blob as *const *const ID3DBlobVtbl);
        let ptr = ((*vtbl).get_buffer_pointer)(blob);
        let len = ((*vtbl).get_buffer_size)(blob);
        let out = if ptr.is_null() || len == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(ptr, len).to_vec()
        };
        ((*vtbl).release)(blob);
        out
    }
}

enum Output {
    Binary(PathBuf),
    Header(PathBuf),
}

impl Output {
    fn write(&self, variable: &str, bytes: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Binary(path) => fs::write(path, bytes),
            Self::Header(path) => {
                let mut out = BufWriter::new(fs::File::create(path)?);
                writeln!(out, "const BYTE {variable}[] = {{")?;
                for chunk in bytes.chunks(16) {
                    for byte in chunk {
                        write!(out, "{byte},")?;
                    }
                    writeln!(out)?;
                }
                writeln!(out, "}};")?;
                out.flush()
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let mut target = None;
    let mut entry = None;
    let mut output = None;
    let mut input = None;
    let mut variable = None;
    let mut flags1 = 0;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "/nologo" => {}
            "/T" => target = args.next(),
            "/E" => entry = args.next(),
            "/Fo" => output = args.next().map(|path| Output::Binary(path.into())),
            "/Fh" => output = args.next().map(|path| Output::Header(path.into())),
            "/Vn" => variable = args.next(),
            "/Zi" => flags1 |= 1,       // D3DCOMPILE_DEBUG
            "/Od" => flags1 |= 1 << 2,  // D3DCOMPILE_SKIP_OPTIMIZATION
            "/O3" => flags1 |= 1 << 15, // D3DCOMPILE_OPTIMIZATION_LEVEL3
            other if !other.starts_with('/') => input = Some(PathBuf::from(other)),
            _ => return Err(format!("Unsupported shader option {arg}").into()),
        }
    }

    let input = input.ok_or("Missing input HLSL file")?;
    let output = output.ok_or("Missing /Fo or /Fh output path")?;
    let entry_c = CString::new(entry.ok_or("Missing /E entry point")?)?;
    let target_c = CString::new(target.ok_or("Missing /T shader target")?)?;
    let input_w: Vec<u16> = OsStr::new(&input)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: The system compiler exports D3DCompileFromFile with the declared
    // ABI. All argument buffers live until it returns, and blob_bytes releases
    // each returned COM reference after copying its bytes.
    unsafe {
        let module = LoadLibraryA(c"d3dcompiler_47.dll".as_ptr());
        if module.is_null() {
            return Err("Failed to load d3dcompiler_47.dll".into());
        }
        let proc = GetProcAddress(module, c"D3DCompileFromFile".as_ptr());
        if proc.is_null() {
            return Err("D3DCompileFromFile not found in d3dcompiler_47.dll".into());
        }
        let compile: D3DCompileFromFileFn = std::mem::transmute(proc);
        let mut code_blob: *mut c_void = ptr::null_mut();
        let mut err_blob: *mut c_void = ptr::null_mut();
        let standard_include = 1usize as *const c_void;

        let hr = compile(
            input_w.as_ptr(),
            ptr::null(),
            standard_include,
            entry_c.as_ptr(),
            target_c.as_ptr(),
            flags1,
            0,
            &mut code_blob,
            &mut err_blob,
        );

        let err_bytes = blob_bytes(err_blob);
        if hr < 0 {
            let msg = String::from_utf8_lossy(&err_bytes);
            let _ = blob_bytes(code_blob);
            return Err(format!("D3DCompileFromFile failed ({hr:#010x}): {msg}").into());
        }

        let bytecode = blob_bytes(code_blob);
        if bytecode.is_empty() {
            return Err("D3DCompileFromFile returned empty bytecode".into());
        }
        output.write(variable.as_deref().unwrap_or("g_shader"), &bytecode)?;
    }
    Ok(())
}
