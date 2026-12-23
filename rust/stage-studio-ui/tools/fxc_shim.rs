//! Minimal pure-Rust `fxc.exe` shim powered by Windows' built-in `d3dcompiler_47.dll`.
//! Allows building `gpui-fast-d3d11` on `x86_64-pc-windows-gnu` without installing Visual Studio
//! or the Windows SDK by invoking `D3DCompileFromFile` directly.

use std::env;
use std::ffi::{CString, OsStr, c_char, c_void};
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::process;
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

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut target = String::new();
    let mut entry = String::new();
    let mut output: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut flags1: u32 = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "/nologo" => {}
            "/T" => {
                i += 1;
                if i < args.len() {
                    target = args[i].clone();
                }
            }
            "/E" => {
                i += 1;
                if i < args.len() {
                    entry = args[i].clone();
                }
            }
            "/Fo" => {
                i += 1;
                if i < args.len() {
                    output = Some(PathBuf::from(&args[i]));
                }
            }
            "/Zi" => flags1 |= 1 << 0,            // D3DCOMPILE_DEBUG
            "/Od" => flags1 |= 1 << 2,            // D3DCOMPILE_SKIP_OPTIMIZATION
            "/O3" => flags1 |= (1 << 14) | (1 << 15), // D3DCOMPILE_OPTIMIZATION_LEVEL3
            other if !other.starts_with('/') => {
                input = Some(PathBuf::from(other));
            }
            _ => {}
        }
        i += 1;
    }

    let input = input.unwrap_or_else(|| {
        eprintln!("fxc-shim: missing input HLSL file");
        process::exit(2);
    });
    let output = output.unwrap_or_else(|| {
        eprintln!("fxc-shim: missing /Fo output path");
        process::exit(2);
    });

    let dll_name = CString::new("d3dcompiler_47.dll").unwrap();
    let sym_name = CString::new("D3DCompileFromFile").unwrap();
    let entry_c = CString::new(entry.as_str()).unwrap();
    let target_c = CString::new(target.as_str()).unwrap();
    let input_w: Vec<u16> = OsStr::new(&input)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    unsafe {
        let module = LoadLibraryA(dll_name.as_ptr());
        if module.is_null() {
            eprintln!("fxc-shim: failed to load d3dcompiler_47.dll");
            process::exit(1);
        }
        let proc = GetProcAddress(module, sym_name.as_ptr());
        if proc.is_null() {
            eprintln!("fxc-shim: D3DCompileFromFile not found in d3dcompiler_47.dll");
            process::exit(1);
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
            eprintln!("fxc-shim: D3DCompileFromFile failed (HRESULT 0x{:08x}):\n{}", hr as u32, msg);
            let _ = blob_bytes(code_blob);
            process::exit(1);
        }

        let bytecode = blob_bytes(code_blob);
        if bytecode.is_empty() {
            eprintln!("fxc-shim: D3DCompileFromFile returned empty bytecode");
            process::exit(1);
        }
        if let Err(e) = fs::write(&output, &bytecode) {
            eprintln!("fxc-shim: failed to write {}: {e}", output.display());
            process::exit(1);
        }
    }
}
