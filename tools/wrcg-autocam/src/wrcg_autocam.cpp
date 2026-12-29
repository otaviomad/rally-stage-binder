// WRCG AutoCam in-process helper DLL (WRC Generations v1.5.26.0, offline).
// Protocol: %LOCALAPPDATA%\WrcgAutoCam\autocam_cmd.txt -> ack_<seq>.txt
// Supported commands: PING BASE READ WRITE MOD PREP REPREP CAPTURE LUA CALL VCALL STOP
// CAPTURE hooks IDXGISwapChain::Present (Streamline proxy / DXGI) and reads back the
// exact D3D12 backbuffer to a raw RGBA file + .meta, avoiding window decorations and
// HDR tone-map blowout from GDI/PrintWindow captures.
#include <windows.h>
#include <psapi.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <atomic>
#include <setjmp.h>
#include <d3d12.h>
#include <dxgi1_4.h>

extern "C" const GUID IID_ID3D12Device = {0x189819f1,0x1db6,0x4b57,{0xbe,0x54,0x18,0x21,0x33,0x9b,0x85,0xf7}};
extern "C" const GUID IID_ID3D12Resource = {0x696442be,0xa72e,0x4059,{0xbc,0x79,0x5b,0x5c,0x98,0x04,0x0f,0xad}};
extern "C" const GUID IID_ID3D12CommandQueue = {0x0ec870a6,0x5d7e,0x4c22,{0x8c,0xfc,0x5b,0xaa,0xe0,0x76,0x16,0xed}};
extern "C" const GUID IID_ID3D12CommandAllocator = {0x6102dee4,0xaf59,0x4b09,{0xb9,0x99,0xb4,0x4d,0x73,0xf0,0x9b,0x24}};
extern "C" const GUID IID_ID3D12GraphicsCommandList = {0x5b160d0f,0xac1b,0x4185,{0x8b,0xa8,0xb3,0xae,0x42,0xa5,0xa4,0x55}};
extern "C" const GUID IID_ID3D12Fence = {0x0a753dcf,0xc4d8,0x4b91,{0xad,0xf6,0xbe,0x5a,0x60,0xd9,0x5a,0x76}};


static std::wstring g_dir;
static std::atomic<bool> g_stop{false};

static void logf(const char* fmt, ...) {
    wchar_t path[MAX_PATH];
    swprintf(path, MAX_PATH, L"%ls\\autocam.log", g_dir.c_str());
    FILE* f = _wfopen(path, L"a");
    if (!f) return;
    SYSTEMTIME st; GetLocalTime(&st);
    fprintf(f, "[%02d:%02d:%02d.%03d] ", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f); fclose(f);
}

static std::string hexdump(const void* p, size_t n) {
    std::string s; const unsigned char* b = (const unsigned char*)p;
    char t[4];
    for (size_t i=0;i<n;i++){ snprintf(t,4,"%02x",b[i]); s+=t; }
    return s;
}


// ---------------- DX12 swapchain capture ----------------
// Captures the exact game backbuffer from inside IDXGISwapChain::Present.
static std::atomic<unsigned long long> g_swapchain{0};
static std::atomic<int> g_capture_pending{0};
static std::atomic<int> g_capture_done{0};
static std::string g_capture_info;
static std::wstring g_capture_path;
static jmp_buf g_fault_jmp;
static volatile int g_in_guard = 0;
static int g_vtable_patched = 0;

static bool ptr_in_module(HMODULE m, uintptr_t p) {
    if (!m) return false;
    auto* dos = (IMAGE_DOS_HEADER*)m;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    auto* nt = (IMAGE_NT_HEADERS*)((char*)m + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    uintptr_t base = (uintptr_t)m, end = base + nt->OptionalHeader.SizeOfImage;
    return p >= base && p < end;
}

static LONG CALLBACK cap_veh(PEXCEPTION_POINTERS) {
    if (g_in_guard) { g_in_guard = 0; longjmp(g_fault_jmp, 1); }
    return EXCEPTION_CONTINUE_SEARCH;
}

struct HwndSearch { DWORD pid; HWND best; LONG best_area; };
static BOOL CALLBACK enum_windows_cb(HWND h, LPARAM lp) {
    auto* hs = (HwndSearch*)lp;
    DWORD pid = 0; GetWindowThreadProcessId(h, &pid);
    if (pid != hs->pid || !IsWindowVisible(h)) return TRUE;
    RECT r; GetClientRect(h, &r);
    LONG area = (r.right - r.left) * (r.bottom - r.top);
    if (area > hs->best_area) { hs->best_area = area; hs->best = h; }
    return TRUE;
}
static HWND find_game_hwnd() {
    HwndSearch hs{GetCurrentProcessId(), nullptr, 0};
    EnumWindows(enum_windows_cb, (LPARAM)&hs);
    return hs.best;
}

static bool is_readable(uintptr_t addr, size_t len) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery((void*)addr, &mbi, sizeof(mbi))) return false;
    if (mbi.State != MEM_COMMIT) return false;
    if (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) return false;
    DWORD p = mbi.Protect;
    if (!(p & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY))) return false;
    return (uintptr_t)mbi.BaseAddress + mbi.RegionSize >= addr + len;
}

static uintptr_t check_window_slot(uintptr_t slot, uintptr_t hwnd_val, HMODULE* mods) {
    uintptr_t wnd = slot - 0x40;
    if (!is_readable(wnd, 0x70)) return 0;
    UINT w = *(UINT*)(wnd + 0x30), h = *(UINT*)(wnd + 0x34);
    if (w < 320 || h < 200 || w > 10000 || h > 10000) return 0;
    uintptr_t sc = *(uintptr_t*)(wnd + 0x58);
    if (sc < 0x10000 || !is_readable(sc, 0x400)) return 0;
    uintptr_t vt = *(uintptr_t*)sc;
    if (!(ptr_in_module(mods[0], vt) || ptr_in_module(mods[1], vt))) return 0;
    if (!is_readable(vt, 0x100)) return 0;
    uintptr_t* vtable = (uintptr_t*)vt;
    if (!(ptr_in_module(mods[0], vtable[8]) || ptr_in_module(mods[1], vtable[8]))) return 0;
    if (!(ptr_in_module(mods[0], vtable[9]) || ptr_in_module(mods[1], vtable[9]))) return 0;
    logf("window cand=%llx hwnd=%p sc=%llx vt=%llx w=%u h=%u", (unsigned long long)wnd, (void*)hwnd_val, (unsigned long long)sc, (unsigned long long)vt, w, h);
    return sc;
}

// Walk only resident pages (QueryWorkingSetEx). Huge committed-but-paged-out
// engine pools make a naive RW scan take minutes because every page faults.
static uintptr_t scan_resident_pages(uintptr_t base, size_t size, uintptr_t hwnd_val, HMODULE* mods) {
    const uintptr_t page = 0x1000;
    const size_t CHUNK = 2048;
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(CHUNK);
    uintptr_t start = base & ~(page - 1);
    uintptr_t end = (base + size + page - 1) & ~(page - 1);
    for (uintptr_t pa = start; pa < end; pa += (uintptr_t)CHUNK * page) {
        size_t pages = (size_t)std::min<uint64_t>(CHUNK, (end - pa) / page);
        if (!pages) break;
        for (size_t i = 0; i < pages; i++) ws[i].VirtualAddress = (void*)(pa + i * page);
        if (!QueryWorkingSetEx(GetCurrentProcess(), ws.data(), (DWORD)(pages * sizeof(PSAPI_WORKING_SET_EX_INFORMATION)))) {
            continue;
        }
        for (size_t i = 0; i < pages; i++) {
            if (!ws[i].VirtualAttributes.Valid) continue;
            uintptr_t pstart = pa + i * page;
            uintptr_t from = std::max(pstart, base);
            uintptr_t to = std::min(pstart + page, base + size);
            for (uintptr_t a = (from + 7) & ~(uintptr_t)7; a + 8 <= to; a += 8) {
                if (*(uintptr_t*)a == hwnd_val) {
                    uintptr_t sc = check_window_slot(a, hwnd_val, mods);
                    if (sc) return sc;
                }
            }
        }
    }
    return 0;
}

static uintptr_t scan_swapchain_pass(bool private_only, uintptr_t hwnd_val, HMODULE* mods, HMODULE self, size_t* regions_out, size_t* pages_out) {
    SYSTEM_INFO si; GetSystemInfo(&si);
    uintptr_t addr = (uintptr_t)si.lpMinimumApplicationAddress;
    size_t regions = 0, pages = 0;
    uintptr_t found = 0;
    while (addr < (uintptr_t)si.lpMaximumApplicationAddress && !found) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery((void*)addr, &mbi, sizeof(mbi))) { addr += 0x1000; continue; }
        uintptr_t base = (uintptr_t)mbi.BaseAddress;
        size_t size = mbi.RegionSize;
        DWORD prot = mbi.Protect;
        bool readable = (mbi.State == MEM_COMMIT) && !(prot & (PAGE_GUARD | PAGE_NOACCESS)) &&
            (prot & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE));
        if (private_only) readable = readable && (mbi.Type == MEM_PRIVATE);
        if (readable && size >= 8 && !ptr_in_module(self, base)) {
            regions++;
            pages += (size + 0xFFF) / 0x1000;
            found = scan_resident_pages(base, size, hwnd_val, mods);
        }
        addr = base + size;
    }
    *regions_out = regions; *pages_out = pages;
    return found;
}

static uintptr_t find_swapchain() {
    uintptr_t cached = g_swapchain.load();
    if (cached) return cached;
    HMODULE dxgi = GetModuleHandleA("dxgi.dll");
    HMODULE sl = GetModuleHandleA("sl.interposer.dll");
    HMODULE mods[2] = {dxgi, sl};
    HWND hwnd = find_game_hwnd();
    logf("find_swapchain dxgi=%p sl=%p hwnd=%p", (void*)dxgi, (void*)sl, (void*)hwnd);
    if (!hwnd) return 0;
    HMODULE self = nullptr;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)&find_swapchain, &self);
    uintptr_t hwnd_val = (uintptr_t)hwnd;
    size_t regions = 0, pages = 0;
    uintptr_t found = scan_swapchain_pass(true, hwnd_val, mods, self, &regions, &pages);
    logf("scan pass1 private regions=%zu pages~%zu found=%llx", regions, pages, (unsigned long long)found);
    if (!found) {
        found = scan_swapchain_pass(false, hwnd_val, mods, self, &regions, &pages);
        logf("scan pass2 all regions=%zu pages~%zu found=%llx", regions, pages, (unsigned long long)found);
    }
    if (found) g_swapchain.store(found);
    logf("find_swapchain result=%llx", (unsigned long long)found);
    return found;
}

static bool write_file_w(const wchar_t* path, const void* data, size_t len) {
    FILE* f = _wfopen(path, L"wb");
    if (!f) return false;
    size_t w = fwrite(data, 1, len, f); fclose(f); return w == len;
}

static bool run_capture(uintptr_t scp, UINT idx) {
    IDXGISwapChain* sc = (IDXGISwapChain*)scp;
    DXGI_SWAP_CHAIN_DESC desc; memset(&desc, 0, sizeof(desc));
    if (FAILED(sc->GetDesc(&desc))) { g_capture_info = "getdesc_failed"; return false; }
    ID3D12Device* dev = nullptr;
    if (FAILED(sc->GetDevice(IID_ID3D12Device, (void**)&dev)) || !dev) { g_capture_info = "getdevice_failed"; return false; }
    ID3D12Resource* back = nullptr;
    HRESULT hr = sc->GetBuffer(idx, IID_ID3D12Resource, (void**)&back);
    if (FAILED(hr) || !back) { g_capture_info = "getbuffer_failed"; dev->Release(); return false; }
    D3D12_RESOURCE_DESC bdesc = back->GetDesc();
    UINT width = (UINT)bdesc.Width, height = bdesc.Height;
    DXGI_FORMAT fmt = bdesc.Format;
    UINT bpp = 4;
    UINT64 row_pitch = (UINT64)width * bpp;
    UINT64 total = row_pitch * height;
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12Fence* fence = nullptr;
    ID3D12Resource* readback = nullptr;
    HANDLE ev = nullptr;
    bool ok = false;
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    do {
        if (FAILED(dev->CreateCommandQueue(&qd, IID_ID3D12CommandQueue, (void**)&queue))) { g_capture_info = "queue_failed"; break; }
        if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator, (void**)&alloc))) { g_capture_info = "alloc_failed"; break; }
        if (FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_ID3D12GraphicsCommandList, (void**)&list))) { g_capture_info = "list_failed"; break; }
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK; hp.CreationNodeMask = 1; hp.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC rd{}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = total; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.Format = DXGI_FORMAT_UNKNOWN; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_ID3D12Resource, (void**)&readback))) { g_capture_info = "readback_failed"; break; }
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = back; b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION src{}; src.pResource = back; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION dst{}; dst.pResource = readback; dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = 0; dst.PlacedFootprint.Footprint.Format = fmt; dst.PlacedFootprint.Footprint.Width = width; dst.PlacedFootprint.Footprint.Height = height; dst.PlacedFootprint.Footprint.Depth = 1; dst.PlacedFootprint.Footprint.RowPitch = (UINT)row_pitch;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE; b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
        list->ResourceBarrier(1, &b);
        if (FAILED(list->Close())) { g_capture_info = "close_failed"; break; }
        queue->ExecuteCommandLists(1, (ID3D12CommandList**)&list);
        if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, (void**)&fence))) { g_capture_info = "fence_failed"; break; }
        ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (FAILED(queue->Signal(fence, 1)) || FAILED(fence->SetEventOnCompletion(1, ev))) { g_capture_info = "signal_failed"; break; }
        if (WaitForSingleObject(ev, 5000) != WAIT_OBJECT_0) { g_capture_info = "wait_timeout"; break; }
        void* mapped = nullptr;
        D3D12_RANGE rr{0, (SIZE_T)total};
        if (FAILED(readback->Map(0, &rr, &mapped)) || !mapped) { g_capture_info = "map_failed"; break; }
        std::vector<unsigned char> out((size_t)width * height * 4);
        for (UINT y = 0; y < height; y++) memcpy(out.data() + (size_t)y * width * 4, (unsigned char*)mapped + (size_t)y * row_pitch, (size_t)width * 4);
        D3D12_RANGE wr{0, 0};
        readback->Unmap(0, &wr);
        if (!write_file_w(g_capture_path.c_str(), out.data(), out.size())) { g_capture_info = "write_failed"; break; }
        char meta[128]; snprintf(meta, sizeof(meta), "%u %u %d\n", width, height, (int)fmt);
        std::wstring metap = g_capture_path + L".meta";
        write_file_w(metap.c_str(), meta, strlen(meta));
        g_capture_info = std::string("ok ") + meta;
        ok = true;
    } while (false);
    if (ev) CloseHandle(ev);
    if (fence) fence->Release();
    if (readback) readback->Release();
    if (list) list->Release();
    if (alloc) alloc->Release();
    if (queue) queue->Release();
    if (back) back->Release();
    if (dev) dev->Release();
    return ok;
}

typedef HRESULT (__attribute__((ms_abi)) *PresentFn)(void*, UINT, UINT);
typedef HRESULT (__attribute__((ms_abi)) *Present1Fn)(void*, UINT, UINT, const void*);
typedef UINT (__attribute__((ms_abi)) *GetIdxFn)(void*);
static PresentFn g_orig_present = nullptr;
static Present1Fn g_orig_present1 = nullptr;
static thread_local int g_in_hook = 0;

static HRESULT __attribute__((ms_abi)) hook_present(void* sc, UINT sync, UINT flags) {
    if (g_in_hook) return g_orig_present(sc, sync, flags);
    g_in_hook = 1;
    UINT idx = 0;
    void** vt = *(void***)sc;
    GetIdxFn gi = (GetIdxFn)vt[36];
    if (gi) idx = gi(sc);
    HRESULT hr = g_orig_present(sc, sync, flags);
    if (g_capture_pending.exchange(0)) {
        run_capture((uintptr_t)sc, idx);
        g_capture_done = 1;
    }
    g_in_hook = 0;
    return hr;
}
static HRESULT __attribute__((ms_abi)) hook_present1(void* sc, UINT sync, UINT flags, const void* pp) {
    if (g_in_hook) return g_orig_present1(sc, sync, flags, pp);
    g_in_hook = 1;
    UINT idx = 0;
    void** vt = *(void***)sc;
    GetIdxFn gi = (GetIdxFn)vt[36];
    if (gi) idx = gi(sc);
    HRESULT hr = g_orig_present1(sc, sync, flags, pp);
    if (g_capture_pending.exchange(0)) {
        run_capture((uintptr_t)sc, idx);
        g_capture_done = 1;
    }
    g_in_hook = 0;
    return hr;
}

static bool install_present_hook() {
    if (g_vtable_patched) return true;
    uintptr_t scp = find_swapchain();
    if (!scp) return false;
    void** vt = *(void***)scp;
    HMODULE dxgi = GetModuleHandleA("dxgi.dll");
    HMODULE sl = GetModuleHandleA("sl.interposer.dll");
    if (!(ptr_in_module(dxgi, (uintptr_t)vt) || ptr_in_module(sl, (uintptr_t)vt))) return false;
    if (vt[8] == (void*)hook_present) {
        g_vtable_patched = 1;
        logf("present hook already installed sc=%llx", (unsigned long long)scp);
        return true;
    }
    DWORD old = 0;
    if (!VirtualProtect(&vt[8], sizeof(void*), PAGE_EXECUTE_READWRITE, &old)) return false;
    g_orig_present = (PresentFn)vt[8];
    vt[8] = (void*)hook_present;
    VirtualProtect(&vt[8], sizeof(void*), old, &old);
    if (ptr_in_module(dxgi, (uintptr_t)vt[22]) || ptr_in_module(sl, (uintptr_t)vt[22])) {
        if (VirtualProtect(&vt[22], sizeof(void*), PAGE_EXECUTE_READWRITE, &old)) {
            g_orig_present1 = (Present1Fn)vt[22];
            vt[22] = (void*)hook_present1;
            VirtualProtect(&vt[22], sizeof(void*), old, &old);
        }
    }
    g_vtable_patched = 1;
    logf("present hook installed sc=%llx orig=%p orig1=%p", (unsigned long long)scp, (void*)g_orig_present, (void*)g_orig_present1);
    return true;
}

static bool request_capture(const std::wstring& path, std::string& info) {
    if (!install_present_hook()) { info = "install_failed"; return false; }
    g_capture_done = 0;
    g_capture_path = path;
    g_capture_pending = 1;
    for (int i = 0; i < 1000; i++) { // up to 10s
        if (g_capture_done.load()) { info = g_capture_info; return info.rfind("ok", 0) == 0; }
        Sleep(10);
    }
    g_capture_pending = 0;
    info = "timeout_no_present";
    return false;
}

static DWORD WINAPI ipc_thread(LPVOID) {
    wchar_t cmdpath[MAX_PATH], ackpath[MAX_PATH], tmppath[MAX_PATH];
    swprintf(cmdpath, MAX_PATH, L"%ls\\autocam_cmd.txt", g_dir.c_str());
    swprintf(ackpath, MAX_PATH, L"%ls\\autocam_ack.txt", g_dir.c_str());
    swprintf(tmppath, MAX_PATH, L"%ls\\autocam_ack.tmp", g_dir.c_str());
    while (!g_stop) {
        FILE* f = _wfopen(cmdpath, L"r");
        if (f) {
            char line[4096] = {0};
            fgets(line, sizeof(line), f);
            fclose(f);
            DeleteFileW(cmdpath);
            // parse "<seq> <VERB> <args>"
            char* p = line; while (*p==' '||*p=='\t') p++;
            long seq = strtol(p, &p, 10); while (*p==' ') p++;
            char verb[64] = {0}; int vi=0; while (*p && *p!=' ' && *p!='\r' && *p!='\n' && vi<63) verb[vi++]=*p++;
            while (*p==' ') p++;
            std::string out;
            if (!strcmp(verb,"PING")) {
                out = "OK PING";
            } else if (!strcmp(verb,"BASE")) {
                char b[64]; snprintf(b,64,"base=%llx",(unsigned long long)(uintptr_t)GetModuleHandleW(nullptr)); out = std::string("OK BASE ")+b;
            } else if (!strcmp(verb,"READ")) {
                unsigned long long va=0; unsigned n=0;
                sscanf(p, "%llx %u", &va, &n);
                if (n > 4080) n = 4080;
                MEMORY_BASIC_INFORMATION mbi{};
                if (VirtualQuery((void*)(uintptr_t)va, &mbi, sizeof(mbi)) && (mbi.Protect & (PAGE_READONLY|PAGE_READWRITE|PAGE_EXECUTE_READ|PAGE_EXECUTE_READWRITE|PAGE_WRITECOPY|PAGE_EXECUTE_WRITECOPY)) && (ULONG_PTR)mbi.BaseAddress + mbi.RegionSize >= va + n) {
                    out = "OK READ data=" + hexdump((void*)(uintptr_t)va, n);
                } else out = "ERR READ unreadable";
            } else if (!strcmp(verb,"WRITE")) {
                unsigned long long va=0; char hex[8192]={0};
                sscanf(p, "%llx %4095s", &va, hex);
                size_t n = strlen(hex)/2; std::vector<unsigned char> buf(n);
                for (size_t i=0;i<n;i++){ unsigned v=0; sscanf(hex+2*i,"%2x",&v); buf[i]=(unsigned char)v; }
                DWORD old=0; BOOL ok = VirtualProtect((void*)(uintptr_t)va, n, PAGE_EXECUTE_READWRITE, &old);
                if (ok) {
                    memcpy((void*)(uintptr_t)va, buf.data(), n);
                    VirtualProtect((void*)(uintptr_t)va, n, old, &old);
                    out = "OK WRITE";
                } else out = "ERR WRITE protect";
            } else if (!strcmp(verb,"MOD")) {
                char name[256]={0}; sscanf(p,"%255s",name);
                wchar_t wname[256]; MultiByteToWideChar(CP_UTF8,0,name,-1,wname,256);
                HMODULE hm = GetModuleHandleW(wname);
                char b[64]; snprintf(b,64,"hmod=%llx",(unsigned long long)(uintptr_t)hm); out = std::string("OK MOD ")+b;
            } else if (!strcmp(verb,"PREP")) {
                bool ok = install_present_hook();
                out = ok ? "OK PREP" : "ERR PREP failed";
            } else if (!strcmp(verb,"REPREP")) {
                g_vtable_patched = 0;
                g_swapchain.store(0);
                bool ok = install_present_hook();
                out = ok ? "OK REPREP" : "ERR REPREP failed";
            } else if (!strcmp(verb,"CAPTURE")) {
                std::string hex; for (char* q=p; *q && *q!='\r' && *q!='\n'; q++) if ((*q>='0'&&*q<='9')||(*q>='a'&&*q<='f')||(*q>='A'&&*q<='F')) hex += *q;
                std::vector<unsigned char> bytes(hex.size()/2);
                for (size_t i=0;i<hex.size()/2;i++){ unsigned v=0; sscanf(hex.c_str()+2*i,"%2x",&v); bytes[i]=(unsigned char)v; }
                std::wstring wpath; int wn = MultiByteToWideChar(CP_UTF8, 0, (const char*)bytes.data(), (int)bytes.size(), nullptr, 0);
                wpath.resize(wn); MultiByteToWideChar(CP_UTF8, 0, (const char*)bytes.data(), (int)bytes.size(), &wpath[0], wn);
                std::string info; bool ok = request_capture(wpath, info);
                out = std::string(ok?"OK CAPTURE ":"ERR CAPTURE ") + info;
            } else if (!strcmp(verb,"LUA")) {
                // hex-encoded Lua source; optional first token luaStatePtr
                unsigned long long ls = 0;
                char* hp = p;
                if (strncmp(hp, "AT ", 3) == 0) { sscanf(hp, "AT %llx", &ls); hp = strchr(hp, ' '); if (hp) hp++; }
                std::string hex; for (char* q=hp; *q && *q!='\r' && *q!='\n'; q++) if ((*q>='0'&&*q<='9')||(*q>='a'&&*q<='f')||(*q>='A'&&*q<='F')) hex += *q;
                std::vector<char> code(hex.size()/2 + 1, 0);
                for (size_t i=0;i<hex.size()/2;i++){ unsigned v=0; sscanf(hex.c_str()+2*i,"%2x",&v); code[i]=(char)v; }
                unsigned long long base=(unsigned long long)(uintptr_t)GetModuleHandleW(nullptr);
                if (!ls) { unsigned long long slot = base + 0x1c9f370; ls = *(unsigned long long*)(uintptr_t)slot; }
                typedef unsigned int (__attribute__((ms_abi)) *RunStrFn)(void*, const char*);
                RunStrFn rf = (RunStrFn)(uintptr_t)(base + 0xcede90);
                unsigned int rv = rf((void*)(uintptr_t)ls, code.data());
                char b[64]; snprintf(b,64,"rv=%x ls=%llx", rv, ls); out = std::string("OK LUA ")+b;
            } else if (!strcmp(verb,"CALL")) {
                unsigned long long fn=0,a1=0,a2=0,a3=0,a4=0;
                sscanf(p, "%llx %llx %llx %llx %llx", &fn,&a1,&a2,&a3,&a4);
                typedef unsigned long long (__attribute__((sysv_abi)) *Fn)(unsigned long long,unsigned long long,unsigned long long,unsigned long long);
                // Windows x64 ABI: use ms_abi
                typedef unsigned long long (__attribute__((ms_abi)) *FnWin)(unsigned long long,unsigned long long,unsigned long long,unsigned long long);
                FnWin f=(FnWin)(uintptr_t)fn;
                unsigned long long rv=f(a1,a2,a3,a4);
                char b[64]; snprintf(b,64,"rax=%llx",rv); out=std::string("OK CALL ")+b;
            } else if (!strcmp(verb,"VCALL")) {
                unsigned long long obj=0,voff=0,a1=0,a2=0,a3=0;
                sscanf(p, "%llx %llx %llx %llx %llx", &obj,&voff,&a1,&a2,&a3);
                unsigned long long vt=*(unsigned long long*)(uintptr_t)obj;
                unsigned long long fn=*(unsigned long long*)(uintptr_t)(vt+voff);
                typedef unsigned long long (__attribute__((ms_abi)) *FnWin)(unsigned long long,unsigned long long,unsigned long long,unsigned long long);
                FnWin f=(FnWin)(uintptr_t)fn;
                unsigned long long rv=f(obj,a1,a2,a3);
                char b[64]; snprintf(b,64,"rax=%llx",rv); out=std::string("OK VCALL ")+b;
            } else if (!strcmp(verb,"STOP")) {
                g_stop = true; out = "OK STOP";
            } else {
                out = "ERR unknown";
            }
            std::string full = std::to_string(seq) + " " + out + "\n";
            wchar_t seqpath[MAX_PATH];
            swprintf(seqpath, MAX_PATH, L"%ls\\ack_%ld.txt", g_dir.c_str(), seq);
            for (int attempt=0; attempt<200; attempt++) {
                FILE* tf = _wfopen(seqpath, L"wb");
                if (tf) { fwrite(full.data(), 1, full.size(), tf); fclose(tf); break; }
                Sleep(5);
            }
        }
        Sleep(40);
    }
    return 0;
}

static DWORD WINAPI init_thread(LPVOID) {
    wchar_t buf[1024];
    DWORD n = GetEnvironmentVariableW(L"WRCG_AUTOCAM_DIR", buf, 1024);
    if (n == 0 || n >= 1023) {
        wchar_t lpd[MAX_PATH]; GetEnvironmentVariableW(L"LOCALAPPDATA", lpd, MAX_PATH);
        swprintf(buf, 1024, L"%ls\\WrcgAutoCam", lpd);
        CreateDirectoryW(buf, nullptr);
    }
    g_dir = buf;
    logf("probe attached pid=%lu base=%llx dir=%ls", GetCurrentProcessId(), (unsigned long long)(uintptr_t)GetModuleHandleW(nullptr), g_dir.c_str());
    ipc_thread(nullptr);
    return 0;
}

extern "C" BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
        HANDLE th = CreateThread(nullptr, 0, init_thread, nullptr, 0, nullptr);
        if (th) CloseHandle(th);
    }
    return TRUE;
}
