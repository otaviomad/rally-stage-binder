#include <windows.h>
#include <tlhelp32.h>
#include <cstdio>
#include <cstring>
#include <string>

static DWORD find_pid(const wchar_t* name) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    PROCESSENTRY32W pe{}; pe.dwSize = sizeof(pe);
    DWORD pid = 0;
    if (Process32FirstW(snap, &pe)) {
        do {
            if (_wcsicmp(pe.szExeFile, name) == 0) { pid = pe.th32ProcessID; break; }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return pid;
}

int main(int argc, char** argv) {
    if (argc < 3) { printf("usage: injector <pid|WRCG.exe> <dll-path>\n"); return 2; }
    DWORD pid = 0;
    if (_stricmp(argv[1], "WRCG.exe") == 0) pid = find_pid(L"WRCG.exe");
    else pid = (DWORD)atoi(argv[1]);
    if (!pid) { printf("process not found\n"); return 3; }
    wchar_t dll[MAX_PATH];
    { wchar_t tmp[MAX_PATH]; MultiByteToWideChar(CP_UTF8,0,argv[2],-1,tmp,MAX_PATH); if (!GetFullPathNameW(tmp, MAX_PATH, dll, nullptr)) { printf("bad dll path\n"); return 4; } }
    HANDLE h = OpenProcess(PROCESS_CREATE_THREAD | PROCESS_QUERY_INFORMATION | PROCESS_VM_OPERATION | PROCESS_VM_WRITE | PROCESS_VM_READ, FALSE, pid);
    if (!h) { printf("OpenProcess failed %lu\n", GetLastError()); return 5; }
    size_t bytes = (wcslen(dll) + 1) * sizeof(wchar_t);
    void* mem = VirtualAllocEx(h, nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) { printf("VirtualAllocEx failed %lu\n", GetLastError()); return 6; }
    if (!WriteProcessMemory(h, mem, dll, bytes, nullptr)) { printf("WriteProcessMemory failed %lu\n", GetLastError()); return 7; }
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    auto loadlib = (LPTHREAD_START_ROUTINE)GetProcAddress(k32, "LoadLibraryW");
    HANDLE th = CreateRemoteThread(h, nullptr, 0, loadlib, mem, 0, nullptr);
    if (!th) { printf("CreateRemoteThread failed %lu\n", GetLastError()); return 8; }
    WaitForSingleObject(th, 10000);
    DWORD ec = 0; GetExitCodeThread(th, &ec);
    printf("injected pid=%lu tid=%lu hmod=%p\n", pid, GetThreadId(th), (void*)(uintptr_t)ec);
    CloseHandle(th); CloseHandle(h);
    return ec ? 0 : 9;
}
