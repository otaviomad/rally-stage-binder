<#
.SYNOPSIS
    100% sanctioned, zero-popup WRC Generations lossless PNG capture + official
    WRC.Telemetry UDP pose recorder.

.DESCRIPTION
    Retail WRCG.exe (v1.5.26.0) ignores Game.StartLevel in UserSettings.cfg, leaves
    ACTION_TOGGLE_MENU_DEBUG unbound in retail keybindings, and ships user-mode
    AntiCheatManager (which we never bypass, patch, or hook). This helper uses ONLY
    official/sanctioned mechanisms:
      1. Optional UserSettings.cfg backup + temporary WRC.Telemetry.* / Windowed /
         WRC.PhotoCam.* / clean-image overrides (SHA-256 verified & restored on exit
         unless -KeepConfig is passed).
      2. Plain zero-arg `steam://rungameid/1953520` launch (zero CLI args, zero Steam popups).
      3. Official `WRC.Telemetry` UDP listener (unpacked 32-byte F1-2021-style header:
         m_packetFormat=2021, v1.13, packetVersion=1; pktId=0 Motion = 1448 B with
         Car[0] world XYZ floats at offsets 0x20, 0x24, 0x28; secondary pkt = 280 B).
         Also records raw hex of the first Motion packet to telemetry_sample.json so
         live in-stage field offsets can be verified immediately.
      4. Lossless PNG capture via PrintWindow (PW_CLIENTONLY|PW_RENDERFULLCONTENT)
         for windowed DX12 or DXGI Desktop Duplication for borderless/fullscreen.
      5. Emits a `shotlist.json` matching tools\acr-autocam.ps1 (`stage`,
         `acr_stage_variant`, `wrcg_shift_m`, `width`, `height`, `hfov_deg`,
         `settle_ms`, `shots[{id, description, wrcg_pos_m, wrcg_look_at_m}]`).

    Interactive hotkeys while running (polled via GetAsyncKeyState, zero hooks):
      F9  = Capture lossless PNG + append current telemetry pose to shotlist.json
      F10 = Stop recording, flush shotlist.json, restore UserSettings.cfg

    Never touches WRCG.exe memory, never injects DLLs, never defeats AntiCheatManager,
    and refuses to close a WRCG.exe session it did not launch.
#>
[CmdletBinding()]
param(
    [string]$OutDir = "work\autocam\wrcg_capture",
    [string]$ShotlistTemplate = "",
    [string]$Stage = "JP_Japan",
    [string]$AcrStageVariant = "WrcgJpOkazakiFull",
    [double[]]$WrcgShiftM = @(0.0, 0.0, 0.0),
    [double]$HfovDeg = 75.0,
    [int]$SettleMs = 2200,
    [string]$UserSettingsPath = (Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'My Games\WRCG\UserSettings.cfg'),
    [string]$TelemetryAddress = "127.0.0.1",
    [int]$TelemetryPort = 20777,
    [int]$TelemetryRate = 60,
    [ValidateSet("auto", "window", "dxgi")]
    [string]$CaptureMode = "auto",
    [int]$CaptureKeyVk = 0x78,   # VK_F9
    [int]$QuitKeyVk = 0x79,      # VK_F10
    [switch]$Launch,
    [switch]$AttachExisting,
    [switch]$EnableTelemetry,
    [switch]$Windowed,
    [switch]$CleanImage,
    [switch]$UncapPhotoCam,
    [switch]$KeepConfig,
    [switch]$CloseLaunchedOnExit,
    [int]$LaunchTimeoutSec = 40,
    [string]$SingleShot = "",
    [switch]$SelfTest
)

$ErrorActionPreference = "Stop"

# --- Native Win32 + DXGI Desktop Duplication helpers (no hooks, no injection) ---
$nativeCs = @"
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public static class WrcgCaptureNative {
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left, Top, Right, Bottom; }

    [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr hWnd, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hWnd, IntPtr hdcBlt, uint nFlags);
    [DllImport("user32.dll")] public static extern short GetAsyncKeyState(int vKey);

    private static readonly Guid IID_IDXGIFactory1 = new Guid("770aae78-f26f-4dba-a829-253c83d1b387");
    private static readonly Guid IID_IDXGIOutput1  = new Guid("00cddea8-939b-4b83-a340-a685226666cc");
    private static readonly Guid IID_ID3D11Texture2D = new Guid("6f15aaf2-d208-4e89-9ab4-489535d34f9c");

    [DllImport("dxgi.dll", ExactSpelling = true)]
    private static extern int CreateDXGIFactory1(ref Guid riid, out IntPtr ppFactory);

    [DllImport("d3d11.dll", ExactSpelling = true)]
    private static extern int D3D11CreateDevice(
        IntPtr pAdapter, int DriverType, IntPtr Software, uint Flags,
        IntPtr pFeatureLevels, uint FeatureLevels, uint SDKVersion,
        out IntPtr ppDevice, out int pFeatureLevel, out IntPtr ppImmediateContext);

    [StructLayout(LayoutKind.Sequential)]
    private struct D3D11_TEXTURE2D_DESC {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality;
        public uint Usage, BindFlags, CPUAccessFlags, MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct D3D11_MAPPED_SUBRESOURCE {
        public IntPtr pData;
        public uint RowPitch, DepthPitch;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DXGI_OUTDUPL_FRAME_INFO {
        public long LastPresentTime, LastMouseUpdateTime;
        public uint AccumulatedFrames;
        public int RectsCoalesced, ProtectedContentMaskedOut, PointerX, PointerY, PointerVisible;
        public uint TotalMetadataBufferSize, PointerShapeBufferSize;
    }

    private delegate int EnumAdapters1Del(IntPtr self, uint adapter, out IntPtr ppAdapter);
    private delegate int EnumOutputsDel(IntPtr self, uint output, out IntPtr ppOutput);
    private delegate int QueryInterfaceDel(IntPtr self, ref Guid riid, out IntPtr ppv);
    private delegate uint ReleaseDel(IntPtr self);
    private delegate int DuplicateOutputDel(IntPtr self, IntPtr pDevice, out IntPtr ppOutputDuplication);
    private delegate int AcquireNextFrameDel(IntPtr self, uint timeoutMs, out DXGI_OUTDUPL_FRAME_INFO info, out IntPtr ppDesktopResource);
    private delegate int ReleaseFrameDel(IntPtr self);
    private delegate int CreateTexture2DDel(IntPtr self, ref D3D11_TEXTURE2D_DESC desc, IntPtr initData, out IntPtr ppTexture);
    private delegate void GetDescDel(IntPtr self, out D3D11_TEXTURE2D_DESC desc);
    private delegate void CopyResourceDel(IntPtr self, IntPtr pDst, IntPtr pSrc);
    private delegate int MapDel(IntPtr self, IntPtr pResource, uint subresource, int mapType, uint mapFlags, out D3D11_MAPPED_SUBRESOURCE mapped);
    private delegate void UnmapDel(IntPtr self, IntPtr pResource, uint subresource);

    private static T Vt<T>(IntPtr obj, int index) where T : class {
        IntPtr vtbl = Marshal.ReadIntPtr(obj);
        IntPtr fn = Marshal.ReadIntPtr(vtbl, index * IntPtr.Size);
        return Marshal.GetDelegateForFunctionPointer(fn, typeof(T)) as T;
    }

    private static void SafeRelease(ref IntPtr p) {
        if (p != IntPtr.Zero) {
            try { Vt<ReleaseDel>(p, 2)(p); } catch {}
            p = IntPtr.Zero;
        }
    }

    private static int QueryIf(IntPtr obj, Guid iid, out IntPtr outPtr) {
        return Vt<QueryInterfaceDel>(obj, 0)(obj, ref iid, out outPtr);
    }

    public static string CaptureWindowClientPng(IntPtr hwnd, string outPath) {
        if (hwnd == IntPtr.Zero) return "ERR:NO_HWND";
        RECT r;
        if (!GetClientRect(hwnd, out r)) return "ERR:GetClientRect";
        int w = r.Right - r.Left;
        int h = r.Bottom - r.Top;
        if (w <= 0 || h <= 0) return "ERR:EMPTY_RECT";
        using (Bitmap bmp = new Bitmap(w, h, PixelFormat.Format32bppRgb)) {
            using (Graphics g = Graphics.FromImage(bmp)) {
                IntPtr hdc = g.GetHdc();
                bool ok;
                try {
                    // PW_CLIENTONLY (1) | PW_RENDERFULLCONTENT (2) = 3 (captures DX12 windowed content cleanly)
                    ok = PrintWindow(hwnd, hdc, 3);
                } finally {
                    g.ReleaseHdc(hdc);
                }
                if (!ok) return "ERR:PrintWindow";
            }
            bmp.Save(outPath, ImageFormat.Png);
            return "OK:" + w + "x" + h + ":printwindow";
        }
    }

    public static string CapturePrimaryDxgiPng(string outPath) {
        IntPtr factory = IntPtr.Zero, adapter = IntPtr.Zero, output = IntPtr.Zero, output1 = IntPtr.Zero;
        IntPtr device = IntPtr.Zero, context = IntPtr.Zero, dupl = IntPtr.Zero;
        IntPtr resource = IntPtr.Zero, srcTex = IntPtr.Zero, staging = IntPtr.Zero;
        bool frameAcquired = false;
        try {
            Guid gFact = IID_IDXGIFactory1;
            int hr = CreateDXGIFactory1(ref gFact, out factory);
            if (hr < 0) return "ERR:CreateDXGIFactory1:0x" + hr.ToString("X8");
            hr = Vt<EnumAdapters1Del>(factory, 12)(factory, 0, out adapter);
            if (hr < 0) return "ERR:EnumAdapters1:0x" + hr.ToString("X8");
            hr = Vt<EnumOutputsDel>(adapter, 7)(adapter, 0, out output);
            if (hr < 0) return "ERR:EnumOutputs:0x" + hr.ToString("X8");
            int fl = 0;
            hr = D3D11CreateDevice(adapter, 0, IntPtr.Zero, 0x20, IntPtr.Zero, 0, 7, out device, out fl, out context);
            if (hr < 0) return "ERR:D3D11CreateDevice:0x" + hr.ToString("X8");
            hr = QueryIf(output, IID_IDXGIOutput1, out output1);
            if (hr < 0) return "ERR:QI_IDXGIOutput1:0x" + hr.ToString("X8");
            hr = Vt<DuplicateOutputDel>(output1, 22)(output1, device, out dupl);
            if (hr < 0) return "ERR:DuplicateOutput:0x" + hr.ToString("X8");

            DXGI_OUTDUPL_FRAME_INFO info;
            for (int attempt = 0; attempt < 5; attempt++) {
                hr = Vt<AcquireNextFrameDel>(dupl, 8)(dupl, 1000, out info, out resource);
                if (hr >= 0) {
                    frameAcquired = true;
                    if (info.LastPresentTime == 0 && attempt < 2) {
                        SafeRelease(ref resource);
                        Vt<ReleaseFrameDel>(dupl, 14)(dupl);
                        frameAcquired = false;
                        System.Threading.Thread.Sleep(60);
                        continue;
                    }
                    break;
                }
                if (attempt < 4) System.Threading.Thread.Sleep(60);
            }
            if (!frameAcquired) return "ERR:AcquireNextFrame:0x" + hr.ToString("X8");

            hr = QueryIf(resource, IID_ID3D11Texture2D, out srcTex);
            if (hr < 0) return "ERR:QI_ID3D11Texture2D:0x" + hr.ToString("X8");

            D3D11_TEXTURE2D_DESC desc;
            Vt<GetDescDel>(srcTex, 10)(srcTex, out desc);

            D3D11_TEXTURE2D_DESC sdesc = desc;
            sdesc.MipLevels = 1;
            sdesc.ArraySize = 1;
            sdesc.SampleCount = 1;
            sdesc.SampleQuality = 0;
            sdesc.Usage = 3;
            sdesc.BindFlags = 0;
            sdesc.CPUAccessFlags = 0x20000;
            sdesc.MiscFlags = 0;

            hr = Vt<CreateTexture2DDel>(device, 5)(device, ref sdesc, IntPtr.Zero, out staging);
            if (hr < 0) return "ERR:CreateStagingTex:0x" + hr.ToString("X8");

            Vt<CopyResourceDel>(context, 47)(context, staging, srcTex);
            D3D11_MAPPED_SUBRESOURCE mapped;
            hr = Vt<MapDel>(context, 14)(context, staging, 0, 1, 0, out mapped);
            if (hr < 0) return "ERR:Map:0x" + hr.ToString("X8");

            int w = (int)desc.Width;
            int h = (int)desc.Height;
            using (Bitmap bmp = new Bitmap(w, h, PixelFormat.Format32bppRgb)) {
                BitmapData bd = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppRgb);
                try {
                    byte[] row = new byte[w * 4];
                    for (int y = 0; y < h; y++) {
                        IntPtr srcRow = IntPtr.Add(mapped.pData, (int)(y * mapped.RowPitch));
                        IntPtr dstRow = IntPtr.Add(bd.Scan0, y * bd.Stride);
                        Marshal.Copy(srcRow, row, 0, row.Length);
                        Marshal.Copy(row, 0, dstRow, row.Length);
                    }
                } finally {
                    bmp.UnlockBits(bd);
                    Vt<UnmapDel>(context, 15)(context, staging, 0);
                }
                bmp.Save(outPath, ImageFormat.Png);
                return "OK:" + w + "x" + h + ":dxgi:fmt=" + desc.Format;
            }
        } catch (Exception ex) {
            return "ERR:EXC:" + ex.Message;
        } finally {
            SafeRelease(ref staging);
            SafeRelease(ref srcTex);
            SafeRelease(ref resource);
            if (frameAcquired && dupl != IntPtr.Zero) {
                try { Vt<ReleaseFrameDel>(dupl, 14)(dupl); } catch {}
            }
            SafeRelease(ref dupl);
            SafeRelease(ref context);
            SafeRelease(ref device);
            SafeRelease(ref output1);
            SafeRelease(ref output);
            SafeRelease(ref adapter);
            SafeRelease(ref factory);
        }
    }
}
"@

Add-Type -TypeDefinition $nativeCs -ReferencedAssemblies "System.Drawing"

# --- Telemetry decoder (verified against WRCG.exe 0x140911800 / 0x140910400) ---
function Parse-WrcgTelemetryPacket {
    param([byte[]]$Data)
    if ($null -eq $Data -or $Data.Length -lt 32) { return $null }
    $packetFormat = [BitConverter]::ToUInt16($Data, 0)
    $gameMajor = $Data[2]
    $gameMinor = $Data[3]
    $packetVersion = $Data[4]
    $packetId = $Data[5]
    if ($packetFormat -ne 2021) { return $null }
    $sessionTime = [BitConverter]::ToSingle($Data, 16)
    $frameId = [BitConverter]::ToUInt32($Data, 20)

    $parsed = [ordered]@{
        packet_format = [int]$packetFormat
        game_major = [int]$gameMajor
        game_minor = [int]$gameMinor
        packet_version = [int]$packetVersion
        packet_id = [int]$packetId
        length = $Data.Length
        session_time_s = [math]::Round([double]$sessionTime, 4)
        frame_id = [int64]$frameId
        pos_m = $null
        car0_extra_floats = $null
    }

    # Verified in WRCG.exe: unpacked 32-byte header (0x20), Car[0] starts at 0x20 (60 B stride),
    # total Motion packet = 1448 B (0x5A8 = 32 + 22*60 + 96).
    if ($packetId -eq 0 -and $Data.Length -ge 92) {
        $px = [double][BitConverter]::ToSingle($Data, 0x20)
        $py = [double][BitConverter]::ToSingle($Data, 0x24)
        $pz = [double][BitConverter]::ToSingle($Data, 0x28)
        $parsed.pos_m = @($px, $py, $pz)
        $extras = New-Object double[] 12
        for ($i = 0; $i -lt 12; $i++) {
            $extras[$i] = [math]::Round([double][BitConverter]::ToSingle($Data, 0x2C + ($i * 4)), 5)
        }
        $parsed.car0_extra_floats = $extras
    }
    return $parsed
}

function Get-PngSize {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $img = [System.Drawing.Image]::FromFile($Path)
    try { return [ordered]@{ width = $img.Width; height = $img.Height } } finally { $img.Dispose() }
}

function Set-CfgValue {
    param([string]$Text, [string]$Key, [string]$ValueLiteral)
    $esc = [regex]::Escape($Key)
    $pat = "(?m)^$esc\s*=\s*[^;\r\n]*;"
    $line = "$Key = $ValueLiteral;"
    if ([regex]::IsMatch($Text, $pat)) {
        return [regex]::Replace($Text, $pat, $line)
    }
    return ($Text.TrimEnd() + "`r`n" + $line + "`r`n")
}

function Capture-Frame {
    param([IntPtr]$Hwnd, [string]$OutPath, [string]$Mode)
    if ($Mode -eq "window") {
        return [WrcgCaptureNative]::CaptureWindowClientPng($Hwnd, $OutPath)
    }
    if ($Mode -eq "dxgi") {
        return [WrcgCaptureNative]::CapturePrimaryDxgiPng($OutPath)
    }
    # auto: prefer PrintWindow when WRCG has a visible client rect (DX12 windowed), else DXGI
    $res = [WrcgCaptureNative]::CaptureWindowClientPng($Hwnd, $OutPath)
    if ($res.StartsWith("OK:")) { return $res }
    $res2 = [WrcgCaptureNative]::CapturePrimaryDxgiPng($OutPath)
    if ($res2.StartsWith("OK:")) { return $res2 }
    return "$res | $res2"
}

function Write-ShotlistJson {
    param([string]$OutPath, $Meta, $ShotsList)
    $doc = [ordered]@{
        stage = $Meta.stage
        acr_stage_variant = $Meta.acr_stage_variant
        wrcg_shift_m = $Meta.wrcg_shift_m
        width = $Meta.width
        height = $Meta.height
        hfov_deg = $Meta.hfov_deg
        settle_ms = $Meta.settle_ms
        source = "wrcg-capture-helper (WRC.Telemetry official UDP)"
        shots = $ShotsList
    }
    $json = $doc | ConvertTo-Json -Depth 8
    [System.IO.File]::WriteAllText($OutPath, $json + "`n", (New-Object System.Text.UTF8Encoding($false)))
}

# --- SelfTest mode (no live game needed) ---
if ($SelfTest) {
    $epTest = New-Object System.Net.IPEndPoint([System.Net.IPAddress]::Loopback, 0)
    $rx = New-Object System.Net.Sockets.UdpClient($epTest)
    $rx.Client.ReceiveTimeout = 2000
    $port = ([System.Net.IPEndPoint]$rx.Client.LocalEndPoint).Port
    $tx = New-Object System.Net.Sockets.UdpClient
    try {
        $pkt = New-Object byte[] 1448
        [Array]::Copy([BitConverter]::GetBytes([uint16]2021), 0, $pkt, 0, 2)
        $pkt[2] = 1; $pkt[3] = 13; $pkt[4] = 1; $pkt[5] = 0
        [Array]::Copy([BitConverter]::GetBytes([single]12.5), 0, $pkt, 16, 4)
        [Array]::Copy([BitConverter]::GetBytes([uint32]777), 0, $pkt, 20, 4)
        $pkt[24] = 0; $pkt[25] = 255
        [Array]::Copy([BitConverter]::GetBytes([single]-1492.25), 0, $pkt, 0x20, 4)
        [Array]::Copy([BitConverter]::GetBytes([single]1524.50), 0, $pkt, 0x24, 4)
        [Array]::Copy([BitConverter]::GetBytes([single]422.75), 0, $pkt, 0x28, 4)
        [void]$tx.Send($pkt, $pkt.Length, "127.0.0.1", $port)

        $any = New-Object System.Net.IPEndPoint([System.Net.IPAddress]::Any, 0)
        $raw = $rx.Receive([ref]$any)
        $dec = Parse-WrcgTelemetryPacket -Data $raw
        if ($null -eq $dec -or $dec.length -ne 1448 -or $dec.packet_id -ne 0) {
            throw "SelfTest failed: unexpected decoded packet"
        }
        if ([math]::Abs($dec.pos_m[0] - (-1492.25)) -gt 1e-4 -or
            [math]::Abs($dec.pos_m[1] - 1524.50) -gt 1e-4 -or
            [math]::Abs($dec.pos_m[2] - 422.75) -gt 1e-4) {
            throw "SelfTest failed: XYZ mismatch $($dec.pos_m -join ',')"
        }
        Write-Host ("SELFTEST OK: native capture compiled, UDP loopback 1448B decoded pos=({0}, {1}, {2}) frame={3} t={4}s" -f $dec.pos_m[0], $dec.pos_m[1], $dec.pos_m[2], $dec.frame_id, $dec.session_time_s)
        exit 0
    } finally {
        $tx.Close()
        $rx.Close()
    }
}

# --- Main ---
$outFull = [System.IO.Path]::GetFullPath($OutDir)
New-Item -ItemType Directory -Path $outFull -Force | Out-Null

# Load optional template metadata (so shotlist.json plugs directly into tools\acr-autocam.ps1)
$meta = [ordered]@{
    stage = $Stage
    acr_stage_variant = $AcrStageVariant
    wrcg_shift_m = @([double]$WrcgShiftM[0], [double]$WrcgShiftM[1], [double]$WrcgShiftM[2])
    width = 1920
    height = 1080
    hfov_deg = $HfovDeg
    settle_ms = $SettleMs
}
if ($ShotlistTemplate -ne "") {
    if (-not (Test-Path -LiteralPath $ShotlistTemplate)) { throw "ShotlistTemplate not found: $ShotlistTemplate" }
    $tpl = Get-Content -LiteralPath $ShotlistTemplate -Raw | ConvertFrom-Json
    $meta.stage = [string]$tpl.stage
    $meta.acr_stage_variant = [string]$tpl.acr_stage_variant
    $meta.wrcg_shift_m = @([double]$tpl.wrcg_shift_m[0], [double]$tpl.wrcg_shift_m[1], [double]$tpl.wrcg_shift_m[2])
    if ($null -ne $tpl.width) { $meta.width = [int]$tpl.width }
    if ($null -ne $tpl.height) { $meta.height = [int]$tpl.height }
    if ($null -ne $tpl.hfov_deg) { $meta.hfov_deg = [double]$tpl.hfov_deg }
    if ($null -ne $tpl.settle_ms) { $meta.settle_ms = [int]$tpl.settle_ms }
}

$needCfgEdit = $EnableTelemetry -or $Windowed -or $CleanImage -or $UncapPhotoCam
$origCfgBytes = $null
$origCfgHash = $null
$cfgModified = $false
$launchedPid = $null
$udp = $null

try {
    $existing = @(Get-Process -Name "WRCG" -ErrorAction SilentlyContinue)
    if ($Launch -and $existing.Count -gt 0 -and -not $AttachExisting) {
        throw "WRCG.exe is already running (PID=$($existing[0].Id)). Pass -AttachExisting to attach without relaunching."
    }

    if ($needCfgEdit) {
        if (-not (Test-Path -LiteralPath $UserSettingsPath)) {
            throw "UserSettings.cfg not found: $UserSettingsPath"
        }
        $origCfgBytes = [System.IO.File]::ReadAllBytes($UserSettingsPath)
        $origCfgHash = (Get-FileHash -LiteralPath $UserSettingsPath -Algorithm SHA256).Hash
        $cfgText = [System.Text.Encoding]::UTF8.GetString($origCfgBytes)

        if ($EnableTelemetry) {
            $cfgText = Set-CfgValue $cfgText "WRC.Telemetry.EnableTelemetry" "true"
            $cfgText = Set-CfgValue $cfgText "WRC.Telemetry.TelemetryAdress" "`"$TelemetryAddress`""
            $cfgText = Set-CfgValue $cfgText "WRC.Telemetry.TelemetryPort" "$TelemetryPort"
            $cfgText = Set-CfgValue $cfgText "WRC.Telemetry.TelemetryRate" "$TelemetryRate"
        }
        if ($Windowed) {
            $cfgText = Set-CfgValue $cfgText "Engine.Device.ScreenMode" "`"Windowed`""
        }
        if ($CleanImage) {
            $cfgText = Set-CfgValue $cfgText "Engine.Renderer.MotionBlur.Enable" "false"
            $cfgText = Set-CfgValue $cfgText "Engine.Renderer.Dof.DOFEnabled" "false"
        }
        if ($UncapPhotoCam) {
            $cfgText = Set-CfgValue $cfgText "WRC.PhotoCam.UseLimits" "false"
            $cfgText = Set-CfgValue $cfgText "WRC.PhotoCam.ZLimit" "1000"
            $cfgText = Set-CfgValue $cfgText "WRC.PhotoCam.XYLimit" "5000"
        }

        [System.IO.File]::WriteAllText($UserSettingsPath, $cfgText, (New-Object System.Text.UTF8Encoding($false)))
        $cfgModified = $true
        Write-Host "Updated UserSettings.cfg (backup SHA256=$origCfgHash). Will restore on exit unless -KeepConfig."
    }

    # Bind official WRC.Telemetry UDP listener (unless SingleShot only)
    if ($SingleShot -eq "") {
        $udp = New-Object System.Net.Sockets.UdpClient
        $udp.Client.SetSocketOption([System.Net.Sockets.SocketOptionLevel]::Socket, [System.Net.Sockets.SocketOptionName]::ReuseAddress, $true)
        $udp.Client.Bind((New-Object System.Net.IPEndPoint([System.Net.IPAddress]::Parse($TelemetryAddress), $TelemetryPort)))
        $udp.Client.ReceiveTimeout = 25
        Write-Host "Listening for official WRC.Telemetry UDP on ${TelemetryAddress}:${TelemetryPort}"
    }

    $wrcgProc = $null
    if ($Launch -and $existing.Count -eq 0) {
        Write-Host "Launching WRCG via plain zero-arg steam://rungameid/1953520 (no CLI args, zero popups)..."
        Start-Process -FilePath "steam://rungameid/1953520" | Out-Null
        $dl = (Get-Date).AddSeconds($LaunchTimeoutSec)
        while ((Get-Date) -lt $dl) {
            $p = Get-Process -Name "WRCG" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($p -and $p.MainWindowHandle -ne [IntPtr]::Zero) {
                $wrcgProc = $p
                $launchedPid = $p.Id
                break
            }
            Start-Sleep -Milliseconds 400
        }
        if ($null -eq $wrcgProc) { throw "WRCG.exe did not open a window within ${LaunchTimeoutSec}s." }
    } else {
        $wrcgProc = Get-Process -Name "WRCG" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $wrcgProc) {
            Write-Host "Waiting for WRCG.exe to start (or pass -Launch)..."
            $dl = (Get-Date).AddSeconds($LaunchTimeoutSec)
            while ((Get-Date) -lt $dl) {
                $p = Get-Process -Name "WRCG" -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($p -and $p.MainWindowHandle -ne [IntPtr]::Zero) { $wrcgProc = $p; break }
                Start-Sleep -Milliseconds 400
            }
        }
        if ($null -eq $wrcgProc) { throw "No running WRCG.exe found." }
    }
    Write-Host "Attached to WRCG.exe PID=$($wrcgProc.Id) HWND=$($wrcgProc.MainWindowHandle)"

    if ($SingleShot -ne "") {
        $fullShot = [System.IO.Path]::GetFullPath($SingleShot)
        $res = Capture-Frame -Hwnd $wrcgProc.MainWindowHandle -OutPath $fullShot -Mode $CaptureMode
        Write-Host "SINGLE SHOT: $res -> $fullShot"
        if (-not $res.StartsWith("OK:")) { exit 1 }
        exit 0
    }

    Write-Host "Ready! Load any stage in WRCG and press F9 to capture PNG + telemetry pose, F10 to finish & write shotlist.json."
    $shots = New-Object System.Collections.ArrayList
    $shotIndex = 0
    $prevCapDown = $false
    $prevQuitDown = $false
    $latestMotion = $null
    $prevMotionPos = $null
    $headingVec = @(1.0, 0.0, 0.0)
    $pktCount = 0
    $motionPktCount = 0
    $savedSampleHex = $false
    $ep = New-Object System.Net.IPEndPoint([System.Net.IPAddress]::Any, 0)

    while ($true) {
        if ($wrcgProc.HasExited) {
            Write-Host "WRCG.exe exited; finishing session."
            break
        }

        # Drain available UDP packets (non-blocking via ReceiveTimeout=25ms)
        for ($drain = 0; $drain -lt 10; $drain++) {
            try {
                $raw = $udp.Receive([ref]$ep)
                $pktCount++
                $dec = Parse-WrcgTelemetryPacket -Data $raw
                if ($null -ne $dec -and $dec.packet_id -eq 0 -and $null -ne $dec.pos_m) {
                    $motionPktCount++
                    if (-not $savedSampleHex) {
                        $savedSampleHex = $true
                        $sampleHex = ($raw | Select-Object -First 128 | ForEach-Object { $_.ToString("X2") }) -join " "
                        $sampleDoc = [ordered]@{
                            packet_length = $raw.Length
                            decoded = $dec
                            first_128_bytes_hex = $sampleHex
                        }
                        [System.IO.File]::WriteAllText((Join-Path $outFull "telemetry_sample.json"), ($sampleDoc | ConvertTo-Json -Depth 6) + "`n", (New-Object System.Text.UTF8Encoding($false)))
                        Write-Host "Recorded first WRC.Telemetry Motion packet sample (len=$($raw.Length) B) -> telemetry_sample.json"
                    }
                    if ($null -ne $prevMotionPos) {
                        $dx = $dec.pos_m[0] - $prevMotionPos[0]
                        $dy = $dec.pos_m[1] - $prevMotionPos[1]
                        $dz = $dec.pos_m[2] - $prevMotionPos[2]
                        $dist = [math]::Sqrt($dx * $dx + $dy * $dy + $dz * $dz)
                        if ($dist -ge 0.25) {
                            $headingVec = @($dx / $dist, $dy / $dist, $dz / $dist)
                            $prevMotionPos = $dec.pos_m
                        }
                    } else {
                        $prevMotionPos = $dec.pos_m
                    }
                    $latestMotion = $dec
                }
            } catch [System.Net.Sockets.SocketException] {
                break
            }
        }

        $capDown = (([WrcgCaptureNative]::GetAsyncKeyState($CaptureKeyVk)) -band 0x8000) -ne 0
        $quitDown = (([WrcgCaptureNative]::GetAsyncKeyState($QuitKeyVk)) -band 0x8000) -ne 0

        if ($capDown -and -not $prevCapDown) {
            $shotIndex++
            $id = ("wrcg_{0:D2}" -f $shotIndex)
            $pngPath = Join-Path $outFull ($id + ".png")
            $capRes = Capture-Frame -Hwnd $wrcgProc.MainWindowHandle -OutPath $pngPath -Mode $CaptureMode
            $sz = Get-PngSize -Path $pngPath
            if ($sz) {
                $meta.width = $sz.width
                $meta.height = $sz.height
            }

            $posOut = if ($latestMotion) { @([math]::Round($latestMotion.pos_m[0], 3), [math]::Round($latestMotion.pos_m[1], 3), [math]::Round($latestMotion.pos_m[2], 3)) } else { $null }
            $lookOut = if ($latestMotion) {
                @(
                    [math]::Round($latestMotion.pos_m[0] + ($headingVec[0] * 20.0), 3),
                    [math]::Round($latestMotion.pos_m[1] + ($headingVec[1] * 20.0), 3),
                    [math]::Round($latestMotion.pos_m[2] + ($headingVec[2] * 20.0), 3)
                )
            } else { $null }

            $entry = [ordered]@{
                id = $id
                description = "Manual WRCG capture #$shotIndex"
                wrcg_pos_m = $posOut
                wrcg_look_at_m = $lookOut
                capture_method = $capRes
                png_file = ($id + ".png")
                captured_utc = [DateTimeOffset]::UtcNow.ToString("o")
                telemetry_frame_id = if ($latestMotion) { $latestMotion.frame_id } else { $null }
                telemetry_session_time_s = if ($latestMotion) { $latestMotion.session_time_s } else { $null }
            }
            [void]$shots.Add($entry)
            $slPath = Join-Path $outFull "shotlist.json"
            Write-ShotlistJson -OutPath $slPath -Meta $meta -ShotsList $shots
            Write-Host ("CAPTURED {0}: {1} | pos={2} | packets={3} (motion={4})" -f $id, $capRes, $(if ($posOut) { $posOut -join "," } else { "NO_TELEMETRY_YET" }), $pktCount, $motionPktCount)
        }

        if ($quitDown -and -not $prevQuitDown) {
            Write-Host "F10 pressed; finalizing shotlist.json ($($shots.Count) shots, $pktCount UDP packets, $motionPktCount Motion packets)."
            break
        }

        $prevCapDown = $capDown
        $prevQuitDown = $quitDown
        Start-Sleep -Milliseconds 30
    }

    $finalSl = Join-Path $outFull "shotlist.json"
    Write-ShotlistJson -OutPath $finalSl -Meta $meta -ShotsList $shots
    Write-Host "Wrote $finalSl ($($shots.Count) shots)."
} finally {
    if ($null -ne $udp) { $udp.Close() }
    if ($CloseLaunchedOnExit -and $null -ne $launchedPid) {
        $p = Get-Process -Id $launchedPid -ErrorAction SilentlyContinue
        if ($p) {
            [void]$p.CloseMainWindow()
            Start-Sleep -Seconds 3
            if (-not $p.HasExited) { $p | Stop-Process -Force -ErrorAction SilentlyContinue }
        }
    }
    if ($cfgModified -and -not $KeepConfig -and $null -ne $origCfgBytes) {
        [System.IO.File]::WriteAllBytes($UserSettingsPath, $origCfgBytes)
        $restoredHash = (Get-FileHash -LiteralPath $UserSettingsPath -Algorithm SHA256).Hash
        if ($restoredHash -ne $origCfgHash) {
            throw "CRITICAL: UserSettings.cfg restore hash mismatch! expected=$origCfgHash got=$restoredHash"
        }
        Write-Host "Restored UserSettings.cfg cleanly (SHA256=$restoredHash)."
    }
}
