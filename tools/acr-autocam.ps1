<#
.SYNOPSIS
    Automated Assetto Corsa Rally camera teleport + batch screenshot runner.

.DESCRIPTION
    Drives the AcrAutoCam UE4SS mod via %LOCALAPPDATA%\AcrLauncher\autocam_cmd.txt
    and autocam_ack.txt, reusing AcrQuickLaunch to boot any stage once, teleport an
    untethered ACameraActor across every shot in -Shotlist, wait settle_ms, verify
    readback coordinates (zero tether/snapback), and save lossless PNGs plus
    capture_manifest.json.

    Checks UE5.6 Shipping screenshot commands (SHOT, HighResShot, ToolsUtilities)
    first; if none produce a file, captures directly via DXGI Desktop Duplication
    (works in exclusive fullscreen DX12 as well as borderless/windowed).

    Refuses to start if acr.exe or WRCG.exe is already running so it never kills
    a user's active game session. Pass -AllowAlongsideWrcg to permit running
    alongside an active WRCG.exe (never killing or touching it); acr.exe is
    always blocked if already running.
#>
[CmdletBinding()]
param(
    [string]$Shotlist = "work\autocam\shotlist_jp_test.json",
    [string]$OutDir = "work\autocam\test_acr",
    [string]$Car = "",
    [string]$AcrBin = "C:\Program Files (x86)\Steam\steamapps\common\Assetto Corsa Rally\acr\Binaries\Win64",
    [string]$SteamAppId = "3917090",
    [ValidateSet("auto", "shot", "highres", "tools_coords", "tools_shot", "dxgi")]
    [string]$SnapMethod = "auto",
    [switch]$FullTex,
    [switch]$Windowed,
    [int]$BootTimeoutSec = 120,
    [int]$CmdTimeoutSec = 20,
    [int]$QuitGraceSec = 15,
    [switch]$ResizeToShotlist,
    [switch]$AllowAlongsideWrcg,
    [int]$SettleMs = 4000
)

$ErrorActionPreference = "Stop"

# --- DXGI Desktop Duplication lossless PNG capture helper ---
$dxgiCs = @"
using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public static class AcrDxgiCapture {
    private static readonly Guid IID_IDXGIFactory1 = new Guid("770aae78-f26f-4dba-a829-253c83d1b387");
    private static readonly Guid IID_IDXGIOutput1  = new Guid("00cddea8-939b-4b83-a340-a685226666cc");
    private static readonly Guid IID_ID3D11Texture2D = new Guid("6f15aaf2-d208-4e89-9ab4-489535d34f9c");

    [DllImport("dxgi.dll", ExactSpelling = true)]
    private static extern int CreateDXGIFactory1(ref Guid riid, out IntPtr ppFactory);

    [DllImport("d3d11.dll", ExactSpelling = true)]
    private static extern int D3D11CreateDevice(
        IntPtr pAdapter,
        int DriverType,
        IntPtr Software,
        uint Flags,
        IntPtr pFeatureLevels,
        uint FeatureLevels,
        uint SDKVersion,
        out IntPtr ppDevice,
        out int pFeatureLevel,
        out IntPtr ppImmediateContext);

    [StructLayout(LayoutKind.Sequential)]
    private struct D3D11_TEXTURE2D_DESC {
        public uint Width;
        public uint Height;
        public uint MipLevels;
        public uint ArraySize;
        public uint Format;
        public uint SampleCount;
        public uint SampleQuality;
        public uint Usage;
        public uint BindFlags;
        public uint CPUAccessFlags;
        public uint MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct D3D11_MAPPED_SUBRESOURCE {
        public IntPtr pData;
        public uint RowPitch;
        public uint DepthPitch;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DXGI_OUTDUPL_FRAME_INFO {
        public long LastPresentTime;
        public long LastMouseUpdateTime;
        public uint AccumulatedFrames;
        public int RectsCoalesced;
        public int ProtectedContentMaskedOut;
        public int PointerX;
        public int PointerY;
        public int PointerVisible;
        public uint TotalMetadataBufferSize;
        public uint PointerShapeBufferSize;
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

    public static string CapturePrimaryPng(string outPath, int targetW, int targetH) {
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
            // D3D_DRIVER_TYPE_UNKNOWN = 0 when passing adapter, D3D11_SDK_VERSION = 7, BGRA_SUPPORT = 0x20
            hr = D3D11CreateDevice(adapter, 0, IntPtr.Zero, 0x20, IntPtr.Zero, 0, 7, out device, out fl, out context);
            if (hr < 0) return "ERR:D3D11CreateDevice:0x" + hr.ToString("X8");

            hr = QueryIf(output, IID_IDXGIOutput1, out output1);
            if (hr < 0) return "ERR:QI_IDXGIOutput1:0x" + hr.ToString("X8");

            // IDXGIOutput1::DuplicateOutput is vtable slot 22
            hr = Vt<DuplicateOutputDel>(output1, 22)(output1, device, out dupl);
            if (hr < 0) return "ERR:DuplicateOutput:0x" + hr.ToString("X8");

            // Give the compositor one short tick to present a fresh frame if needed.
            DXGI_OUTDUPL_FRAME_INFO info;
            for (int attempt = 0; attempt < 5; attempt++) {
                hr = Vt<AcquireNextFrameDel>(dupl, 8)(dupl, 1000, out info, out resource);
                if (hr >= 0) {
                    frameAcquired = true;
                    // Skip the initial duplicate frame if LastPresentTime == 0 on first attempt.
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
            sdesc.Usage = 3; // D3D11_USAGE_STAGING
            sdesc.BindFlags = 0;
            sdesc.CPUAccessFlags = 0x20000; // D3D11_CPU_ACCESS_READ
            sdesc.MiscFlags = 0;

            hr = Vt<CreateTexture2DDel>(device, 5)(device, ref sdesc, IntPtr.Zero, out staging);
            if (hr < 0) return "ERR:CreateStagingTex:0x" + hr.ToString("X8");

            // ID3D11DeviceContext::CopyResource = 47, Map = 14, Unmap = 15
            Vt<CopyResourceDel>(context, 47)(context, staging, srcTex);

            D3D11_MAPPED_SUBRESOURCE mapped;
            hr = Vt<MapDel>(context, 14)(context, staging, 0, 1, 0, out mapped); // D3D11_MAP_READ = 1
            if (hr < 0) return "ERR:Map:0x" + hr.ToString("X8");

            int w = (int)desc.Width;
            int h = (int)desc.Height;
            Bitmap bmp = new Bitmap(w, h, PixelFormat.Format32bppRgb);
            try {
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

                if (targetW > 0 && targetH > 0 && (w != targetW || h != targetH)) {
                    using (Bitmap resized = new Bitmap(targetW, targetH, PixelFormat.Format32bppRgb)) {
                        using (Graphics g = Graphics.FromImage(resized)) {
                            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                            g.DrawImage(bmp, 0, 0, targetW, targetH);
                        }
                        resized.Save(outPath, ImageFormat.Png);
                        return "OK:" + targetW + "x" + targetH + ":src=" + w + "x" + h + ":fmt=" + desc.Format;
                    }
                }
                bmp.Save(outPath, ImageFormat.Png);
                return "OK:" + w + "x" + h + ":fmt=" + desc.Format;
            } finally {
                bmp.Dispose();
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

Add-Type -TypeDefinition $dxgiCs -ReferencedAssemblies "System.Drawing"

# --- helpers ---------------------------------------------------------------

function Log-Step {
    param([string]$Msg)
    $elapsed = ((Get-Date) - $script:RunStart).TotalSeconds
    Write-Host ("[{0,6:F1}s] {1}" -f $elapsed, $Msg)
}

function Read-SharedText {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return "" }
    try {
        $fs = [System.IO.FileStream]::new($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, ([System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete))
        try {
            $sr = [System.IO.StreamReader]::new($fs, [System.Text.Encoding]::UTF8, $true)
            try { return $sr.ReadToEnd() } finally { $sr.Dispose() }
        } finally { $fs.Dispose() }
    } catch { return "" }
}

function Write-AtomicFile {
    param([string]$Path, [string]$Text)
    $tmp = $Path + ".tmp"
    [System.IO.File]::WriteAllText($tmp, $Text, [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}

function Parse-KvTokens {
    param([string]$Line)
    $parts = $Line.Trim() -split '\s+'
    $res = [ordered]@{
        seq = if ($parts.Length -ge 1) { [int]$parts[0] } else { -1 }
        status = if ($parts.Length -ge 2) { $parts[1] } else { "" }
        verb = if ($parts.Length -ge 3) { $parts[2] } else { "" }
        kv = @{}
    }
    for ($i = 3; $i -lt $parts.Length; $i++) {
        $idx = $parts[$i].IndexOf('=')
        if ($idx -gt 0) {
            $k = $parts[$i].Substring(0, $idx)
            $v = $parts[$i].Substring($idx + 1)
            $res.kv[$k] = $v
        }
    }
    return $res
}

function Parse-Vec3 {
    param([string]$Text)
    if ([string]::IsNullOrEmpty($Text) -or $Text -eq "nil" -or $Text -eq "err") { return $null }
    $p = $Text -split ','
    if ($p.Length -ne 3) { return $null }
    $inv = [System.Globalization.CultureInfo]::InvariantCulture
    return @([double]::Parse($p[0], $inv), [double]::Parse($p[1], $inv), [double]::Parse($p[2], $inv))
}

function Send-AutoCamCmd {
    param([string]$Verb, [string]$ArgsText = "", [int]$TimeoutSec = $CmdTimeoutSec)
    $script:Seq++
    $seq = $script:Seq
    $line = "$seq $Verb"
    if ($ArgsText -ne "") { $line = "$line $ArgsText" }
    Write-AtomicFile -Path $script:CmdPath -Text ($line + "`n")
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $acrAlive = @(Get-Process -Name "acr" -ErrorAction SilentlyContinue | Where-Object { $script:PreAcrIds -notcontains $_.Id })
        if ($Verb -ne "WAIT_READY" -and $acrAlive.Count -eq 0) {
            throw "acr.exe exited unexpectedly while waiting for ack to: $line"
        }
        $ackRaw = Read-SharedText -Path $script:AckPath
        if ($ackRaw -ne "") {
            $firstLine = ($ackRaw -split "\r?\n" | Where-Object { $_.Trim() -ne "" } | Select-Object -First 1)
            if ($firstLine) {
                $parsed = Parse-KvTokens -Line $firstLine
                if ($parsed.seq -eq $seq) {
                    return $parsed
                }
            }
        }
        Start-Sleep -Milliseconds 120
    }
    throw "Timed out after ${TimeoutSec}s waiting for ack to: $line"
}

function Convert-WrcgPoseToUe5 {
    param($Shot, [double[]]$ShiftM, [double]$DefaultHfov)
    $pos = @([double]$Shot.wrcg_pos_m[0], [double]$Shot.wrcg_pos_m[1], [double]$Shot.wrcg_pos_m[2])
    $xUe = ($pos[0] - $ShiftM[0]) * 100.0
    $yUe = -($pos[1] - $ShiftM[1]) * 100.0
    $zUe = ($pos[2] - $ShiftM[2]) * 100.0

    $pitch = 0.0
    $yaw = 0.0
    $roll = 0.0

    if ($null -ne $Shot.wrcg_look_at_m) {
        $tx = ([double]$Shot.wrcg_look_at_m[0] - $ShiftM[0]) * 100.0
        $ty = -([double]$Shot.wrcg_look_at_m[1] - $ShiftM[1]) * 100.0
        $tz = ([double]$Shot.wrcg_look_at_m[2] - $ShiftM[2]) * 100.0
        $dx = $tx - $xUe
        $dy = $ty - $yUe
        $dz = $tz - $zUe
        $len = [math]::Sqrt($dx * $dx + $dy * $dy + $dz * $dz)
        if ($len -lt 1e-6) { throw "Shot $($Shot.id): wrcg_look_at_m equals wrcg_pos_m" }
        $fz = [math]::Max(-1.0, [math]::Min(1.0, $dz / $len))
        $pitch = [math]::Asin($fz) * (180.0 / [math]::PI)
        $yaw = [math]::Atan2($dy, $dx) * (180.0 / [math]::PI)
        $roll = 0.0
    } elseif ($null -ne $Shot.wrcg_pyr_deg) {
        # Equivalent Euler sign rule: Pitch_ue = +pitch_nose_up, Yaw_ue = -yaw_ccw, Roll_ue = +roll_rwd
        $pitch = [double]$Shot.wrcg_pyr_deg[0]
        $yaw = -[double]$Shot.wrcg_pyr_deg[1]
        $roll = [double]$Shot.wrcg_pyr_deg[2]
    } else {
        throw "Shot $($Shot.id): must specify wrcg_look_at_m or wrcg_pyr_deg"
    }

    $hfov = if ($null -ne $Shot.hfov_deg) { [double]$Shot.hfov_deg } else { $DefaultHfov }
    return [ordered]@{
        x_cm = $xUe
        y_cm = $yUe
        z_cm = $zUe
        pitch_deg = $pitch
        yaw_deg = $yaw
        roll_deg = $roll
        hfov_deg = $hfov
    }
}

function Normalize-AngleDelta {
    param([double]$A, [double]$B)
    $d = ($A - $B) % 360.0
    if ($d -gt 180.0) { $d -= 360.0 }
    if ($d -lt -180.0) { $d += 360.0 }
    return $d
}

function Snapshot-Files {
    param([string]$Root)
    $map = @{}
    if (Test-Path -LiteralPath $Root) {
        foreach ($f in @(Get-ChildItem -LiteralPath $Root -File -Recurse -ErrorAction SilentlyContinue)) {
            $map[$f.FullName] = $f.LastWriteTimeUtc.Ticks
        }
    }
    return $map
}

function Find-NewScreenshotFile {
    param([string]$Root, [hashtable]$Before, [int]$WaitMs = 1500)
    $deadline = (Get-Date).AddMilliseconds($WaitMs)
    while ((Get-Date) -lt $deadline) {
        if (Test-Path -LiteralPath $Root) {
            $hits = @(Get-ChildItem -LiteralPath $Root -File -Recurse -ErrorAction SilentlyContinue |
                Where-Object {
                    ($_.Extension -match '\.(png|jpg|jpeg|bmp)$') -and
                    ((-not $Before.ContainsKey($_.FullName)) -or ($_.LastWriteTimeUtc.Ticks -gt $Before[$_.FullName]))
                } |
                Sort-Object LastWriteTimeUtc -Descending)
            if ($hits.Count -gt 0) {
                $cand = $hits[0]
                if ($cand.Length -gt 1024) {
                    Start-Sleep -Milliseconds 150
                    return $cand.FullName
                }
            }
        }
        Start-Sleep -Milliseconds 100
    }
    return $null
}

function Capture-GdiFallback {
    param([string]$OutPath, [int]$TargetW, [int]$TargetH)
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object System.Drawing.Bitmap($b.Width, $b.Height)
    try {
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        try {
            $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
        } finally { $g.Dispose() }
        if ($TargetW -gt 0 -and $TargetH -gt 0 -and ($b.Width -ne $TargetW -or $b.Height -ne $TargetH)) {
            $res = New-Object System.Drawing.Bitmap($TargetW, $TargetH)
            try {
                $g2 = [System.Drawing.Graphics]::FromImage($res)
                try {
                    $g2.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                    $g2.DrawImage($bmp, 0, 0, $TargetW, $TargetH)
                } finally { $g2.Dispose() }
                $res.Save($OutPath, [System.Drawing.Imaging.ImageFormat]::Png)
            } finally { $res.Dispose() }
            return "OK:${TargetW}x${TargetH}:src=$($b.Width)x$($b.Height):gdi"
        }
        $bmp.Save($OutPath, [System.Drawing.Imaging.ImageFormat]::Png)
        return "OK:$($b.Width)x$($b.Height):gdi"
    } finally { $bmp.Dispose() }
}

function Get-PngSize {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    Add-Type -AssemblyName System.Drawing
    $img = [System.Drawing.Image]::FromFile($Path)
    try { return [ordered]@{ width = $img.Width; height = $img.Height } } finally { $img.Dispose() }
}

# --- main ------------------------------------------------------------------

$script:RunStart = Get-Date
$script:Seq = 0
$launcherDir = Join-Path $env:LOCALAPPDATA "AcrLauncher"
$crashDir = Join-Path $env:LOCALAPPDATA "acr\Saved\Crashes"
$shotsDir = Join-Path $env:LOCALAPPDATA "acr\Saved\Screenshots"
$script:CmdPath = Join-Path $launcherDir "autocam_cmd.txt"
$script:AckPath = Join-Path $launcherDir "autocam_ack.txt"
$qlReqPath = Join-Path $launcherDir "quicklaunch.txt"
$script:PreAcrIds = @()
$createdTs = 0
$launchedAcrPid = $null
$manifest = $null
$exitCode = 1

try {
    # 1. Preflight: never kill user's active game!
    $gameNames = if ($AllowAlongsideWrcg) { @("acr") } else { @("acr", "WRCG") }
    $existingGames = @(Get-Process -Name $gameNames -ErrorAction SilentlyContinue)
    if ($existingGames.Count -gt 0) {
        $desc = ($existingGames | ForEach-Object { "$($_.Name):$($_.Id)" }) -join ", "
        Log-Step "PREFLIGHT BLOCKED: game already running ($desc). Stopping without touching it."
        exit 5
    }
    if ($AllowAlongsideWrcg) {
        $wrcgRunning = @(Get-Process -Name "WRCG" -ErrorAction SilentlyContinue)
        if ($wrcgRunning.Count -gt 0) {
            $wdesc = ($wrcgRunning | ForEach-Object { "$($_.Name):$($_.Id)" }) -join ", "
            Log-Step "AllowAlongsideWrcg active: continuing without touching running $wdesc."
        }
    }
    if (-not (Test-Path -LiteralPath $Shotlist)) {
        throw "Shotlist not found: $Shotlist"
    }
    $cfg = Get-Content -LiteralPath $Shotlist -Raw | ConvertFrom-Json
    $stageVariant = [string]$cfg.acr_stage_variant
    $shiftM = @([double]$cfg.wrcg_shift_m[0], [double]$cfg.wrcg_shift_m[1], [double]$cfg.wrcg_shift_m[2])
    $reqW = [int]$cfg.width
    $reqH = [int]$cfg.height
    $defaultHfov = [double]$cfg.hfov_deg
    $settleMs = if ($SettleMs -gt 0) { $SettleMs } elseif ($null -ne $cfg.settle_ms) { [int]$cfg.settle_ms } else { 4000 }
    $shots = @($cfg.shots)
    if ($shots.Count -eq 0) { throw "Shotlist contains zero shots." }

    $outFull = [System.IO.Path]::GetFullPath($OutDir)
    if (-not (Test-Path -LiteralPath $outFull)) {
        New-Item -ItemType Directory -Path $outFull -Force | Out-Null
    }
    if (-not (Test-Path -LiteralPath $launcherDir)) {
        New-Item -ItemType Directory -Path $launcherDir -Force | Out-Null
    }

    $crashBefore = @{}
    if (Test-Path -LiteralPath $crashDir) {
        foreach ($d in @(Get-ChildItem -LiteralPath $crashDir -Directory -ErrorAction SilentlyContinue)) {
            $crashBefore[$d.Name] = $true
        }
    }
    $ueShotsBefore = Snapshot-Files -Root $shotsDir

    # Verify AcrAutoCam mod is installed.
    $modMain = Join-Path $AcrBin "ue4ss\Mods\AcrAutoCam\Scripts\main.lua"
    $modEnabled = Join-Path $AcrBin "ue4ss\Mods\AcrAutoCam\enabled.txt"
    if (-not (Test-Path -LiteralPath $modMain) -or -not (Test-Path -LiteralPath $modEnabled)) {
        throw "AcrAutoCam mod not installed under $AcrBin\ue4ss\Mods\AcrAutoCam"
    }

    # 2. Arm AcrAutoCam (0 WAIT_READY) BEFORE launch so it wakes up on this session only!
    Remove-Item -LiteralPath $script:AckPath -Force -ErrorAction SilentlyContinue
    Write-AtomicFile -Path $script:CmdPath -Text "0 WAIT_READY`n"

    # Write AcrQuickLaunch request.
    $qlLines = New-Object System.Collections.ArrayList
    if ($Car -ne "") { [void]$qlLines.Add("car=$Car") }
    [void]$qlLines.Add("stage=$stageVariant")
    $createdTs = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    [void]$qlLines.Add("created=$createdTs")
    [void]$qlLines.Add("skip_splash=1")
    [void]$qlLines.Add("quit_on_exit=1")
    [System.IO.File]::WriteAllText($qlReqPath, (($qlLines.ToArray() -join "`n") + "`n"), [System.Text.UTF8Encoding]::new($false))
    Log-Step "Armed AcrAutoCam (0 WAIT_READY) + quicklaunch stage=$stageVariant shots=$($shots.Count) settle=${settleMs}ms"

    # 3. Launch ACR once via Steam.
    $steam = @(Get-Process -Name "steam" -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($Windowed -and $steam.Count -gt 0 -and $steam[0].Path) {
        Start-Process -FilePath $steam[0].Path -ArgumentList @("-applaunch", $SteamAppId, "-windowed", "-ResX=$reqW", "-ResY=$reqH") | Out-Null
        Log-Step "Launched Steam applaunch $SteamAppId -windowed -ResX=$reqW -ResY=$reqH"
    } else {
        Start-Process -FilePath "steam://rungameid/$SteamAppId" | Out-Null
        Log-Step "Launched steam://rungameid/$SteamAppId"
    }

    # Wait for WAIT_READY ack (seq 0).
    $readyAck = $null
    $bootDeadline = (Get-Date).AddSeconds($BootTimeoutSec)
    while ((Get-Date) -lt $bootDeadline) {
        $procs = @(Get-Process -Name "acr" -ErrorAction SilentlyContinue)
        if ($procs.Count -gt 0 -and $null -eq $launchedAcrPid) {
            $launchedAcrPid = $procs[0].Id
            Log-Step "acr.exe running (pid $launchedAcrPid)"
        }
        if (Test-Path -LiteralPath $crashDir) {
            $newCrashes = @(Get-ChildItem -LiteralPath $crashDir -Directory -ErrorAction SilentlyContinue | Where-Object { -not $crashBefore.ContainsKey($_.Name) })
            if ($newCrashes.Count -gt 0) {
                throw "ACR crashed during boot: $($newCrashes[0].Name)"
            }
        }
        $ackRaw = Read-SharedText -Path $script:AckPath
        if ($ackRaw -ne "") {
            $firstLine = ($ackRaw -split "\r?\n" | Where-Object { $_.Trim() -ne "" } | Select-Object -First 1)
            if ($firstLine) {
                $p = Parse-KvTokens -Line $firstLine
                if ($p.seq -eq 0 -and $p.verb -eq "WAIT_READY") {
                    $readyAck = $p
                    break
                }
            }
        }
        Start-Sleep -Milliseconds 250
    }
    if ($null -eq $readyAck) { throw "Timed out waiting for STAGE READY (seq 0 WAIT_READY) after ${BootTimeoutSec}s" }
    $readySec = [math]::Round(((Get-Date) - $script:RunStart).TotalSeconds, 2)
    Log-Step ("STAGE READY: world=$($readyAck.kv['world']) pc_state=$($readyAck.kv['pc_state']) sp_pos=$($readyAck.kv['sp_pos'])")

    # 4. INIT camera, freeze time, hide HUD + Service Park widgets.
    $initArgs = if ($FullTex) { "fulltex=1" } else { "fulltex=0" }
    $initAck = Send-AutoCamCmd -Verb "INIT" -ArgsText $initArgs -TimeoutSec 20
    Log-Step ("INIT [$($initAck.status)]: cam=$($initAck.kv['cam']) vt=$($initAck.kv['vt']) vt_ok=$($initAck.kv['vt_ok']) collapsed=$($initAck.kv['collapsed']) ss_comp=$($initAck.kv['ss_comp']) pc_ss=$($initAck.kv['pc_ss']) dilation=$($initAck.kv['dilation'])")
    if ($initAck.status -ne "OK") { throw "INIT failed: $($initAck.kv['reason'])" }

    # Small grace period for initial UI collapse frame before first pose.
    Start-Sleep -Milliseconds 400

    # 5. Probe native screenshot method on first shot if SnapMethod == auto.
    $resolvedSnap = $SnapMethod
    $probeResults = [ordered]@{}
    $shotResults = New-Object System.Collections.ArrayList
    $inv = [System.Globalization.CultureInfo]::InvariantCulture
    $tw = if ($ResizeToShotlist) { $reqW } else { 0 }
    $th = if ($ResizeToShotlist) { $reqH } else { 0 }

    for ($i = 0; $i -lt $shots.Count; $i++) {
        $shot = $shots[$i]
        $id = [string]$shot.id
        $target = Convert-WrcgPoseToUe5 -Shot $shot -ShiftM $shiftM -DefaultHfov $defaultHfov
        $tShotStart = Get-Date

        $poseArgs = [string]::Format($inv, "{0} {1:F3} {2:F3} {3:F3} {4:F3} {5:F3} {6:F3} {7:F3}",
            $id, $target.x_cm, $target.y_cm, $target.z_cm,
            $target.pitch_deg, $target.yaw_deg, $target.roll_deg, $target.hfov_deg)
        $poseAck = Send-AutoCamCmd -Verb "POSE" -ArgsText $poseArgs
        if ($poseAck.status -ne "OK") { throw "POSE failed for $id" }

        # Let WP cells, HISMs, RVT, Lumen, TSR settle.
        Start-Sleep -Milliseconds $settleMs

        # Read back AFTER settle to prove zero tether/snapback!
        $verAck = Send-AutoCamCmd -Verb "VERIFY" -ArgsText $id
        $actualLoc = Parse-Vec3 -Text $verAck.kv["loc"]
        $actualRot = Parse-Vec3 -Text $verAck.kv["rot"]
        $actualFov = if ($verAck.kv["fov"] -and $verAck.kv["fov"] -ne "nil") { [double]::Parse($verAck.kv["fov"], $inv) } else { $null }
        $pcmLoc = Parse-Vec3 -Text $verAck.kv["pcm_loc"]
        $pcmRot = Parse-Vec3 -Text $verAck.kv["pcm_rot"]
        $pcmFov = if ($verAck.kv["pcm_fov"] -and $verAck.kv["pcm_fov"] -ne "nil") { [double]::Parse($verAck.kv["pcm_fov"], $inv) } else { $null }

        $posErrCm = $null
        $rotErrDeg = $null
        if ($null -ne $actualLoc) {
            $posErrCm = [math]::Sqrt(
                [math]::Pow($actualLoc[0] - $target.x_cm, 2) +
                [math]::Pow($actualLoc[1] - $target.y_cm, 2) +
                [math]::Pow($actualLoc[2] - $target.z_cm, 2))
        }
        if ($null -ne $actualRot) {
            $dp = Normalize-AngleDelta -A $actualRot[0] -B $target.pitch_deg
            $dy = Normalize-AngleDelta -A $actualRot[1] -B $target.yaw_deg
            $dr = Normalize-AngleDelta -A $actualRot[2] -B $target.roll_deg
            $rotErrDeg = [math]::Sqrt($dp * $dp + $dy * $dy + $dr * $dr)
        }

        $outPng = Join-Path $outFull ($id + ".png")
        Remove-Item -LiteralPath $outPng -Force -ErrorAction SilentlyContinue
        $usedMethod = $null
        $captureNote = ""

        # On first shot with auto, test UE5 native screenshot commands first.
        if ($i -eq 0 -and $resolvedSnap -eq "auto") {
            foreach ($cand in @("shot", "tools_coords", "tools_shot", "highres")) {
                $before = Snapshot-Files -Root $shotsDir
                $extra = if ($cand -eq "highres") { "${reqW}x${reqH}" } elseif ($cand -eq "tools_shot") { "${reqW}x${reqH}" } else { "" }
                $snapCmdArgs = if ($extra -ne "") { "$id $cand $extra" } else { "$id $cand" }
                $snapAck = Send-AutoCamCmd -Verb "SNAP" -ArgsText $snapCmdArgs -TimeoutSec 15
                $newFile = Find-NewScreenshotFile -Root $shotsDir -Before $before -WaitMs 1800
                $probeResults[$cand] = [ordered]@{
                    ack_status = $snapAck.status
                    ack_ok = $snapAck.kv["ok"]
                    ack_msg = $snapAck.kv["msg"]
                    wrote_file = ($null -ne $newFile)
                    file = $newFile
                }
                Log-Step ("SNAP probe [$cand]: ack=$($snapAck.kv['ok']) msg=$($snapAck.kv['msg']) file=$(if ($newFile) { $newFile } else { 'NONE' })")
                if ($null -ne $newFile) {
                    $resolvedSnap = $cand
                    Copy-Item -LiteralPath $newFile -Destination $outPng -Force
                    $usedMethod = "ue5:$cand"
                    $captureNote = $newFile
                    break
                }
            }
            if ($resolvedSnap -eq "auto") {
                $resolvedSnap = "dxgi"
                Log-Step "No UE5.6 Shipping screenshot command wrote a file; switching to DXGI Desktop Duplication PNG capture."
            }
        } elseif ($resolvedSnap -in @("shot", "highres", "tools_coords", "tools_shot")) {
            $before = Snapshot-Files -Root $shotsDir
            $extra = if ($resolvedSnap -eq "highres" -or $resolvedSnap -eq "tools_shot") { "${reqW}x${reqH}" } else { "" }
            $snapCmdArgs = if ($extra -ne "") { "$id $resolvedSnap $extra" } else { "$id $resolvedSnap" }
            $snapAck = Send-AutoCamCmd -Verb "SNAP" -ArgsText $snapCmdArgs -TimeoutSec 15
            $newFile = Find-NewScreenshotFile -Root $shotsDir -Before $before -WaitMs 2500
            if ($null -ne $newFile) {
                Copy-Item -LiteralPath $newFile -Destination $outPng -Force
                $usedMethod = "ue5:$resolvedSnap"
                $captureNote = $newFile
            } else {
                Log-Step "UE5 snap [$resolvedSnap] did not produce a file for $id; falling back to DXGI."
                $usedMethod = "dxgi-fallback"
            }
        }

        if (-not (Test-Path -LiteralPath $outPng)) {
            $res = [AcrDxgiCapture]::CapturePrimaryPng($outPng, $tw, $th)
            if ($res.StartsWith("OK:")) {
                $usedMethod = if ($usedMethod) { $usedMethod } else { "dxgi" }
                $captureNote = $res
            } else {
                Log-Step "DXGI capture returned $res; trying GDI CopyFromScreen fallback."
                $gres = Capture-GdiFallback -OutPath $outPng -TargetW $tw -TargetH $th
                $usedMethod = "gdi-fallback"
                $captureNote = "$res | $gres"
            }
        }

        $imgSize = Get-PngSize -Path $outPng
        $fileLen = if (Test-Path -LiteralPath $outPng) { (Get-Item -LiteralPath $outPng).Length } else { 0 }
        $shotSec = [math]::Round(((Get-Date) - $tShotStart).TotalSeconds, 2)

        $entry = [ordered]@{
            id = $id
            description = [string]$shot.description
            wrcg_pos_m = @($shot.wrcg_pos_m)
            wrcg_look_at_m = if ($null -ne $shot.wrcg_look_at_m) { @($shot.wrcg_look_at_m) } else { $null }
            requested_ue5 = $target
            actual_cam_loc_cm = $actualLoc
            actual_cam_rot_deg = $actualRot
            actual_cam_fov_deg = $actualFov
            actual_pcm_loc_cm = $pcmLoc
            actual_pcm_rot_deg = $pcmRot
            actual_pcm_fov_deg = $pcmFov
            pos_error_cm = if ($null -ne $posErrCm) { [math]::Round($posErrCm, 4) } else { $null }
            rot_error_deg = if ($null -ne $rotErrDeg) { [math]::Round($rotErrDeg, 4) } else { $null }
            view_target = $verAck.kv["vt"]
            pc_loc = $verAck.kv["pc_loc"]
            dilation = $verAck.kv["dilation"]
            widgets_collapsed = $verAck.kv["collapsed"]
            capture_method = $usedMethod
            capture_note = $captureNote
            output_png = $outPng
            png_bytes = $fileLen
            png_width = if ($imgSize) { $imgSize.width } else { $null }
            png_height = if ($imgSize) { $imgSize.height } else { $null }
            elapsed_sec = $shotSec
        }
        [void]$shotResults.Add($entry)
        Log-Step ("SHOT $id done (${shotSec}s): method=$usedMethod ${fileLen}B $($entry.png_width)x$($entry.png_height) pos_err=$($entry.pos_error_cm)cm rot_err=$($entry.rot_error_deg)deg vt=$($entry.view_target)")
    }

    # 6. Clean QUIT via UE5 QuitGame.
    try {
        $qAck = Send-AutoCamCmd -Verb "QUIT" -TimeoutSec 10
        Log-Step "QUIT sent: $($qAck.status)"
    } catch {
        Log-Step "QUIT ack exception (game may already be closing): $($_.Exception.Message)"
    }
    $qDeadline = (Get-Date).AddSeconds($QuitGraceSec)
    while ((Get-Date) -lt $qDeadline) {
        if (@(Get-Process -Name "acr" -ErrorAction SilentlyContinue).Count -eq 0) { break }
        Start-Sleep -Milliseconds 300
    }
    foreach ($p in @(Get-Process -Name "acr" -ErrorAction SilentlyContinue)) {
        if ($launchedAcrPid -and $p.Id -eq $launchedAcrPid) {
            Log-Step "Stopping lingering acr.exe pid $($p.Id) after ${QuitGraceSec}s grace."
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }

    # 7. Crash folder check.
    Start-Sleep -Milliseconds 500
    $newCrashFolders = @()
    if (Test-Path -LiteralPath $crashDir) {
        $newCrashFolders = @(Get-ChildItem -LiteralPath $crashDir -Directory -ErrorAction SilentlyContinue |
            Where-Object { -not $crashBefore.ContainsKey($_.Name) } |
            ForEach-Object { $_.Name })
    }

    $totalSec = [math]::Round(((Get-Date) - $script:RunStart).TotalSeconds, 2)
    $manifest = [ordered]@{
        shotlist = [System.IO.Path]::GetFullPath($Shotlist)
        stage = [string]$cfg.stage
        acr_stage_variant = $stageVariant
        wrcg_shift_m = $shiftM
        settle_ms = $settleMs
        requested_resolution = @($reqW, $reqH)
        boot_to_ready_sec = $readySec
        total_sec = $totalSec
        init = $initAck.kv
        snap_probe = $probeResults
        resolved_snap_method = $resolvedSnap
        new_crash_folders = @($newCrashFolders)
        shots = @($shotResults.ToArray())
    }
    $manifestPath = Join-Path $outFull "capture_manifest.json"
    [System.IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json -Depth 8), [System.Text.UTF8Encoding]::new($false))
    Log-Step "Wrote manifest: $manifestPath (total=${totalSec}s, new_crashes=$($newCrashFolders.Count))"

    if ($newCrashFolders.Count -gt 0) {
        Log-Step "WARNING: New crash folder(s): $($newCrashFolders -join ', ')"
        $exitCode = 2
    } else {
        $exitCode = 0
    }
} catch {
    Log-Step "ERROR: $($_.Exception.Message)"
    $exitCode = 1
} finally {
    # Always disarm AcrAutoCam so the user's next normal launch is 100% dormant!
    Remove-Item -LiteralPath $script:CmdPath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath ($script:CmdPath + ".tmp") -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $script:AckPath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath ($script:AckPath + ".tmp") -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $qlReqPath) {
        $rt = Read-SharedText -Path $qlReqPath
        if ($createdTs -ne 0 -and $rt -match ("created=" + [regex]::Escape([string]$createdTs))) {
            Remove-Item -LiteralPath $qlReqPath -Force -ErrorAction SilentlyContinue
        }
    }
    # Ensure our own spawned ACR process didn't linger if an exception occurred mid-run.
    if ($launchedAcrPid) {
        $left = @(Get-Process -Id $launchedAcrPid -ErrorAction SilentlyContinue)
        if ($left.Count -gt 0) {
            try { [void]$left[0].CloseMainWindow() } catch {}
            Start-Sleep -Seconds 2
            if (@(Get-Process -Id $launchedAcrPid -ErrorAction SilentlyContinue).Count -gt 0) {
                Stop-Process -Id $launchedAcrPid -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

exit $exitCode
