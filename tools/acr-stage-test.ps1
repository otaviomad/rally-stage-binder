<#
.SYNOPSIS
    Programmatic Assetto Corsa Rally stage launch + crash/liveness test.

.DESCRIPTION
    Replicates the ACR Launcher quick launch without its GUI:
      * writes %LOCALAPPDATA%\AcrLauncher\quicklaunch.txt (the request AcrQuickLaunch reads),
      * starts the game through Steam (steam://rungameid/3917090),
      * watches acr.exe, UE4SS.log, quicklaunch.log and %LOCALAPPDATA%\acr\Saved\Crashes,
      * stops acr.exe / CrashReportClient.exe before exiting.

    A test PASSES only when AcrQuickLaunch logs STAGE_SERVICE_PARK_READY within
    -MaxLoadSeconds after ServerSetCar (with no STAGE_INIT_STALL) and acr.exe
    stays alive for -AliveSeconds more seconds without a new crash folder.

    Exit codes:
      0  PASS
      2  CRASH      (new folder under Saved\Crashes)
      3  EXITED     (acr.exe exited before the alive window, no crash folder)
      4  TIMEOUT    (game boot or menu navigation did not reach ServerSetCar in time)
      5  PREFLIGHT_FAILED (acr.exe already running, paths missing, ...)
      6  HANG       (STAGE_INIT_STALL or no STAGE_SERVICE_PARK_READY within -MaxLoadSeconds)
      7  SLOW_LOAD  (STAGE_SERVICE_PARK_READY arrived after -MaxLoadSeconds)
      1  ERROR

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\acr-stage-test.ps1 -Stage WrcgDePanzerplatteRustFull

.NOTES
    -Stage is the track variant row passed to ServerSetTrack, e.g. WrcgDePanzerplatteRustFull
    for the panzerplatte_rust slug (see custom/data/stage_builds/panzerplatte_rust.json: variant_row).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Stage,

    [string]$Car = "",

    [string]$AcrBin = "C:\Program Files (x86)\Steam\steamapps\common\Assetto Corsa Rally\acr\Binaries\Win64",

    [string]$CrashDir = "",

    [string]$LauncherDir = "",

    [string]$SteamAppId = "3917090",

    [int]$AliveSeconds = 25,

    [int]$MaxLoadSeconds = 30,

    [int]$LoadTimeoutSec = 120,

    [int]$TotalTimeoutSec = 180,

    [int]$ExitGraceSec = 12,

    [int]$PollMs = 500,

    [string]$ReportPath = ""
)

$ErrorActionPreference = "Stop"

# --- helpers ---------------------------------------------------------------

function Read-SharedText {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return "" }
    try {
        $fs = [System.IO.FileStream]::new($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, ([System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete))
        try {
            $sr = [System.IO.StreamReader]::new($fs, [System.Text.Encoding]::UTF8, $true)
            try { return $sr.ReadToEnd() } finally { $sr.Dispose() }
        } finally { $fs.Dispose() }
    } catch {
        return ""
    }
}

function Get-LineTimestamp {
    param([string]$Line)
    if ([string]::IsNullOrEmpty($Line)) { return $null }
    $m = [regex]::Match($Line, '^\s*\[?(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
    if (-not $m.Success) { return $null }
    try {
        return [datetime]::ParseExact($m.Groups[1].Value, "yyyy-MM-dd HH:mm:ss", [System.Globalization.CultureInfo]::InvariantCulture)
    } catch {
        return $null
    }
}

function Get-FileLengthSafe {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return 0L }
    try { return (Get-Item -LiteralPath $Path -ErrorAction Stop).Length } catch { return 0L }
}

function Get-AppendedLines {
    param([string]$Path, [long]$StartOffset)
    if (-not (Test-Path -LiteralPath $Path)) { return @() }
    try {
        $fs = [System.IO.FileStream]::new($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, ([System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete))
        try {
            if ($fs.Length -lt $StartOffset) {
                [void]$fs.Seek(0, [System.IO.SeekOrigin]::Begin)
            } else {
                [void]$fs.Seek($StartOffset, [System.IO.SeekOrigin]::Begin)
            }
            $sr = [System.IO.StreamReader]::new($fs, [System.Text.Encoding]::UTF8, $true)
            try {
                $text = $sr.ReadToEnd()
            } finally { $sr.Dispose() }
        } finally { $fs.Dispose() }
    } catch {
        return @()
    }
    if ([string]::IsNullOrEmpty($text)) { return @() }
    $out = New-Object System.Collections.ArrayList
    foreach ($line in ($text -split "\r?\n")) {
        if ($line.Length -gt 0) { [void]$out.Add($line) }
    }
    return $out.ToArray()
}

function Get-SessionLines {
    param([string[]]$Lines, [string]$StageName)
    $stagePat = "request:.*\bstage=" + [regex]::Escape($StageName) + "(\s|$)"
    $startIdx = -1
    for ($i = $Lines.Length - 1; $i -ge 0; $i--) {
        if ($Lines[$i] -match $stagePat) {
            $startIdx = $i
            break
        }
    }
    if ($startIdx -lt 0) { return @() }
    if ($startIdx -eq 0) { return $Lines }
    return @($Lines[$startIdx..($Lines.Length - 1)])
}

function Get-NewCrashDirs {
    param([string]$Dir, [hashtable]$Before)
    if (-not (Test-Path -LiteralPath $Dir)) { return @() }
    return @(Get-ChildItem -LiteralPath $Dir -Directory -ErrorAction SilentlyContinue |
        Where-Object { -not $Before.ContainsKey($_.Name) } |
        Sort-Object LastWriteTimeUtc -Descending)
}

function Wait-CrashArtifacts {
    param([string]$Dir, [int]$TimeoutSec = 15)
    $ctx = Join-Path $Dir "CrashContext.runtime-xml"
    $dmp = Join-Path $Dir "UEMinidump.dmp"
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $lastSize = -1
    $stable = 0
    while ((Get-Date) -lt $deadline) {
        $size = -1
        $item = Get-Item -LiteralPath $ctx -ErrorAction SilentlyContinue
        if ($null -ne $item) { $size = $item.Length }
        if ($size -gt 0 -and $size -eq $lastSize -and (Test-Path -LiteralPath $dmp)) {
            $stable++
            if ($stable -ge 2) { return $true }
        } else {
            $stable = 0
        }
        $lastSize = $size
        Start-Sleep -Milliseconds 500
    }
    $item = Get-Item -LiteralPath $ctx -ErrorAction SilentlyContinue
    return ($null -ne $item -and $item.Length -gt 0)
}

function Get-CrashSummary {
    param([string]$Dir)
    $summary = [ordered]@{
        folder            = $Dir
        name              = (Split-Path -Leaf $Dir)
        errorMessage      = $null
        crashType         = $null
        processId         = $null
        secondsSinceStart = $null
        map               = $null
        gameMode          = $null
        raceEvent         = $null
        playerCar         = $null
        hasMinidump       = $false
        hasCrashContext   = $false
        pcallStack        = @()
        stackHead         = @()
    }
    $ctx = Join-Path $Dir "CrashContext.runtime-xml"
    $dmp = Join-Path $Dir "UEMinidump.dmp"
    $summary.hasMinidump = Test-Path -LiteralPath $dmp
    if (Test-Path -LiteralPath $ctx) {
        $summary.hasCrashContext = $true
        $t = Read-SharedText -Path $ctx
        $opts = [System.Text.RegularExpressions.RegexOptions]::Singleline
        foreach ($pair in @(@("errorMessage", "ErrorMessage"), @("crashType", "CrashType"), @("processId", "ProcessId"), @("secondsSinceStart", "SecondsSinceStart"))) {
            $m = [regex]::Match($t, "<" + $pair[1] + ">(.*?)</" + $pair[1] + ">", $opts)
            if ($m.Success) { $summary[$pair[0]] = [System.Net.WebUtility]::HtmlDecode($m.Groups[1].Value).Trim() }
        }
        foreach ($pair in @(@("map", "Map"), @("gameMode", "GameMode"), @("raceEvent", "RaceEvent"), @("playerCar", "PlayerCar"))) {
            $m = [regex]::Match($t, "&quot;" + $pair[1] + "&quot;:\s*&quot;(.*?)&quot;")
            if ($m.Success) { $summary[$pair[0]] = $m.Groups[1].Value }
        }
        $pc = [regex]::Match($t, "<PCallStack>(.*?)</PCallStack>", $opts)
        if ($pc.Success) {
            $decoded = [System.Net.WebUtility]::HtmlDecode($pc.Groups[1].Value)
            $summary.pcallStack = @($decoded -split "\r?\n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
        }
        $cs = [regex]::Match($t, "<CallStack>(.*?)</CallStack>", $opts)
        if ($cs.Success) {
            $decoded = [System.Net.WebUtility]::HtmlDecode($cs.Groups[1].Value)
            $summary.stackHead = @($decoded -split "\r?\n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
        }
    }
    return $summary
}

function Stop-TestProcesses {
    param([int[]]$ExcludeIds, [datetime]$StartedAt)
    $stopped = New-Object System.Collections.ArrayList
    $left = New-Object System.Collections.ArrayList
    $names = @("acr", "CrashReportClient")
    foreach ($name in $names) {
        foreach ($p in @(Get-Process -Name $name -ErrorAction SilentlyContinue)) {
            if ($ExcludeIds -contains $p.Id) { continue }
            $ours = $true
            try { $ours = ($p.StartTime -ge $StartedAt.AddSeconds(-10)) } catch {}
            if (-not $ours) { continue }
            try { [void]$p.CloseMainWindow() } catch {}
            [void]$stopped.Add(("{0}:{1}" -f $name, $p.Id))
        }
    }
    if ($stopped.Count -gt 0) { Start-Sleep -Seconds 2 }
    foreach ($name in $names) {
        foreach ($p in @(Get-Process -Name $name -ErrorAction SilentlyContinue)) {
            if ($ExcludeIds -contains $p.Id) { continue }
            $ours = $true
            try { $ours = ($p.StartTime -ge $StartedAt.AddSeconds(-10)) } catch {}
            if (-not $ours) { continue }
            try { Stop-Process -Id $p.Id -Force -ErrorAction Stop } catch {}
        }
    }
    Start-Sleep -Milliseconds 800
    foreach ($name in $names) {
        foreach ($p in @(Get-Process -Name $name -ErrorAction SilentlyContinue)) {
            if ($ExcludeIds -contains $p.Id) { continue }
            [void]$left.Add(("{0}:{1}" -f $name, $p.Id))
        }
    }
    return [pscustomobject]@{ stopped = @($stopped.ToArray()); left = @($left.ToArray()) }
}

# --- state -----------------------------------------------------------------

$testStarted = Get-Date
$script:launchAt = $null
$timeline = New-Object System.Collections.ArrayList

function Add-Event {
    param([string]$Message)
    $now = Get-Date
    $relText = "  pre"
    if ($null -ne $script:launchAt) {
        $relText = ("{0,6:F1}s" -f ($now - $script:launchAt).TotalSeconds)
    }
    Write-Host ("[{0}] {1}" -f $relText, $Message)
    [void]$script:timeline.Add([pscustomobject]@{ at = $now.ToString("o"); t = $relText.Trim(); msg = $Message })
}

function Get-DateString {
    param($Value)
    if ($null -eq $Value) { return $null }
    return ([datetime]$Value).ToString("o")
}

if ([string]::IsNullOrEmpty($CrashDir)) { $CrashDir = Join-Path $env:LOCALAPPDATA "acr\Saved\Crashes" }
if ([string]::IsNullOrEmpty($LauncherDir)) { $LauncherDir = Join-Path $env:LOCALAPPDATA "AcrLauncher" }
$acrExe = Join-Path $AcrBin "acr.exe"
$ueLog = Join-Path $AcrBin "ue4ss\UE4SS.log"
$qlLog = Join-Path $LauncherDir "quicklaunch.log"
$qlReq = Join-Path $LauncherDir "quicklaunch.txt"

$verdict = "ERROR"
$exitCode = 1
$errorText = $null
$acrPid = $null
$acrFirstSeen = $null
$serverSetTrackAt = $null
$serverSetTrackSeenAt = $null
$serverSetCarAt = $null
$serverSetCarSeenAt = $null
$stageWorldLoadedAt = $null
$stageWorldName = $null
$stageLeftAt = $null
$stageReadyAt = $null
$stageReadySeenAt = $null
$stageReadyLine = $null
$stallLine = $null
$stallReason = $null
$pcState = $null
$carDistM = $null
$trackToReadySec = $null
$carToReadySec = $null
$aliveAtEnd = $null
$created = 0
$preIds = @()
$crashBefore = @{}
$newCrashNames = @()
$crashSummary = $null
$qlLines = @()
$qlSessionLines = @()
$ueLines = @()
$teardown = $null
$launchAt = $null
$preflightOk = $true

try {
    # --- preflight ---
    foreach ($n in @("acr", "CrashReportClient")) {
        foreach ($p in @(Get-Process -Name $n -ErrorAction SilentlyContinue)) { $preIds += $p.Id }
    }
    $runningAcr = @(Get-Process -Name "acr" -ErrorAction SilentlyContinue)
    if ($runningAcr.Count -gt 0) {
        $ids = ($runningAcr | ForEach-Object { $_.Id }) -join ", "
        Add-Event ("PREFLIGHT: acr.exe is already running (pid {0})" -f $ids)
        $preflightOk = $false
        $verdict = "PREFLIGHT_FAILED"
        $exitCode = 5
    }
    if ($preflightOk -and -not (Test-Path -LiteralPath $AcrBin)) {
        Add-Event ("PREFLIGHT: ACR bin dir not found: {0}" -f $AcrBin)
        $preflightOk = $false
        $verdict = "PREFLIGHT_FAILED"
        $exitCode = 5
    } elseif ($preflightOk -and -not (Test-Path -LiteralPath $acrExe)) {
        Add-Event ("PREFLIGHT: acr.exe not found: {0}" -f $acrExe)
        $preflightOk = $false
        $verdict = "PREFLIGHT_FAILED"
        $exitCode = 5
    } elseif ($preflightOk -and -not (Test-Path -LiteralPath (Join-Path $LauncherDir "quicklaunch.log"))) {
        # quicklaunch.log may not exist on a fresh profile; only the directory is required.
    }

    if ($preflightOk) {
        if (-not (Test-Path -LiteralPath $LauncherDir)) {
            New-Item -ItemType Directory -Path $LauncherDir -Force | Out-Null
        }
        if (Test-Path -LiteralPath $CrashDir) {
            foreach ($d in @(Get-ChildItem -LiteralPath $CrashDir -Directory -ErrorAction SilentlyContinue)) { $crashBefore[$d.Name] = $true }
        }
        Add-Event ("Preflight ok: {0} existing crash folder(s) snapshotted; stage={1}" -f $crashBefore.Count, $Stage)

        $reqLines = New-Object System.Collections.ArrayList
        if ($Car -ne "") { [void]$reqLines.Add("car=$Car") }
        [void]$reqLines.Add("stage=$Stage")
        $created = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        [void]$reqLines.Add("created=$created")
        [void]$reqLines.Add("skip_splash=1")
        [void]$reqLines.Add("quit_on_exit=1")
        $reqText = ($reqLines.ToArray() -join "`n") + "`n"
        [System.IO.File]::WriteAllText($qlReq, $reqText, [System.Text.UTF8Encoding]::new($false))
        $carLabel = "<unchanged>"
        if ($Car -ne "") { $carLabel = $Car }
        Add-Event ("Wrote quicklaunch.txt: stage={0} car={1} created={2} skip_splash=1 quit_on_exit=1" -f $Stage, $carLabel, $created)

        # Snapshot log offsets BEFORE launch so prior runs (even 1s ago) can never match.
        $qlStartOffset = Get-FileLengthSafe -Path $qlLog
        $ueStartOffset = Get-FileLengthSafe -Path $ueLog

        # --- launch ---
        $launchAt = Get-Date
        $script:launchAt = $launchAt
        $url = "steam://rungameid/$SteamAppId"
        $fallbackTried = $false
        try {
            Start-Process -FilePath $url -ErrorAction Stop | Out-Null
            Add-Event ("Requested Steam launch: {0}" -f $url)
        } catch {
            Add-Event ("Start-Process {0} failed: {1}" -f $url, $_.Exception.Message)
            $steam = @(Get-Process -Name "steam" -ErrorAction SilentlyContinue | Select-Object -First 1)
            if ($steam.Count -gt 0 -and $steam[0].Path) {
                Start-Process -FilePath $steam[0].Path -ArgumentList @("-applaunch", $SteamAppId) | Out-Null
                $fallbackTried = $true
                Add-Event ("Fallback launch: {0} -applaunch {1}" -f $steam[0].Path, $SteamAppId)
            } else {
                Add-Event "Steam executable not found; launch may fail"
            }
        }

        $eventSeen = @{}
        $seenAcr = $false
        $stageReady = $false
        $trackPattern = "ServerSetTrack\s+" + [regex]::Escape($Stage) + "(\s|$)"

        while ($true) {
            $now = Get-Date

            $qlLines = @(Get-AppendedLines -Path $qlLog -StartOffset $qlStartOffset)
            $qlSessionLines = @(Get-SessionLines -Lines $qlLines -StageName $Stage)
            $ueLines = @(Get-AppendedLines -Path $ueLog -StartOffset $ueStartOffset)

            foreach ($line in $qlSessionLines) {
                if ($eventSeen.ContainsKey("ql:" + $line)) { continue }
                if ($line -match "request:|request ignored|menu state machine|main menu reached|SelectSingleStage|SelectTrackVariant|after apply|left the menu|gave up|stopped|FAILED|ServerSetTrack|ServerSetCar|splash screen|logos:|STAGE_WORLD_LOADED|STAGE_SERVICE_PARK_READY|STAGE_INIT_STALL") {
                    $eventSeen["ql:" + $line] = $true
                    Add-Event ("quicklaunch.log: " + ($line -replace '^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ', ''))
                }
            }
            foreach ($line in $ueLines) {
                if ($eventSeen.ContainsKey("ue:" + $line)) { continue }
                if ($line -match "\[AcrQuickLaunch\]|Unhandled Exception|EXCEPTION_|Fatal error|Assertion failed|LowLevelFatalError") {
                    $eventSeen["ue:" + $line] = $true
                    Add-Event ("UE4SS.log: " + ($line -replace '^\[[^\]]+\]\s*', ''))
                }
            }

            # Track anchored stage lifecycle timestamps from current session only.
            if ($null -eq $serverSetTrackSeenAt) {
                $tLine = @($qlSessionLines | Where-Object { $_ -match $trackPattern -and $_ -notmatch ":\s*(done|FAILED)" } | Select-Object -First 1)
                if ($tLine.Count -gt 0) {
                    $serverSetTrackAt = Get-LineTimestamp -Line $tLine[0]
                    if ($null -eq $serverSetTrackAt) { $serverSetTrackAt = $now }
                    $serverSetTrackSeenAt = $now
                }
            }
            if ($null -eq $serverSetCarSeenAt) {
                $cLine = @($qlSessionLines | Where-Object { $_ -match "ServerSetCar\s+\S+" -and $_ -notmatch ":\s*(done|FAILED)" } | Select-Object -First 1)
                if ($cLine.Count -gt 0) {
                    $serverSetCarAt = Get-LineTimestamp -Line $cLine[0]
                    if ($null -eq $serverSetCarAt) { $serverSetCarAt = $now }
                    $serverSetCarSeenAt = $now
                }
            }
            if ($null -eq $stageWorldLoadedAt) {
                $wLine = @($qlSessionLines | Where-Object { $_ -match "STAGE_WORLD_LOADED\s+(\S+)" } | Select-Object -First 1)
                if ($wLine.Count -gt 0) {
                    $stageWorldLoadedAt = Get-LineTimestamp -Line $wLine[0]
                    if ($null -eq $stageWorldLoadedAt) { $stageWorldLoadedAt = $now }
                    $wm = [regex]::Match($wLine[0], 'STAGE_WORLD_LOADED\s+(\S+)')
                    if ($wm.Success) { $stageWorldName = $wm.Groups[1].Value }
                }
            }
            if ($null -eq $stageLeftAt) {
                $leftLines = @($qlSessionLines | Where-Object { $_ -match "left the menu for the stage" } | Select-Object -First 1)
                if ($leftLines.Count -gt 0) {
                    $stageLeftAt = Get-LineTimestamp -Line $leftLines[0]
                    if ($null -eq $stageLeftAt) { $stageLeftAt = $now }
                    Add-Event ("Menu GC marker (informational only, NOT ready): {0}" -f $stageLeftAt.ToString("HH:mm:ss"))
                }
            }

            # 0) explicit stall marker from AcrQuickLaunch
            if (-not $stageReady) {
                $stLines = @($qlSessionLines | Where-Object { $_ -match "STAGE_INIT_STALL\b" } | Select-Object -First 1)
                if ($stLines.Count -gt 0) {
                    $stallLine = $stLines[0]
                    $rm = [regex]::Match($stallLine, 'reason=(\S+)')
                    if ($rm.Success) { $stallReason = $rm.Groups[1].Value } else { $stallReason = "STAGE_INIT_STALL" }
                    Add-Event ("HANG detected via STAGE_INIT_STALL: {0}" -f $stallReason)
                    $verdict = "HANG"
                    $exitCode = 6
                    break
                }
            }

            # 0b) real stage ready marker from AcrQuickLaunch
            if (-not $stageReady) {
                $rLines = @($qlSessionLines | Where-Object { $_ -match "STAGE_SERVICE_PARK_READY\s+(\S+)\s+pc_state=(\d+)\s+car_dist_m=([0-9.]+)" } | Select-Object -First 1)
                if ($rLines.Count -gt 0) {
                    $stageReadyLine = $rLines[0]
                    $rm = [regex]::Match($stageReadyLine, 'STAGE_SERVICE_PARK_READY\s+(\S+)\s+pc_state=(\d+)\s+car_dist_m=([0-9.]+)')
                    if ($rm.Success) {
                        $stageWorldName = $rm.Groups[1].Value
                        $pcState = [int]$rm.Groups[2].Value
                        $carDistM = [double]::Parse($rm.Groups[3].Value, [System.Globalization.CultureInfo]::InvariantCulture)
                    }
                    $stageReadyAt = Get-LineTimestamp -Line $stageReadyLine
                    if ($null -eq $stageReadyAt) { $stageReadyAt = $now }
                    $stageReadySeenAt = $now
                    if ($null -ne $serverSetTrackAt) {
                        $trackToReadySec = ($stageReadyAt - $serverSetTrackAt).TotalSeconds
                    }
                    if ($null -ne $serverSetCarAt) {
                        $carToReadySec = ($stageReadyAt - $serverSetCarAt).TotalSeconds
                    }
                    if ($null -ne $carToReadySec -and $carToReadySec -gt $MaxLoadSeconds) {
                        Add-Event ("SLOW_LOAD: ServerSetCar -> STAGE_SERVICE_PARK_READY took {0:F1}s (budget {1}s)" -f $carToReadySec, $MaxLoadSeconds)
                        $verdict = "SLOW_LOAD"
                        $exitCode = 7
                        break
                    }
                    $stageReady = $true
                    $tStr = if ($null -ne $trackToReadySec) { ("{0:F1}s" -f $trackToReadySec) } else { "n/a" }
                    $cStr = if ($null -ne $carToReadySec) { ("{0:F1}s" -f $carToReadySec) } else { "n/a" }
                    Add-Event ("STAGE_SERVICE_PARK_READY confirmed (world={0} pc_state={1} car_dist_m={2} ServerSetTrack->ready={3} ServerSetCar->ready={4} budget={5}s)" -f $stageWorldName, $pcState, $carDistM, $tStr, $cStr, $MaxLoadSeconds)
                }
            }

            # 1) crash folder
            $newDirs = @(Get-NewCrashDirs -Dir $CrashDir -Before $crashBefore)
            if ($newDirs.Count -gt 0) {
                $newCrashNames = @($newDirs | ForEach-Object { $_.Name })
                $crashDirPath = $newDirs[0].FullName
                Add-Event ("NEW CRASH FOLDER: {0}" -f $newDirs[0].Name)
                [void](Wait-CrashArtifacts -Dir $crashDirPath -TimeoutSec 15)
                $crashSummary = Get-CrashSummary -Dir $crashDirPath
                $verdict = "CRASH"
                $exitCode = 2
                break
            }

            # 2) process liveness
            $acrProcs = @(Get-Process -Name "acr" -ErrorAction SilentlyContinue | Where-Object { $preIds -notcontains $_.Id })
            if (-not $seenAcr -and $acrProcs.Count -gt 0) {
                $seenAcr = $true
                $acrPid = $acrProcs[0].Id
                $acrFirstSeen = $now
                Add-Event ("acr.exe running (pid {0})" -f $acrPid)
            }
            if ($seenAcr -and $acrProcs.Count -eq 0) {
                Add-Event "acr.exe exited"
                $graceUntil = (Get-Date).AddSeconds($ExitGraceSec)
                $crashFound = $false
                while ((Get-Date) -lt $graceUntil) {
                    if (@(Get-NewCrashDirs -Dir $CrashDir -Before $crashBefore).Count -gt 0) { $crashFound = $true; break }
                    Start-Sleep -Milliseconds 500
                }
                if ($crashFound) {
                    $newDirs = @(Get-NewCrashDirs -Dir $CrashDir -Before $crashBefore)
                    $newCrashNames = @($newDirs | ForEach-Object { $_.Name })
                    $crashDirPath = $newDirs[0].FullName
                    Add-Event ("NEW CRASH FOLDER: {0}" -f $newDirs[0].Name)
                    [void](Wait-CrashArtifacts -Dir $crashDirPath -TimeoutSec 15)
                    $crashSummary = Get-CrashSummary -Dir $crashDirPath
                    $verdict = "CRASH"
                    $exitCode = 2
                } else {
                    $verdict = "EXITED"
                    $exitCode = 3
                }
                break
            }

            # 3) pass: STAGE_SERVICE_PARK_READY confirmed and alive long enough without crash
            if ($stageReady -and $acrProcs.Count -gt 0) {
                $aliveAtEnd = ((Get-Date) - $stageReadySeenAt).TotalSeconds
                if ($aliveAtEnd -ge $AliveSeconds) {
                    Add-Event ("Stage stayed alive {0:F1}s after STAGE_SERVICE_PARK_READY (required {1}s); no crash" -f $aliveAtEnd, $AliveSeconds)
                    $verdict = "PASS"
                    $exitCode = 0
                    break
                }
            }

            # 4) fallback launch if Steam URL did not start the game
            $sinceLaunch = ((Get-Date) - $launchAt).TotalSeconds
            if (-not $seenAcr -and -not $fallbackTried -and $sinceLaunch -ge 15) {
                $fallbackTried = $true
                $steam = @(Get-Process -Name "steam" -ErrorAction SilentlyContinue | Select-Object -First 1)
                if ($steam.Count -gt 0 -and $steam[0].Path) {
                    try {
                        Start-Process -FilePath $steam[0].Path -ArgumentList @("-applaunch", $SteamAppId) | Out-Null
                        Add-Event ("Fallback launch: {0} -applaunch {1}" -f $steam[0].Path, $SteamAppId)
                    } catch {
                        Add-Event ("Fallback launch failed: " + $_.Exception.Message)
                    }
                }
            }

            # 5) load-budget hang detection and boot timeouts
            if (-not $stageReady -and $null -ne $serverSetCarSeenAt) {
                $elapsedSinceCar = ((Get-Date) - $serverSetCarSeenAt).TotalSeconds
                if ($elapsedSinceCar -gt $MaxLoadSeconds) {
                    $stallReason = ("load_budget_exceeded_{0}s" -f $MaxLoadSeconds)
                    Add-Event ("HANG: STAGE_SERVICE_PARK_READY not seen within {0}s after ServerSetCar (elapsed {1:F1}s)" -f $MaxLoadSeconds, $elapsedSinceCar)
                    $verdict = "HANG"
                    $exitCode = 6
                    break
                }
            } elseif (-not $stageReady -and $null -ne $serverSetTrackSeenAt) {
                $elapsedSinceTrack = ((Get-Date) - $serverSetTrackSeenAt).TotalSeconds
                if ($elapsedSinceTrack -gt ($MaxLoadSeconds + 15)) {
                    $stallReason = ("load_budget_exceeded_post_track_{0}s" -f ($MaxLoadSeconds + 15))
                    Add-Event ("HANG: STAGE_SERVICE_PARK_READY not seen within {0}s after ServerSetTrack (ServerSetCar missing)" -f ($MaxLoadSeconds + 15))
                    $verdict = "HANG"
                    $exitCode = 6
                    break
                }
            }
            if (-not $seenAcr -and $sinceLaunch -ge $LoadTimeoutSec) {
                Add-Event ("acr.exe did not start within {0}s after launch request" -f $LoadTimeoutSec)
                $verdict = "TIMEOUT"
                $exitCode = 4
                break
            }
            if ($seenAcr -and -not $stageReady -and $null -eq $serverSetCarSeenAt -and $null -eq $serverSetTrackSeenAt -and $sinceLaunch -ge $LoadTimeoutSec) {
                Add-Event ("ServerSetTrack / ServerSetCar not seen within {0}s" -f $LoadTimeoutSec)
                $verdict = "TIMEOUT"
                $exitCode = 4
                break
            }
            if ($sinceLaunch -ge $TotalTimeoutSec) {
                Add-Event ("Total timeout {0}s reached" -f $TotalTimeoutSec)
                $verdict = "TIMEOUT"
                $exitCode = 4
                break
            }

            Start-Sleep -Milliseconds $PollMs
        }
    }
} catch {
    $errorText = $_.Exception.Message
    Add-Event ("ERROR: " + $errorText)
    $verdict = "ERROR"
    $exitCode = 1
} finally {
    # Leave nothing behind: remove our unconsumed request and stop game/crash reporter.
    try {
        if (Test-Path -LiteralPath $qlReq) {
            $rt = Read-SharedText -Path $qlReq
            if ($created -ne 0 -and $rt -match ("created=" + [regex]::Escape([string]$created))) {
                Remove-Item -LiteralPath $qlReq -Force -ErrorAction SilentlyContinue
                Add-Event "Removed unconsumed quicklaunch.txt"
            }
        }
    } catch {}
    try {
        $teardown = Stop-TestProcesses -ExcludeIds $preIds -StartedAt $testStarted
        if ($teardown.stopped.Count -gt 0) { Add-Event ("Teardown stopped: " + ($teardown.stopped -join ", ")) }
        if ($teardown.left.Count -gt 0) {
            Add-Event ("WARNING: processes still running after teardown: " + ($teardown.left -join ", "))
        } else {
            Add-Event "Teardown verified: no acr.exe / CrashReportClient.exe left from this run"
        }
    } catch {
        Add-Event ("Teardown error: " + $_.Exception.Message)
    }
}

# Late crash folder check (e.g. appeared while tearing down).
$lateCrashNames = @()
if (Test-Path -LiteralPath $CrashDir) {
    $lateCrashNames = @(Get-ChildItem -LiteralPath $CrashDir -Directory -ErrorAction SilentlyContinue |
        Where-Object { -not $crashBefore.ContainsKey($_.Name) -and ($newCrashNames -notcontains $_.Name) } |
        ForEach-Object { $_.Name })
    if ($lateCrashNames.Count -gt 0) {
        Add-Event ("WARNING: crash folder(s) appeared after verdict: " + ($lateCrashNames -join ", "))
    }
}

# --- summary ---------------------------------------------------------------

Write-Host ""
Write-Host "=== ACR STAGE TEST RESULT ==="
Write-Host ("Verdict          : {0} (exit {1})" -f $verdict, $exitCode)
Write-Host ("Stage (request)  : {0}" -f $Stage)
Write-Host ("World loaded     : {0} (at {1})" -f $stageWorldName, (Get-DateString $stageWorldLoadedAt))
Write-Host ("acr.exe pid      : {0}" -f $acrPid)
Write-Host ("acr.exe started  : {0}" -f (Get-DateString $acrFirstSeen))
Write-Host ("ServerSetTrack at: {0}" -f (Get-DateString $serverSetTrackAt))
Write-Host ("ServerSetCar at  : {0}" -f (Get-DateString $serverSetCarAt))
Write-Host ("ServicePark ready: {0}" -f (Get-DateString $stageReadyAt))
if ($null -ne $trackToReadySec) {
    Write-Host ("Track -> ready   : {0:F1}s" -f $trackToReadySec)
}
if ($null -ne $carToReadySec) {
    Write-Host ("Car -> ready     : {0:F1}s (budget {1}s)" -f $carToReadySec, $MaxLoadSeconds)
}
if ($null -ne $pcState -or $null -ne $carDistM) {
    Write-Host ("PC state / dist  : pc_state={0} car_dist_m={1}" -f $pcState, $carDistM)
}
if ($stallReason) {
    Write-Host ("Stall reason     : {0}" -f $stallReason)
}
if ($null -ne $stageLeftAt) {
    Write-Host ("Left menu (GC) at: {0}" -f (Get-DateString $stageLeftAt))
}
if ($null -ne $aliveAtEnd) {
    Write-Host ("Alive after ready: {0:F1}s (required {1}s)" -f $aliveAtEnd, $AliveSeconds)
}
if ($newCrashNames.Count -gt 0) {
    $nc = $newCrashNames -join ", "
} else {
    $nc = "none"
}
Write-Host ("New crash folders: {0}" -f $nc)
if ($crashSummary) {
    Write-Host ("Crash folder     : {0}" -f $crashSummary.folder)
    Write-Host ("ErrorMessage     : {0}" -f $crashSummary.errorMessage)
    Write-Host ("CrashType        : {0}" -f $crashSummary.crashType)
    Write-Host ("ProcessId / secs : {0} / {1}" -f $crashSummary.processId, $crashSummary.secondsSinceStart)
    Write-Host ("Map / mode / car : {0} / {1} / {2}" -f $crashSummary.map, $crashSummary.gameMode, $crashSummary.playerCar)
    if ($crashSummary.pcallStack.Count -gt 0) {
        Write-Host "PCallStack:"
        foreach ($s in $crashSummary.pcallStack) { Write-Host ("  " + $s) }
    }
}
if ($null -ne $teardown) {
    if ($teardown.left.Count -eq 0) {
        Write-Host "Teardown         : clean (no acr.exe / CrashReportClient.exe left)"
    } else {
        Write-Host ("Teardown         : LEFTOVER " + ($teardown.left -join ", "))
    }
}
if ($errorText) { Write-Host ("Error            : {0}" -f $errorText) }

$report = [ordered]@{
    harness                     = "tools/acr-stage-test.ps1"
    verdict                     = $verdict
    exitCode                    = $exitCode
    stage                       = $Stage
    worldName                   = $stageWorldName
    car                         = $Car
    steamAppId                  = $SteamAppId
    maxLoadSeconds              = $MaxLoadSeconds
    startedAt                   = $testStarted.ToString("o")
    launchAt                    = Get-DateString $launchAt
    acrPid                      = $acrPid
    acrFirstSeenAt              = Get-DateString $acrFirstSeen
    serverSetTrackAt            = Get-DateString $serverSetTrackAt
    serverSetCarAt              = Get-DateString $serverSetCarAt
    stageWorldLoadedAt          = Get-DateString $stageWorldLoadedAt
    stageServiceParkReadyAt     = Get-DateString $stageReadyAt
    stageLeftAt                 = Get-DateString $stageLeftAt
    trackToReadySeconds         = $trackToReadySec
    carToReadySeconds           = $carToReadySec
    pcState                     = $pcState
    carDistM                    = $carDistM
    stallReason                 = $stallReason
    stageReadyLine              = $stageReadyLine
    stallLine                   = $stallLine
    aliveSecondsAfterReady      = $aliveAtEnd
    requiredAliveSeconds        = $AliveSeconds
    newCrashFolders             = @($newCrashNames)
    lateCrashFoldersAfterStop   = @($lateCrashNames)
    crash                       = $crashSummary
    teardown                    = $teardown
    error                       = $errorText
    quicklaunchNewLines         = @($qlSessionLines)
    ue4ssNewLinesTail           = @($ueLines | Select-Object -Last 60)
    timeline                    = @($timeline)
}

if ($ReportPath -ne "") {
    try {
        $full = [System.IO.Path]::GetFullPath($ReportPath)
        $parent = Split-Path -Parent $full
        if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
        [System.IO.File]::WriteAllText($full, ($report | ConvertTo-Json -Depth 8), [System.Text.UTF8Encoding]::new($false))
        Write-Host ("Report written   : {0}" -f $full)
    } catch {
        Write-Host ("Failed to write report: " + $_.Exception.Message)
    }
}

exit $exitCode
