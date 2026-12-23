# make_release.ps1 - full release build of AviSynth+: Windows, and macOS cross-built (see make_release.bat, the entry point).
#
# Produces what the 3.7.6 release shipped for Windows (qyot27's packs; distrib/docs/release_automation_plan.md
# §2.1 has the verified layout), from source, dependencies included:
#   variant (internal) toolset                    user-facing name (pack folder, installer)   min. Windows
#   x86-v145, x64-v145  v145 (current VS 2026)    x86\ x64\         <name>.exe (the default)   10
#   with -ClangCL, both modern builds:
#   x86-clangcl, x64-clangcl  ClangCL (VS 2026)   x86\ x64\         <name>.exe (the default)   10
#   x86-v145, x64-v145  v145, MSVC                x86-msvc\ x64-msvc\  <name>_msvc.exe         10
#   x86-v143, x64-v143  v143 14.44 (VS 2026 -T)   x86-win7\ x64-win7\  <name>_win7.exe         7 SP1
#   x86-xp, x64-xp      v141_xp (VS 2022)         x86-xp\ x64-xp\   <name>_xp.exe              XP SP3
#   arm64               llvm-mingw aarch64        arm64\            <name>_arm64.exe           10 on ARM
#   macos-arm64, macos-x86_64  clang of llvm-mingw + Apple's SDK (cross build, contributing/cross_macos.rst)
#                       one universal macOS package:  <name>_macOS_10.15+_universal-filesonly.tar.xz, .pkg
#                                                                                              macOS 10.15 / 11
#   Users see the OS, not the toolset (toolset names only in build folders, log, -Variants).
#   ImageSeq: static DevIL chain (v143 libs, also linked by v145/ClangCL; v141_xp libs for XP; llvm-mingw for ARM64;
#   macos-arm64 / macos-x86_64 for macOS).
#   pack      <name>-filesonly\ (licences, html\, sdk\c_loader\, the Windows folders above) + .7z, <name>-pdb.7z;
#             macOS: <name>_macOS_..-filesonly.tar.xz (helpers\make_macos_package.py: the usr/local layout of
#             the official macOS packages, both architectures joined into universal files)
#   installer (stage 'installer', Inno Setup scripts in distrib\WinInstaller); macOS: <name>_macOS_...pkg
#             (helpers\make_macos_pkg.py, the structure of the official macOS installers, unsigned like them)
#
# build_release.bat (the dev/test build) is independent: own build dirs (bld_*), own output; both share only
# build_info.cmake and the dependency prefixes under C:\avsplus_build_deps.
#
# Usage: make_release.ps1 [-Stages [upstream,]deps,build,check,docs,pack,installer] [-Variants ...] [-Tag name] [-ClangCL]
#        [-VcRedist both|redistonly|noredistonly]
param(
  [string[]]$Stages = @('deps', 'build', 'check', 'docs', 'pack'),
  [string[]]$Variants = @('x86-v145', 'x64-v145', 'x86-v143', 'x64-v143', 'x86-xp', 'x64-xp', 'arm64', 'macos-arm64', 'macos-x86_64'),
  [string]$Tag = '',
  [ValidateSet('auto', 'all', 'off')][string]$DepsBuild = $(if ($env:DEPS_BUILD) { $env:DEPS_BUILD } else { 'auto' }),
  [int]$Jobs = 8,
  [bool]$RefreshRedist = $true,   # download the latest VC_redist.<arch>.exe before the installers
  [switch]$ClangCL,               # also build x86/x64 with clang-cl: the default modern build, MSVC v145 becomes _msvc
  # x86/x64 Windows installers: with the VC++ redistributable, without it (<name>_no_vcredist*.exe), or both.
  # The ARM64 and macOS installers are not affected.
  [ValidateSet('both', 'redistonly', 'noredistonly')][string]$VcRedist = 'both'
)
$ErrorActionPreference = 'Stop'
# through make_release.bat (powershell -File) "-Variants a,b" arrives as one string "a,b": split it
$Stages   = @($Stages   | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Variants = @($Variants | ForEach-Object { $_ -split ',' } | Where-Object { $_ })

# ======================================================================================================
#  CONFIGURATION (machine specific: the release machine only)
# ======================================================================================================
$SourceRoot   = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$OutRoot      = Join-Path $PSScriptRoot 'release-out'          # final assets
$BuildRoot    = Join-Path $PSScriptRoot 'release-build'        # bld_rel_* build dirs, logs
$DepsRoot     = 'C:\avsplus_build_deps'
$LlvmMingw    = "$DepsRoot\llvm-mingw-20261020-ucrt-x86_64"
$SevenZip     = 'C:\Program Files\7-Zip\7z.exe'
# Inno Setup: 5.6.1 (unicode) for the main + XP installers, as 3.7.6 (5.5.7; 6.0 dropped XP); 6.x for ARM64 (as 3.7.6: 6.3.0)
# https://files.jrsoftware.org/is/5/innosetup-5.6.1-unicode.exe . Without IS5, IS6 is used and the XP installer gets MinVersion 6.1sp1 (not for XP)
$Iscc5        = 'C:\Program Files (x86)\Inno Setup 5\ISCC.exe'
$Iscc         = 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
# VC++ redistributables, in distrib\Prerequisites (keep.me): the Win7 installer gets the frozen 14.44 pair, the
# default (v145) installer the rolling VC_redist.<arch>.exe (refreshed below), the XP one the 14.27 pair (.iss default)
$VcRedistWin7X86 = 'VC_redist_14.44.35211.0.x86.exe'
$VcRedistWin7X64 = 'VC_redist_14.44.35211.0.x64.exe'
# Runtime downloads for the release notes of the _no_vcredist installers (the same links as keep.me), by suffix.
# The installers install both the 32 and the 64-bit AviSynth+, so both runtimes are listed.
$VcRuntimeNotes = [ordered]@{
  ''      = @{ win = 'Windows 10 and 11'; ver = 'the latest'
               x86 = 'https://aka.ms/vc14/vc_redist.x86.exe'; x64 = 'https://aka.ms/vc14/vc_redist.x64.exe' }
  '_win7' = @{ win = 'Windows 7 SP1, 8, 8.1'; ver = '14.44, the last one for Windows 7 (needs KB2999226 on Windows 7)'
               x86 = 'https://aka.ms/vs/17/release/vc_redist.x86.exe'; x64 = 'https://aka.ms/vs/17/release/vc_redist.x64.exe' }
  '_xp'   = @{ win = 'Windows XP SP3, Vista'; ver = '14.28.29213 (14.27 or 14.28: a newer one does not run on XP)'
               x86 = 'https://download.visualstudio.microsoft.com/download/pr/566435ac-4e1c-434b-b93f-aecc71e8cffc/0D59EC7FDBF05DE813736BF875CEA5C894FFF4769F60E32E87BD48406BBF0A3A/VC_redist.x86.exe'
               x64 = 'https://download.visualstudio.microsoft.com/download/pr/566435ac-4e1c-434b-b93f-aecc71e8cffc/B75590149FA14B37997C35724BC93776F67E08BFF9BD5A69FACBF41B3846D084/VC_redist.x64.exe' }
}
$Toolchain    = Join-Path $PSScriptRoot 'toolchains\llvm-mingw-aarch64.cmake'
$Helpers      = Join-Path $PSScriptRoot 'helpers'

# per variant: generator/toolset/arch, the dependency prefixes, and pub = the user-facing folder name
# (the v143 static libraries - DevIL chain, SoundTouch - link into v145 as well)
$Cfg = [ordered]@{
  'x86-v145' = @{ pub = 'x86'; gen = 'Visual Studio 18 2026'; arch = 'Win32'; ts = 'v145'; st = "$DepsRoot\v143-x86-32"; strm = 'x86'; devil = 'msvc-x86-v143'; modern = $true }
  'x64-v145' = @{ pub = 'x64'; gen = 'Visual Studio 18 2026'; arch = 'x64'; ts = 'v145'; st = "$DepsRoot\v143-x86-64"; strm = 'x64'; devil = 'msvc-x64-v143'; modern = $true }
  'x86-clangcl' = @{ pub = 'x86'; gen = 'Visual Studio 18 2026'; arch = 'Win32'; ts = 'clangcl'; st = "$DepsRoot\v143-x86-32"; strm = 'x86'; devil = 'msvc-x86-v143'; modern = $true }
  'x64-clangcl' = @{ pub = 'x64'; gen = 'Visual Studio 18 2026'; arch = 'x64'; ts = 'clangcl'; st = "$DepsRoot\v143-x86-64"; strm = 'x64'; devil = 'msvc-x64-v143'; modern = $true }
  'x86-v143' = @{ pub = 'x86-win7'; gen = 'Visual Studio 18 2026'; arch = 'Win32'; ts = 'v143'; st = "$DepsRoot\v143-x86-32"; strm = 'x86'; devil = 'msvc-x86-v143' }
  'x64-v143' = @{ pub = 'x64-win7'; gen = 'Visual Studio 18 2026'; arch = 'x64'; ts = 'v143'; st = "$DepsRoot\v143-x86-64"; strm = 'x64'; devil = 'msvc-x64-v143' }
  'x86-xp'   = @{ pub = 'x86-xp'; gen = 'Visual Studio 17 2022'; arch = 'Win32'; ts = 'v141_xp'; st = "$DepsRoot\xp-x86-32"; strm = 'x86'; devil = 'msvc-x86-v141_xp'; xp = $true }
  'x64-xp'   = @{ pub = 'x64-xp'; gen = 'Visual Studio 17 2022'; arch = 'x64'; ts = 'v141_xp'; st = "$DepsRoot\xp-x86-64"; strm = 'x64'; devil = 'msvc-x64-v141_xp'; xp = $true }
  'arm64'    = @{ pub = 'arm64'; gen = 'Ninja'; arch = 'arm64'; ts = 'llvm-mingw'; st = "$DepsRoot\mingw-arm64"; devil = 'mingw-arm64' }
  # macOS, cross-compiled: not in the Windows packs; the two are joined into one universal macOS package
  'macos-arm64'  = @{ pub = 'macos-arm64'; gen = 'Ninja'; arch = 'arm64'; ts = 'clang-macos'; st = "$DepsRoot\macos-arm64"; devil = 'macos-arm64'; mac = $true; min = '11.0' }
  'macos-x86_64' = @{ pub = 'macos-x86_64'; gen = 'Ninja'; arch = 'x86_64'; ts = 'clang-macos'; st = "$DepsRoot\macos-x86_64"; devil = 'macos-x86_64'; mac = $true; min = '10.15' }
}
# macOS cross build: Apple's SDK (extracted by helpers\extract_macos_sdk.py) and lld as ld64.lld, see cross_macos.rst
$MacSdk = "$DepsRoot\MacOSX27.2.sdk"
$MacLd  = "$DepsRoot\macos-ld\ld64.lld.exe"
if ($ClangCL) { $Variants = @(@('x86-clangcl', 'x64-clangcl') + $Variants | Select-Object -Unique) }
foreach ($v in $Variants) { if (-not $Cfg.Contains($v)) { throw "unknown variant '$v' (known: $($Cfg.Keys -join ', '))" } }
# clang-cl in the run: it is the default modern build (x86\ x64\, <name>.exe), MSVC v145 gets the -msvc / _msvc names
$HasClangCL = [bool]($Variants | Where-Object { $_ -like '*-clangcl' })
if ($HasClangCL) { $Cfg['x86-v145'].pub = 'x86-msvc'; $Cfg['x64-v145'].pub = 'x64-msvc' }
$ImageSeqLibsMsvc  = 'DevIL', 'jpeg-static', 'libpng16_static', 'tiff', 'squish', 'jasper', 'zlibstatic', 'lzma', 'jbig', 'deflatestatic', 'Lerc', 'zstd_static'
$ImageSeqLibsMingw = 'libIL', 'libjpeg', 'libpng16', 'libtiff', 'libsquish', 'libjasper', 'libz', 'liblzma', 'libjbig', 'libdeflate', 'libLerc', 'libzstd'
$MacVariants = @($Variants | Where-Object { $Cfg[$_].mac })
$WinVariants = @($Variants | Where-Object { -not $Cfg[$_].mac })

# ======================================================================================================
New-Item -ItemType Directory -Force $OutRoot, $BuildRoot | Out-Null
$Log = Join-Path $BuildRoot ("make_release_{0:yyyyMMdd_HHmmss}.log" -f (Get-Date))
function Log($m) { $l = "[{0:HH:mm:ss}] $m" -f (Get-Date); Write-Host $l; Add-Content $Log $l }
function Fail($m) { Log "ERROR: $m"; throw $m }
function Run($exe, [string[]]$a, [string]$what) {
  Add-Content $Log ">> $exe $($a -join ' ')"
  # Windows PowerShell 5.1 turns redirected native stderr (e.g. CMake message() without mode) into an
  # error record, which 'Stop' makes fatal. Only the exit code decides here. Lines go to the log as plain
  # text (*>> would write UTF-16 and wrap stderr lines in error records there).
  $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  try { & $exe @a 2>&1 | ForEach-Object { "$_" } | Add-Content $Log } finally { $ErrorActionPreference = $eap }
  if ($LASTEXITCODE -ne 0) { Fail "$what failed (exit $LASTEXITCODE), see $Log" }
}

# ---- build identification (same as build_release.bat) -------------------------------------------------
$infoCmd = Join-Path $BuildRoot 'build_info.cmd'
Run cmake @('-D', "REPO=$SourceRoot", '-D', "SRC=$SourceRoot\avs_core\core\version.h.in", '-D', "OUT=$infoCmd",
  '-P', (Join-Path $PSScriptRoot 'build_info.cmake')) 'build_info.cmake'
$Info = @{}
foreach ($l in Get-Content $infoCmd) { if ($l -match '^set "([A-Z_]+)=(.*)"$') { $Info[$matches[1]] = $matches[2] } }
$Name = "AviSynthPlus_$($Info.AVS_VER)_$($Info.BUILD_DATE)" + $(if ($Tag) { "_$Tag" } else { '' })
Log "release $Name  (r$($Info.BUILD_RNUM), $($Info.GIT_DESCRIBE)), stages: $($Stages -join ','), variants: $($Variants -join ',')"
if ($MacVariants) {
  foreach ($need in "$MacSdk\SDKSettings.json", $MacLd, "$LlvmMingw\bin\clang++.exe") {
    if (-not (Test-Path $need)) {
      Fail "macOS variants: missing $need (see contributing/cross_macos.rst), or leave out macos-arm64/macos-x86_64 (-Variants)"
    }
  }
}
# the macOS package names: universal when both are built, as the official macOS packages otherwise
$MacMin = if ($MacVariants.Count -eq 2) { '10.15' } elseif ($MacVariants) { $Cfg[$MacVariants[0]].min } else { '' }
$MacTag = if ($MacVariants.Count -eq 2) { 'universal' } elseif ($MacVariants) { $Cfg[$MacVariants[0]].arch } else { '' }
$MacName = "${Name}_macOS_$MacMin+_$MacTag"

# ======================================================================================================
#  STAGE deps
# ======================================================================================================
# DevIL chain id: msvc-<arch>-<toolset> (makedevil -Target msvc-<arch> -Toolset <toolset>) or mingw-arm64
function Get-DevilPrefix($d) { return "$DepsRoot\devil-$d" }
$DevilSrc     = 'C:\avsplus-build-deps\devil-src'      # makedevil.ps1's source clones
$SoundTouchSrc = 'C:\avsplus-build-deps\soundtouch'    # makesoundtouch.bat's clone (not pinned)
$SoundTouchUrl = 'https://codeberg.org/soundtouch/soundtouch'

# The git pins of makedevil.ps1 ($Pins table): name -> url, ref (tag or full commit), xp (an XP-only pin)
function Get-DevilPins {
  $h = [ordered]@{}
  foreach ($l in Get-Content (Join-Path $Helpers 'makedevil.ps1')) {
    if ($l -match "^\s*'([^']+)'\s*=\s*@\{\s*kind = 'git'; url = '([^']+)'; ref = '([^']+)'(.*)$") {
      $m = $matches   # the -match below replaces $matches
      $h[$m[1]] = @{ url = $m[2]; ref = $m[3]; xp = [bool]($m[4] -match "xp = 'only'") }
    }
  }
  return $h
}
# git with stderr and exit code ignored (Windows PowerShell 5.1 turns native stderr into errors under 'Stop')
function GitQ([string[]]$a) {
  $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  try { return @(& git @a 2>$null | ForEach-Object { "$_" }) } finally { $ErrorActionPreference = $eap }
}
# The commit a pin stands for: a full hash as is; a tag from the local source clone, else from the remote
# (git ls-remote, the ^{} line is the commit of an annotated tag). $null when it cannot be resolved (offline).
$PinCommits = @{}
function Resolve-Pin($name, $p) {
  if ($p.ref -match '^[0-9a-f]{40}$') { return $p.ref }
  $key = "$($p.url) $($p.ref)"
  if ($PinCommits.Contains($key)) { return $PinCommits[$key] }
  $c = $null
  if (Test-Path "$DevilSrc\$name\.git") { $c = @(GitQ @('-C', "$DevilSrc\$name", 'rev-parse', '-q', '--verify', "refs/tags/$($p.ref)^{commit}"))[0] }
  if (-not $c) {
    $l = GitQ @('ls-remote', $p.url, "refs/tags/$($p.ref)", "refs/tags/$($p.ref)^{}")
    $pick = @(@($l | Where-Object { $_ -match '\^\{\}$' }) + @($l | Where-Object { $_ -notmatch '\^\{\}$' }) | Where-Object { $_ })
    if ($pick) { $c = ($pick[0] -split '\s+')[0] }
  }
  $PinCommits[$key] = $c
  return $c
}
# '1.6.59' -> '00000001.00000006.00000059', comparable as text
function Get-VersionKey([string]$v) { return (($v -split '\.') | ForEach-Object { '{0:D8}' -f [long]$_ }) -join '.' }
# Report only: release tags upstream newer than what is pinned (DevIL chain) or cloned (SoundTouch).
# The pins are changed by hand in helpers\makedevil.ps1; a newer version may break the XP or ARM64 builds.
function Show-Upstream {
  Log 'upstream check (report only; pins: helpers\makedevil.ps1, SoundTouch: its clone)'
  $items = @()
  $pins = Get-DevilPins
  foreach ($n in $pins.Keys) { $items += @{ name = $n; url = $pins[$n].url; ref = $pins[$n].ref; xp = $pins[$n].xp; dir = "$DevilSrc\$n" } }
  if (Test-Path "$SoundTouchSrc\.git") {
    $items += @{ name = 'SoundTouch'; url = $SoundTouchUrl; ref = @(GitQ @('-C', $SoundTouchSrc, 'rev-parse', 'HEAD'))[0]; dir = $SoundTouchSrc; clone = $true }
  }
  $updates = 0
  foreach ($it in $items) {
    $tags = @(GitQ @('ls-remote', '--tags', '--refs', $it.url) | ForEach-Object { ($_ -split 'refs/tags/')[1] } | Where-Object { $_ })
    if (-not $tags) { Log ("  {0,-14} upstream not reachable" -f $it.name); continue }
    # the pinned version: the tag itself, or for a commit the newest tag before it (local clone)
    $isCommit = $it.ref -match '^[0-9a-f]{40}$'
    $base = if ($isCommit) { @(GitQ @('-C', $it.dir, 'describe', '--tags', '--abbrev=0', $it.ref))[0] } else { $it.ref }
    $what = if ($isCommit) { "commit $($it.ref.Substring(0, 10))" + $(if ($base) { " (after $base)" } else { '' }) } else { $it.ref }
    if ($isCommit -and -not $base) {
      # no tag before the commit in the clone (e.g. a shallow fetch): show the newest release, compare by hand
      $rel = $tags | Where-Object { $_ -match '^v?\d+(?:\.\d+)*$' } | Sort-Object { Get-VersionKey ($_ -replace '^v', '') } | Select-Object -Last 1
      Log ("  {0,-14} {1}: newest release upstream {2} (compare by hand)" -f $it.name, $what, $(if ($rel) { $rel } else { 'none' })); continue
    }
    if ($base -notmatch '^(.*?)(\d+(?:\.\d+)*)$') { Log ("  {0,-14} {1}: no release tag to compare" -f $it.name, $what); continue }
    $pfx = $matches[1]; $ver = $matches[2]
    $rx = '^' + [regex]::Escape($pfx) + '(\d+(?:\.\d+)*)$'   # stable releases with the same naming only (no rc)
    $newest = $tags | Where-Object { $_ -match $rx } | Sort-Object { Get-VersionKey $_.Substring($pfx.Length) } | Select-Object -Last 1
    $nv = if ($newest) { $newest.Substring($pfx.Length) } else { $ver }
    $note = if ($it.xp) { ' (XP pin: kept on purpose)' } else { '' }
    if ((Get-VersionKey $nv) -gt (Get-VersionKey $ver)) {
      if (-not $it.xp) { $updates++ }; Log ("  {0,-14} {1} -> newer upstream: {2}{3}" -f $it.name, $what, $newest, $note)
    } else { Log ("  {0,-14} {1}: newest{2}" -f $it.name, $what, $note) }
  }
  Log "upstream check: $updates with a newer release"
}

if ($Stages -contains 'upstream' -and $Stages -notcontains 'deps') { Log '== stage upstream'; Show-Upstream }
if ($Stages -contains 'deps') {
  Log '== stage deps'
  Show-Upstream
  if ($DepsBuild -ne 'off') {
    # strmbase (DirectShowSource): v141_xp, serves all MSVC variants
    if ($DepsBuild -eq 'all' -or -not (Test-Path "$DepsRoot\strmbase\x64\strmbase.lib")) {
      Run cmd.exe @('/c', (Join-Path $Helpers 'makestrmbase.bat')) 'makestrmbase'
    }
    # SoundTouch (TimeStretch): five prefixes
    $stMissing = $Cfg.Values | Where-Object { -not (Test-Path "$($_.st)\lib\SoundTouch.lib") -and -not (Test-Path "$($_.st)\lib\libSoundTouch.a") }
    if ($DepsBuild -eq 'all' -or $stMissing) { Run cmd.exe @('/c', (Join-Path $Helpers 'makesoundtouch.bat')) 'makesoundtouch' }
    # DevIL chains (static): v143 (modern + Win7), v141_xp (XP), llvm-mingw (ARM64)
    $chains = $Variants | ForEach-Object { $Cfg[$_].devil } | Sort-Object -Unique
    foreach ($c in $chains) {
      $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Helpers 'makedevil.ps1'))
      if ($c -match '^(msvc-x(?:86|64))-(.+)$') { $a += @('-Target', $matches[1], '-Toolset', $matches[2]) } else { $a += @('-Target', $c) }
      if ($DepsBuild -eq 'all') { $a += '-Clean' }
      $stamp = Join-Path (Get-DevilPrefix $c) 'deps_stamp.txt'
      # auto: rebuild when the stamp is missing or a library was built from another commit than its pin
      # (tags resolved to their commit: the stamp records commits, so a bumped tag is noticed too)
      $need = $DepsBuild -eq 'all' -or -not (Test-Path $stamp)
      if (-not $need) {
        $pins = Get-DevilPins
        foreach ($l in Get-Content $stamp) {
          $f = $l -split ' '   # <name> <url> <commit>; libsquish (tar) and the toolset line do not match
          if ($f.Count -ne 3 -or -not $pins.Contains($f[0])) { continue }
          $want = Resolve-Pin $f[0] $pins[$f[0]]
          if (-not $want) { Log "WARNING: $c : pin $($f[0]) $($pins[$f[0]].ref) not resolved (offline?), not compared"; continue }
          if ($want -ne $f[2]) { Log "$c : $($f[0]) pinned $($pins[$f[0]].ref) ($($want.Substring(0, 10))), built from $($f[2].Substring(0, 10))"; $need = $true }
        }
      }
      if ($need) { Log "makedevil $c"; Run powershell.exe $a "makedevil $c" } else { Log "DevIL chain $c up to date" }
    }
  }
}

# ======================================================================================================
#  STAGE build
# ======================================================================================================
function Bld($v) { Join-Path $BuildRoot "bld_rel_$v" }
if ($Stages -contains 'build') {
  Log '== stage build'
  foreach ($v in $Variants) {
    $c = $Cfg[$v]; $b = Bld $v
    Log "build $v ($($c.gen), $($c.ts), $($c.arch))"
    if (Test-Path $b) { Remove-Item -Recurse -Force $b }
    $dp = Get-DevilPrefix $c.devil; $dpf = $dp -replace '\\', '/'
    $opt = @('-DENABLE_PLUGINS=ON', '-DBUILD_IMAGESEQ=ON', '-DBUILD_TIMESTRETCH=ON')
    if ($c.mac) {
      # cross build (toolchains\clang-macos-<arch>.cmake: install prefix /usr/local, install names @rpath/); the
      # packages are made from the build folder (make_macos_package.py), no install step
      $opt += @("-DCMAKE_TOOLCHAIN_FILE=$((Join-Path $PSScriptRoot "toolchains\clang-macos-$($c.arch).cmake") -replace '\\','/')",
        "-DAVS_LLVM_MINGW_ROOT=$($LlvmMingw -replace '\\','/')", "-DAVS_MACOS_SDK=$($MacSdk -replace '\\','/')",
        "-DAVS_MACOS_LD=$($MacLd -replace '\\','/')", '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_VDUBFILTER=OFF', '-DBUILD_DIRECTSHOWSOURCE=OFF',
        "-DSOUNDTOUCH_LINK_LIBRARIES=$($c.st -replace '\\','/')/lib/libSoundTouch.a", "-DSOUNDTOUCH_INCLUDE_DIRS=$($c.st -replace '\\','/')/include/soundtouch",
        "-DIL_LIBRARIES=$(($ImageSeqLibsMingw | ForEach-Object { "$dpf/lib/$_.a" }) -join ';')", "-DILU_LIBRARIES=$dpf/lib/libILU.a",
        "-DIL_INCLUDE_DIR=$dpf/include/IL", '-DCMAKE_CXX_FLAGS=-DIL_STATIC_LIB')
      Run cmake (@('-S', $SourceRoot, '-B', $b, '-G', 'Ninja') + $opt) "configure $v"
      Run cmake @('--build', $b, '--parallel', "$Jobs") "build $v"
    } elseif ($c.gen -eq 'Ninja') {
      $opt += @("-DCMAKE_TOOLCHAIN_FILE=$($Toolchain -replace '\\','/')", "-DAVS_LLVM_MINGW_ROOT=$($LlvmMingw -replace '\\','/')",
        '-DCMAKE_BUILD_TYPE=Release', '-DENABLE_INTEL_SIMD=OFF', '-DBUILD_VDUBFILTER=OFF', '-DBUILD_DIRECTSHOWSOURCE=OFF',
        "-DSOUNDTOUCH_LINK_LIBRARIES=$($c.st -replace '\\','/')/lib/libSoundTouch.a", "-DSOUNDTOUCH_INCLUDE_DIRS=$($c.st -replace '\\','/')/include/soundtouch",
        "-DIL_LIBRARIES=$(($ImageSeqLibsMingw | ForEach-Object { "$dpf/lib/$_.a" }) -join ';')", "-DILU_LIBRARIES=$dpf/lib/libILU.a",
        "-DIL_INCLUDE_DIR=$dpf/include/IL", '-DCMAKE_CXX_FLAGS=-DIL_STATIC_LIB',
        '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -g -gcodeview', '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -g -gcodeview',
        '-DAVS_MINGW_RELEASE_LINK_EXTRA=-Wl,--pdb= -Wl,-Xlink=/pdbaltpath:%_PDB%', "-DCMAKE_INSTALL_PREFIX=$((Join-Path $b 'install') -replace '\\','/')")
      Run cmake (@('-S', $SourceRoot, '-B', $b, '-G', 'Ninja') + $opt) "configure $v"
      Run cmake @('--build', $b, '--parallel', "$Jobs") "build $v"
      Run cmake @('--install', $b) "install $v"
    } else {
      $tsArg = if ($c.ts -eq 'clangcl') { 'ClangCL' } else { $c.ts }
      $strmInc = "$DepsRoot\strmbase\include" -replace '\\', '/'
      $strmLib = "$DepsRoot\strmbase\$($c.strm)\strmbase.lib" -replace '\\', '/'
      $opt += @('-DENABLE_INTEL_SIMD=ON', '-DBUILD_DIRECTSHOWSOURCE=ON',
        "-DDSHOWSRC_BASECLASSES_PATH=$strmInc", "-DDSHOWSRC_BASECLASSES_LIB=$strmLib",
        "-DSOUNDTOUCH_LINK_LIBRARIES=$($c.st)\lib\SoundTouch.lib", "-DSOUNDTOUCH_INCLUDE_DIRS=$($c.st)\include\soundtouch")
      # ImageSeq: the static DevIL chain of the variant's toolset (XP: the v141_xp chain), the same way for all
      $opt += @("-DIL_LIBRARIES=$(($ImageSeqLibsMsvc | ForEach-Object { "$dpf/lib/$_.lib" }) -join ';')",
        "-DILU_LIBRARIES=$dpf/lib/ILU.lib", "-DIL_INCLUDE_DIR=$dpf/include/IL",
        '-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /W3 /GR /EHsc -DIL_STATIC_LIB')
      if ($c.xp) {
        $opt += '-DWINXP_SUPPORT=ON'
        if ($c.arch -eq 'Win32') { $opt += '-DMSVC_CPU_ARCH=SSE2' }
      } else {
        $opt += '-DWINXP_SUPPORT=OFF'
      }
      # Release code (/O2 /Ob2) + PDB: /Zi, linked with /DEBUG but keeping /OPT:REF /OPT:ICF (which /DEBUG turns off
      # by default)
      $opt += @('-DCMAKE_CXX_FLAGS_RELEASE=/MD /O2 /Ob2 /DNDEBUG /Zi', '-DCMAKE_C_FLAGS_RELEASE=/MD /O2 /Ob2 /DNDEBUG /Zi',  # /MD: the runtime comes from these flags here (old CMake policy)
        '-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=/DEBUG /OPT:REF /OPT:ICF /INCREMENTAL:NO')
      Run cmake (@('-S', $SourceRoot, '-B', $b, '-G', $c.gen, '-A', $c.arch, '-T', $tsArg) + $opt) "configure $v"
      # /PDBALTPATH:%_PDB% records only the PDB file name in the DLL, not the build folder. Given in the LINK environment
      # variable (read by link.exe and lld-link): through CMake the VS generator escapes the % and the DLL then records
      # "%AviSynth.pdb%" (link.exe) or "%%_PDB%%" (lld-link)
      $env:LINK = '/PDBALTPATH:%_PDB%'
      try { Run cmake @('--build', $b, '--config', 'Release', '--', "/maxcpucount:$Jobs", '/nodeReuse:false', '/v:minimal') "build $v" }
      finally { Remove-Item Env:LINK -ErrorAction SilentlyContinue }
    }
  }
}

# ======================================================================================================
#  STAGE check (binary checks; a failure stops the release)
# ======================================================================================================
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$Dumpbin = (Get-ChildItem "$vs\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" | Select-Object -Last 1).FullName
$Objdump = "$LlvmMingw\bin\llvm-objdump.exe"
function Get-VariantFiles($v) {
  $b = Bld $v
  if ($Cfg[$v].mac) {
    # the real file is libavisynth.X.Y.Z.dylib (the others are links to it)
    $core = Get-ChildItem "$b\avs_core" -Filter 'libavisynth.*.dylib' | Where-Object { $_.Name -match '^libavisynth\.\d+\.\d+\.\d+\.dylib$' } | Select-Object -First 1
    return @{ core = $(if ($core) { $core.FullName } else { "$b\avs_core\libavisynth.X.Y.Z.dylib" })
              plugins = @(Get-ChildItem "$b\plugins" -Recurse -Filter 'lib*.dylib' -File | ForEach-Object FullName) }
  }
  if ($Cfg[$v].gen -eq 'Ninja') {
    $i = Join-Path $b 'install'
    return @{ core = "$i\bin\AviSynth.dll"; plugins = @(Get-ChildItem "$i\lib\avisynth" -Filter *.dll | ForEach-Object FullName) }
  }
  return @{ core = "$b\Output\AviSynth.dll"; plugins = @(Get-ChildItem "$b\Output\plugins" -Filter *.dll | ForEach-Object FullName) }
}
# KERNEL32/ADVAPI32 functions that exist only from Vista (or later) on: an XP DLL must not import them
$VistaApis = '^(GetTickCount64|.*SRWLock.*|.*ConditionVariable.*|InitOnce\w+|CreateSymbolicLink\w*|GetFinalPathNameByHandle\w*|' +
  'InitializeCriticalSectionEx|Create(Event|Mutex|Semaphore|WaitableTimer)Ex\w*|GetFileInformationByHandleEx|' +
  'SetFileInformationByHandle|CompareStringEx|LCMapStringEx|GetLocaleInfoEx|\w*LocaleName\w*|' +
  'GetPhysicallyInstalledSystemMemory|QueryFullProcessImageName\w*|GetCurrentProcessorNumber\w*|CancelIoEx|' +
  '\w*Threadpool\w*|GetErrorMode|SetThreadErrorMode|K32\w+|GetDynamicTimeZoneInformation|Fls(Alloc|Free|GetValue|SetValue)|' +
  'GetThreadId|GetProcessIdOfThread|GetSystemTimePreciseAsFileTime|GetLogicalProcessorInformationEx|CreateFile2|RegGetValue\w*)$'
if ($Stages -contains 'check') {
  Log '== stage check'
  $problems = @()
  foreach ($v in $Variants) {
    $f = Get-VariantFiles $v; $all = @($f.core) + $f.plugins
    $expected = if ($Cfg[$v].gen -eq 'Ninja') { 4 } else { 6 }   # ConvertStacked DirectShowSource ImageSeq Shibatch TimeStretch VDubFilter
    if ($f.plugins.Count -ne $expected) { $problems += "$v`: $($f.plugins.Count) plugins, expected $expected" }
    if ($Cfg[$v].mac) {
      # macOS: only system libraries, install name @rpath/<name> (a backslash there: the Windows-host generator bug the
      # toolchain works around), the target CPU and macOS version, an ad hoc signature on arm64 (required there), and the
      # plugin folder compiled into the core
      $cpuWant = if ($Cfg[$v].arch -eq 'arm64') { 'ARM64' } else { 'X86_64' }
      $SdkLibcxx = [regex]::Match((Get-Content -Raw "$MacSdk\usr\include\c++\v1\__config"), 'define _LIBCPP_VERSION (\d+)').Groups[1].Value
      foreach ($lib in $all) {
        if (-not (Test-Path $lib)) { $problems += "$v`: missing $lib"; continue }
        $leaf = Split-Path $lib -Leaf
        $hdr = & $Objdump --macho --private-headers $lib | Out-String
        $used = [regex]::Matches($hdr, 'cmd LC_LOAD_DYLIB\s+cmdsize \d+\s+name (\S+)') | ForEach-Object { $_.Groups[1].Value }
        $bad = $used | Where-Object { $_ -notmatch '^/usr/lib/(libSystem\.B|libc\+\+\.1)\.dylib$' }
        if ($bad) { $problems += "$v`: $leaf uses $($bad -join ', ')" }
        $id = [regex]::Match($hdr, 'cmd LC_ID_DYLIB\s+cmdsize \d+\s+name (\S+)').Groups[1].Value
        if ($id -notmatch '^@rpath/[^\\/]+\.dylib$') { $problems += "$v`: $leaf install name '$id', expected @rpath/<name>" }
        $minos = [regex]::Match($hdr, 'minos ([\d.]+)').Groups[1].Value
        if ($minos -ne $Cfg[$v].min) { $problems += "$v`: $leaf minimum macOS $minos, expected $($Cfg[$v].min)" }
        $mh = & $Objdump --macho --private-header $lib | Out-String   # the Mach header: magic, cputype, ...
        if ($mh -notmatch "MH_MAGIC_64\s+$cpuWant\s") { $problems += "$v`: $leaf is not $cpuWant code" }
        if ($Cfg[$v].arch -eq 'arm64' -and $hdr -notmatch 'LC_CODE_SIGNATURE') { $problems += "$v`: $leaf has no code signature (arm64 needs one)" }
        # compiled with the SDK's libc++ headers, not llvm-mingw's: the abi tags of the inline functions carry the
        # libc++ version; llvm-mingw's headers call libc++.dylib functions older macOS lacks (std::__hash_memory:
        # a call to address 0 on macOS 15)
        # (mangled as B<length><letters><version>, e.g. B9nqe230104 for libc++ 23.1.4)
        $tags = [regex]::Matches([IO.File]::ReadAllText($lib, [Text.Encoding]::ASCII), 'B\d{1,2}[a-z]{1,4}(\d{6})') |
          ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
        $foreign = $tags | Where-Object { $_ -ne $SdkLibcxx }
        if ($foreign) { $problems += "$v`: $leaf compiled with libc++ headers $($foreign -join ', '), not the SDK's $SdkLibcxx" }
        $binds = & $Objdump --macho --bind --lazy-bind $lib | Out-String
        if ($binds -match '__hash_memory') { $problems += "$v`: $leaf imports std::__hash_memory (not in libc++ of older macOS)" }
      }
      if ((Test-Path $f.core) -and -not (Select-String -Path $f.core -Pattern '/usr/local/lib/avisynth' -SimpleMatch -Quiet)) {
        $problems += "$v`: the core does not hold the plugin folder /usr/local/lib/avisynth"
      }
      continue
    }
    foreach ($dll in $all) {
      if (-not (Test-Path $dll)) { $problems += "$v`: missing $dll"; continue }
      if ($Cfg[$v].gen -eq 'Ninja') {
        $imp = & $Objdump -p $dll | Select-String 'DLL Name: (.+)$' | ForEach-Object { $_.Matches[0].Groups[1].Value }
        $bad = $imp | Where-Object { $_ -match 'libc\+\+|libunwind|libwinpthread|libgcc|libstdc' }
        if ($bad) { $problems += "$v`: $(Split-Path $dll -Leaf) imports $($bad -join ',')" }
      } else {
        $h = & $Dumpbin /headers $dll | Out-String
        $sub = [regex]::Match($h, '([\d.]+) subsystem version').Groups[1].Value
        $want = if ($Cfg[$v].xp) { if ($Cfg[$v].arch -eq 'x64') { '5.02' } else { '5.01' } } else { '6.00' }   # v145: measured below
        if ($sub -ne $want) { $problems += "$v`: $(Split-Path $dll -Leaf) subsystem $sub, expected $want" }
        if ($Cfg[$v].xp) {
          # XP: no import of a Vista+ API (e.g. zstd's multithreading: condition variables). Builds silently, but the
          # DLL then does not load on XP ("entry point not found"). A list of the usual suspects, not complete.
          $imps = & $Dumpbin /imports $dll | Select-String '^\s+[0-9A-F]+\s+(\w+)\s*$' | ForEach-Object { $_.Matches[0].Groups[1].Value }
          $vista = $imps | Where-Object { $_ -match $VistaApis }
          if ($vista) { $problems += "$v`: $(Split-Path $dll -Leaf) imports Vista+ functions: $(($vista | Sort-Object -Unique) -join ', ')" }
        }
      }
    }
    # PDB reference: exactly <dll name>.pdb (no build machine folder, no unexpanded/escaped %_PDB%)
    foreach ($dll in $all) {
      if (-not (Test-Path $dll)) { continue }
      # llvm-readobj prints the CodeView record (PDBFileName) for MSVC, lld-link and llvm-mingw DLLs alike
      $hd = & "$LlvmMingw\bin\llvm-readobj.exe" --coff-debug-directory $dll | Out-String
      $pdbRef = [regex]::Match($hd, 'PDBFileName: (.*)').Groups[1].Value.Trim()
      $want = [IO.Path]::GetFileNameWithoutExtension($dll) + '.pdb'
      if (-not $pdbRef) { $problems += "${v}: $(Split-Path $dll -Leaf) has no PDB reference" }
      elseif ($pdbRef -ne $want) { $problems += "${v}: $(Split-Path $dll -Leaf) records PDB '$pdbRef', expected '$want'" }
    }
  }
  if ($problems) { $problems | ForEach-Object { Log "CHECK: $_" }; Fail "$($problems.Count) check(s) failed" }
  Log 'checks passed'
}

# ======================================================================================================
#  STAGE docs (sphinx HTML, shipped in the files-only pack as html\, as 3.7.6)
# ======================================================================================================
$DocsHtml = "$SourceRoot\distrib\docs\english\build\html"
if ($Stages -contains 'docs') {
  Log '== stage docs'
  Run python @('-m', 'sphinx', '-b', 'html', '-q', "$SourceRoot\distrib\docs\english\source", $DocsHtml) 'sphinx'
}

# ======================================================================================================
#  STAGE pack (files-only tree as 3.7.6 + sdk\c_loader, and the .7z)
# ======================================================================================================
if ($Stages -contains 'pack') {
  Log '== stage pack'
  if ($WinVariants) {   # the Windows packs
  $P = Join-Path $OutRoot "$Name-filesonly"
  if (Test-Path $P) { Remove-Item -Recurse -Force $P }
  New-Item -ItemType Directory -Force $P | Out-Null
  foreach ($lic in 'gpl.txt', 'lgpl_for_used_libs.txt', 'OFL.TXT') { Copy-Item "$SourceRoot\distrib\$lic" $P }
  if (-not (Test-Path "$DocsHtml\index.html")) { Fail "no HTML docs at $DocsHtml (run stage docs)" }
  Copy-Item $DocsHtml "$P\html" -Recurse
  Copy-Item "$SourceRoot\distrib\FilterSDK\c_loader" "$P\sdk\c_loader" -Recurse -Force
  foreach ($v in $WinVariants) {
    $b = Bld $v; $d = Join-Path $P $Cfg[$v].pub
    if ($Cfg[$v].gen -eq 'Ninja') {
      Copy-Item "$b\install" $d -Recurse        # unmodified install tree (bin, lib, lib\avisynth, lib\pkgconfig, include, share)
      continue
    }
    New-Item -ItemType Directory -Force "$d\plugins", "$d\c_api", "$d\system" | Out-Null
    Copy-Item "$b\Output\AviSynth.dll" $d
    Copy-Item "$b\avs_core\Release\AviSynth.lib" "$d\c_api"
    # .exp: written by link.exe only (as in 3.7.6), lld-link (clang-cl) does not; not needed to link against AviSynth
    if (Test-Path "$b\avs_core\Release\AviSynth.exp") { Copy-Item "$b\avs_core\Release\AviSynth.exp" "$d\c_api" }
    Copy-Item "$b\Output\include" "$d\include" -Recurse
    Get-ChildItem "$b\Output\plugins" -Filter *.dll | Copy-Item -Destination "$d\plugins"
    # system\ stays empty for all variants (3.7.6: DevIL.dll of the DevIL SDK for XP; now DevIL is static there too)
  }
  # PDBs (separate asset): same layout as the binaries, <variant>\AviSynth.pdb, <variant>\plugins\<plugin>.pdb
  $PP = Join-Path $OutRoot "$Name-pdb"
  if (Test-Path $PP) { Remove-Item -Recurse -Force $PP }
  foreach ($v in $WinVariants) {
    $f = Get-VariantFiles $v; $b = Bld $v
    foreach ($dll in @($f.core) + $f.plugins) {
      $pdbName = [IO.Path]::GetFileNameWithoutExtension($dll) + '.pdb'
      $pdb = Get-ChildItem $b -Recurse -Filter $pdbName -File | Where-Object { $_.FullName -notmatch '\\(obj|CMakeFiles)\\|\\[^\\]+\.dir\\' } | Select-Object -First 1
      if (-not $pdb) { Fail "${v}: no $pdbName in $b" }
      $pub = $Cfg[$v].pub; $dst = if ($dll -eq $f.core) { "$PP\$pub" } else { "$PP\$pub\plugins" }
      New-Item -ItemType Directory -Force $dst | Out-Null
      Copy-Item $pdb.FullName $dst
    }
  }
  $zp = Join-Path $OutRoot "$Name-pdb.7z"
  if (Test-Path $zp) { Remove-Item -Force $zp }
  Run $SevenZip @('a', '-mx=9', '-mmt=on', $zp, $PP) '7-Zip (pdb)'
  Log ("pdb: {0} ({1:N0} bytes)" -f $zp, (Get-Item $zp).Length)

  $z = Join-Path $OutRoot "$Name-filesonly.7z"
  if (Test-Path $z) { Remove-Item -Force $z }
  Run $SevenZip @('a', '-mx=9', '-mmt=on', $z, $P) '7-Zip'
  Log ("pack: {0} ({1:N0} bytes)" -f $z, (Get-Item $z).Length)
  # which 7-Zip can extract the packs (for the release notes). 7-Zip 23.00+ applies its ARM64 filter (method 0A) to
  # ARM64 DLLs automatically; 7-Zip before 23.00 then reports "Unsupported method" for those files (the 3.7.6 pack had
  # it). Current 7-Zip still runs on XP/2000, so an XP user just needs a current 7-Zip.
  foreach ($arc in $zp, $z) {
    $methods = @(& $SevenZip l -slt $arc | Select-String '^Method = (.+)$' | ForEach-Object { $_.Matches[0].Groups[1].Value -split ' ' } |
      ForEach-Object { ($_ -split ':')[0] } | Where-Object { $_ } | Sort-Object -Unique)
    $need = if ($methods -contains 'RISCV') { '24.03' } elseif ($methods -contains '0A' -or $methods -contains 'ARM64') { '23.00' } else { '9.20' }
    Log ("{0}: methods {1}, extracts with 7-Zip {2} or newer" -f (Split-Path $arc -Leaf), ($methods -join ' '), $need)
  }
  }
  # macOS: the usr/local tree of the official macOS packages, universal when both architectures were built
  if ($MacVariants) {
    $t = Join-Path $OutRoot "$MacName-filesonly.tar.xz"
    if (Test-Path $t) { Remove-Item -Force $t }
    $a = @('-I', (Join-Path $Helpers 'make_macos_package.py'), '--source', $SourceRoot, '--top', "$MacName-filesonly", '--out', $t)
    foreach ($v in $MacVariants) { $a += @("--$($Cfg[$v].arch)", (Bld $v)) }
    Run python $a 'make_macos_package'
    Log ("macOS pack: {0} ({1:N0} bytes)" -f $t, (Get-Item $t).Length)
  }
}

# ======================================================================================================
#  STAGE installer (Inno Setup; scripts in distrib\WinInstaller, driven by /D defines)
#    main  : x86 + x64 (v143), MinVersion Win7 SP1, the 14.44 VC++ redistributable (as 3.7.6), docs + SDK components
#    xp    : x86-xp + x64-xp, the 14.27 XP redistributable included (script default). Inno Setup 5.6.1 (the last one
#            supporting XP) with MinVer=5.1sp3; without it Inno Setup 6 with 6.1sp1 (6.3+/7.x reject < 6.1): not for XP.
#    arm64 : the cmake --install tree as usr\aarch64-w64-mingw32 (the script's layout), docs + SDK on
#    _no_vcredist: every x86/x64 installer above also gets a twin without the VC++ redistributable
#            (/DNO_VC_REDIST, same binaries and MinVersion): <name>_no_vcredist[_win7|_msvc|_xp].exe, and the
#            release notes section <name>-release-notes-vcredist.md. Which ones are uploaded is decided at
#            release time. -VcRedist both (default) | redistonly | noredistonly (no redist download then).
# ======================================================================================================
if ($Stages -contains 'installer') {
  Log '== stage installer'
  if ($WinVariants) {   # the Windows installers (Inno Setup)
  if (-not (Test-Path $Iscc)) { Fail "ISCC (Inno Setup 6) not found: $Iscc" }
  $HaveIs5 = Test-Path $Iscc5
  if (-not $HaveIs5) { Log "WARNING: Inno Setup 5 not found ($Iscc5): main + XP installers with Inno Setup 6, the XP one will not run on XP" }
  if (-not (Test-Path "$DocsHtml\index.html")) { Fail "no HTML docs at $DocsHtml (run stage docs)" }
  $S = Join-Path $BuildRoot 'installer-stage'
  if (Test-Path $S) { Remove-Item -Recurse -Force $S }
  foreach ($v in $WinVariants) {
    $b = Bld $v
    if ($Cfg[$v].gen -eq 'Ninja') {
      $t = "$S\arm64\usr\aarch64-w64-mingw32"; New-Item -ItemType Directory -Force (Split-Path $t) | Out-Null
      Copy-Item "$b\install" $t -Recurse
    } else {
      Copy-Item "$b\Output" "$S\$v\Output" -Recurse
    }
  }
  # the rolling redistributable (v145 build) is refreshed before every release (distrib\Prerequisites\keep.me);
  # the 14.44 and 14.27 ones are frozen and kept under their versioned names
  if ($RefreshRedist -and $VcRedist -ne 'noredistonly') {
    foreach ($a in 'x86', 'x64', 'arm64') {
      $dst = "$SourceRoot\distrib\Prerequisites\VC_redist.$a.exe"; $tmp = "$dst.download"
      Run curl.exe @('-sSL', '--fail', '-o', $tmp, "https://aka.ms/vc14/vc_redist.$a.exe") "download VC_redist.$a.exe"
      $sig = Get-AuthenticodeSignature $tmp
      if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') { Fail "VC_redist.$a.exe: signature not valid ($($sig.Status))" }
      Move-Item -Force $tmp $dst
      Log ("VC_redist.{0}.exe refreshed: {1}" -f $a, (Get-Item $dst).VersionInfo.ProductVersion)
    }
  }
  $wi = "$SourceRoot\distrib\WinInstaller"
  $innoJobs = @()
  if ($Variants -contains 'x86-v143' -and $Variants -contains 'x64-v143') {
    # Windows 7 SP1 / 8.x: the frozen 14.44 redistributable
    $innoJobs += @{ iss = 'avisynth+.iss'; out = "${Name}_win7"; is5 = $true; d = @("/DBuildDir32=$S\x86-v143", "/DBuildDir64=$S\x64-v143", '/DMinVer=6.1sp1', '/DWITH_VC_REDIST', "/DVcRedistX86=$VcRedistWin7X86", "/DVcRedistX64=$VcRedistWin7X64"); sfx = '_win7' }
  }
  # Windows 10+ (modern builds): the rolling (latest) redistributable, installed as VC_redist.x86/x64.exe (script
  # defaults). clang-cl, when built, is the default <name>.exe and MSVC v145 the <name>_msvc.exe
  $modernJobs = @(@{ ts = 'clangcl'; sfx = '' }, @{ ts = 'v145'; sfx = $(if ($HasClangCL) { '_msvc' } else { '' }) })
  foreach ($m in $modernJobs) {
    if ($Variants -contains "x86-$($m.ts)" -and $Variants -contains "x64-$($m.ts)") {
      $innoJobs += @{ iss = 'avisynth+.iss'; out = "$Name$($m.sfx)"; is5 = $true; d = @("/DBuildDir32=$S\x86-$($m.ts)", "/DBuildDir64=$S\x64-$($m.ts)", '/DMinVer=10.0', '/DWITH_VC_REDIST'); sfx = $m.sfx }
    }
  }
  if ($Variants -contains 'x86-xp' -and $Variants -contains 'x64-xp') {
    $xpMin = if ($HaveIs5) { '5.1sp3' } else { '6.1sp1' }   # IS 6.3+/7.x: MinVersion >= 6.1 (6.2.x accepted 6.0)
    $innoJobs += @{ iss = 'avisynth+.iss'; out = "${Name}_xp"; is5 = $true; d = @("/DBuildDir32=$S\x86-xp", "/DBuildDir64=$S\x64-xp", "/DMinVer=$xpMin"); sfx = '_xp' }
  }
  # the twins without a redistributable: same binaries and MinVersion, the redist defines replaced by NO_VC_REDIST
  # (-VcRedist picks which set is made; the ARM64 installer has no redistributable and is always made)
  $twinJobs = @($innoJobs | ForEach-Object {
    @{ iss = $_.iss; out = "${Name}_no_vcredist$($_.sfx)"; is5 = $_.is5
       d = @(@($_.d | Where-Object { $_ -notmatch '^/D(WITH_VC_REDIST|VcRedist)' }) + '/DNO_VC_REDIST') } })
  $innoJobs = switch ($VcRedist) { 'redistonly' { @($innoJobs) } 'noredistonly' { $twinJobs } default { @($innoJobs) + $twinJobs } }
  $innoJobs = @($innoJobs | Where-Object { $_ })
  if ($Variants -contains 'arm64') {
    $innoJobs += @{ iss = 'avisynth+_arm64.iss'; out = "${Name}_arm64"; d = @("/DBuildDir64=$S\arm64", '/DWITH_SDK', '/DWITH_DOCS') }
  }
  Push-Location $wi
  try {
    foreach ($j in $innoJobs) {
      $cc = if ($j.is5 -and $HaveIs5) { $Iscc5 } else { $Iscc }
      Log "ISCC $($j.iss) -> $($j.out).exe ($cc)"
      Run $cc (@('/Q', "/O$OutRoot", "/F$($j.out)") + $j.d + @($j.iss)) "ISCC $($j.out)"
      Log ("installer: {0}\{1}.exe ({2:N0} bytes)" -f $OutRoot, $j.out, (Get-Item "$OutRoot\$($j.out).exe").Length)
    }
  } finally { Pop-Location }
  # release notes section for the _no_vcredist installers: which one for which Windows, and the runtime links
  $twins = @($innoJobs | Where-Object { $_.out -like "${Name}_no_vcredist*" } |   # newest Windows first
    Sort-Object { @('', '_msvc', '_win7', '_xp').IndexOf($_.out.Substring("${Name}_no_vcredist".Length)) })
  if ($twins) {
    $md = @('### Installers without the Visual C++ Redistributable', '',
      'For users who keep the Microsoft Visual C++ Redistributable up to date themselves. Same files as the',
      'installers of the same name without `_no_vcredist`. Install the runtime first, both x86 and x64 on 64-bit',
      'Windows (the installer installs the 32 and the 64-bit AviSynth+), otherwise AviSynth+ does not load.', '',
      '| Installer | Windows | Visual C++ Redistributable |', '|---|---|---|')
    foreach ($j in $twins) {
      $sfx = $j.out.Substring("${Name}_no_vcredist".Length)
      $n = $VcRuntimeNotes[$(if ($sfx -eq '_msvc') { '' } else { $sfx })]
      $md += "| ``$($j.out).exe`` | $($n.win) | $($n.ver): [x86]($($n.x86)), [x64]($($n.x64)) |"
    }
    $f = Join-Path $OutRoot "$Name-release-notes-vcredist.md"
    Set-Content -Encoding Ascii $f $md   # ASCII: no BOM in Windows PowerShell 5.1
    Log "release notes section: $f"
  }
  }
  # macOS installer from the macOS pack (stage pack): payload to /Library/AviSynth+/<ver>, postinstall copies to /usr/local
  if ($MacVariants) {
    $t = Join-Path $OutRoot "$MacName-filesonly.tar.xz"
    if (-not (Test-Path $t)) { Fail "no macOS pack $t (run stage pack)" }
    $pkg = Join-Path $OutRoot "$MacName.pkg"
    $archs = ($MacVariants | ForEach-Object { $Cfg[$_].arch }) -join ','
    Run python @('-I', (Join-Path $Helpers 'make_macos_pkg.py'), '--tarxz', $t, '--version', $Info.AVS_VER, '--min-macos', $MacMin,
      '--arch', $archs, '--banner', "$SourceRoot\distrib\Icons\Rastered\AvsPlusIcon128.png", '--out', $pkg) 'make_macos_pkg'
    Log ("installer: {0} ({1:N0} bytes)" -f $pkg, (Get-Item $pkg).Length)
  }
}

# ======================================================================================================
#  SHA-256 list of the assets (for the release notes)
# ======================================================================================================
if ($Stages -contains 'pack' -or $Stages -contains 'installer') {
  $assets = Get-ChildItem $OutRoot -File | Where-Object { $_.Name -like "$Name*" -and $_.Extension -in '.7z', '.exe', '.xz', '.pkg' }
  $sums = @($assets | ForEach-Object { '{0}  {1}' -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name })
  # LF line ends, no BOM: with CRLF "sha256sum -c" takes the CR as part of the file name
  [IO.File]::WriteAllText((Join-Path $OutRoot "$Name-SHA256SUMS.txt"), ($sums -join "`n") + "`n")
}
Log "done: $Name"
