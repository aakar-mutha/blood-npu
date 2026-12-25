# Builds, catalogs, signs and verifies build\libblood_hmx_v73.so. Native Windows only. Same steps as
# ..\dsp\build-skel.ps1, plus -mhmx.
param(
    [string]$SdkRoot  = "$env:USERPROFILE\HexagonSDK\Hexagon_SDK\6.6.0.0",
    [string]$KitBin   = "${env:ProgramFiles(x86)}\Windows Kits\10\bin\10.0.26100.0\arm64",
    [string]$Inf2Cat  = "$PSScriptRoot\..\..\tools\inf2cat\Inf2Cat.exe",
    [string]$Pfx      = "$env:USERPROFILE\Certs\ggml-htp-v1.pfx"
)
$ErrorActionPreference = "Stop"

$tools    = "$SdkRoot\tools\HEXAGON_Tools\19.0.07\Tools"
$clang    = "$tools\bin\hexagon-clang.exe"
$readobj  = "$tools\bin\llvm-readobj.exe"
$signtool = "$KitBin\signtool.exe"
$qurt     = "$SdkRoot\rtos\qurt\computev73\include"
$src      = "$PSScriptRoot\blood_hmx_skel.c"
$build    = "$PSScriptRoot\build"
$so       = "$build\libblood_hmx_v73.so"
$cat      = "$build\blood_hmx.cat"
$entry    = "blood_hmx_skel_handle_invoke"

foreach ($f in $clang, $readobj, $signtool, $Inf2Cat, $Pfx, $src) {
    if (-not (Test-Path -LiteralPath $f)) { throw "missing: $f" }
}

function Invoke-Tool([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$(Split-Path -Leaf $Exe) failed with exit code $LASTEXITCODE" }
}

# Inf2Cat scans the whole directory, so start from an empty one.
if (Test-Path -LiteralPath $build) { Remove-Item -LiteralPath $build -Recurse -Force }
New-Item -ItemType Directory -Path $build | Out-Null

Write-Host "== compile"
Invoke-Tool $clang @(
    "-mv73", "-mhvx", "-mhvx-length=128B", "-mhmx", "-O3", "-std=gnu11", "-G0",
    "-shared", "-fPIC", "-fvisibility=hidden", "-fno-strict-aliasing", "-Wall", "-Wextra", "-Werror",
    "-isystem", "$SdkRoot\incs", "-isystem", "$SdkRoot\incs\stddef",
    "-isystem", $qurt, "-isystem", "$qurt\qurt",
    # The DSP runtime exports __wrap_* allocators that account against the process heap.
    "-Wl,--wrap=malloc", "-Wl,--wrap=calloc", "-Wl,--wrap=free", "-Wl,--wrap=realloc", "-Wl,--wrap=memalign",
    "-Wl,-Bsymbolic", "-Wl,-soname,libblood_hmx_v73.so",
    "-o", $so, $src, "-lc"
)

Write-Host "== verify ELF"
$elf = (Invoke-Tool $readobj @("--file-headers", "--dyn-symbols", $so)) -join "`n"
if ($elf -notmatch 'Machine: EM_HEXAGON' -or $elf -notmatch 'Flags \[ \(0x73\)' -or $elf -notmatch 'Type: SharedObject') {
    throw "$so is not a Hexagon v73 shared object"
}
$sym = [regex]::Matches($elf, '(?s)Symbol \{.*?\n  \}') | Where-Object { $_.Value -match "Name: $entry(@| |\r|\n)" }
if (-not $sym -or $sym.Value -match 'Section: Undefined' -or $sym.Value -notmatch 'Binding: Global') {
    throw "$entry is not a defined global in .dynsym"
}
Write-Host "Hexagon v73 shared object, exports $entry"

Write-Host "== catalog"
@"
[Version]
Signature   = "`$WINDOWS NT`$"
Class       = ComputeAccelerator
ClassGuid   = {F01A9D53-3FF6-48D2-9F97-C8A7004BE10C}
Provider    = %BLOOD%
DriverVer   = 01/01/2026,1.0.0.0
CatalogFile = blood_hmx.cat
PnpLockDown = 1

[DestinationDirs]
Drivers_Dir = 13

[SourceDisksNames]
1 = %DiskId%

[SourceDisksFiles]
libblood_hmx_v73.so = 1

[ControlFlags]
ExcludeFromSelect = *

[DefaultInstall.NTarm64]
CopyFiles = Drivers_Dir

[Drivers_Dir]
libblood_hmx_v73.so,,,0x10

[Strings]
BLOOD  = "Blood"
DiskId = "Blood HMX library"
"@ | Set-Content -LiteralPath "$build\blood_hmx.inf" -Encoding Ascii

Invoke-Tool $Inf2Cat @("/driver:$build", "/os:10_25H2_ARM64")

Write-Host "== sign"
Invoke-Tool $signtool @("sign", "/fd", "sha256", "/f", $Pfx, $cat)
Invoke-Tool $signtool @("verify", "/v", "/pa", $cat)
# Also prove that this exact .so is covered by the catalog.
Invoke-Tool $signtool @("verify", "/pa", "/c", $cat, $so)

Write-Host "OK: $so"
Write-Host "OK: $cat"
