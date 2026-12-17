$ErrorActionPreference = "Stop"
$packageDir = Join-Path $PSScriptRoot "offline_packages"
$manifest = Join-Path $packageDir "SHA256SUMS.txt"
if (!(Test-Path $manifest)) {
    throw "offline_packages/SHA256SUMS.txt is missing. Prepare the wheelhouse again."
}
$entries = @{}
Get-Content $manifest | ForEach-Object {
    if ($_ -match '^([A-Fa-f0-9]{64})\s{2}(.+)$') {
        $entries[$Matches[2]] = $Matches[1].ToUpperInvariant()
    } else {
        throw "Invalid checksum manifest line: $_"
    }
}
foreach ($name in $entries.Keys) {
    $path = Join-Path $packageDir $name
    if (!(Test-Path $path -PathType Leaf)) {
        throw "Wheelhouse file is missing: $name"
    }
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($actual -ne $entries[$name]) {
        throw "SHA-256 mismatch: $name"
    }
}
$actualFiles = @(Get-ChildItem -LiteralPath $packageDir -File | Where-Object { $_.Name -ne "SHA256SUMS.txt" })
if ($actualFiles.Count -ne $entries.Count) {
    throw "The wheelhouse contains files that are not covered by the checksum manifest."
}
Write-Host "All $($entries.Count) wheelhouse files passed SHA-256 verification."
