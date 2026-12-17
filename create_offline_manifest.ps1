$ErrorActionPreference = "Stop"
$packageDir = Join-Path $PSScriptRoot "offline_packages"
if (!(Test-Path $packageDir)) { throw "offline_packages folder not found." }
$lines = Get-ChildItem -LiteralPath $packageDir -File |
    Where-Object { $_.Name -ne "SHA256SUMS.txt" } |
    Sort-Object Name |
    ForEach-Object {
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
        "$hash  $($_.Name)"
    }
$lines | Set-Content -LiteralPath (Join-Path $packageDir "SHA256SUMS.txt") -Encoding ascii
Write-Host "SHA-256 manifest created."
