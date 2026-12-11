# Run after the presentation to meet the licence's destroy-copies requirement.
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$data = Join-Path $PSScriptRoot 'data'
$desktop = [Environment]::GetFolderPath('Desktop')
$downloads = Join-Path $env:USERPROFILE 'Downloads'
$targets = @(
    (Join-Path $data 'videos'),
    (Join-Path $data 'poses'),
    (Join-Path $data 'meta'),
    (Join-Path $data 'subset.csv'),
    (Join-Path $data 'sign_index.csv'),
    (Join-Path $data 'sign_index_meta.csv'),
    (Join-Path $data 'audit_signs.csv'),
    (Join-Path $data 'review_log.csv'),
    (Join-Path $desktop 'landmarks_for_krupa.zip'),
    (Join-Path $desktop 'landmarks_for_krupa_tmp')
)
if (Test-Path -LiteralPath $downloads -PathType Container) {
    $targets += @(Get-ChildItem -LiteralPath $downloads -Filter 'round_trip_results.csv' -File -Recurse -Force | ForEach-Object { $_.FullName })
}
Write-Output 'Paths to delete if present:'
$targets | ForEach-Object { Write-Output $_ }
$answer = Read-Host 'Type DELETE to confirm'
if ($answer -cne 'DELETE') { Write-Output 'Cancelled; nothing deleted.'; exit 0 }
foreach ($target in $targets) {
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force -ErrorAction Stop
        Write-Output "Deleted: $target"
    } else {
        Write-Output "Not found: $target"
    }
}
