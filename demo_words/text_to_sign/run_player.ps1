$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv-extract\Scripts\python.exe'
$script = Join-Path $repo 'demo_words\text_to_sign\player.py'
$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 8000)
try { $listener.Start() } finally { $listener.Stop() }
$process = Start-Process -FilePath $python -ArgumentList ('"' + $script + '"') -WorkingDirectory $repo -WindowStyle Hidden -PassThru
$deadline = [DateTime]::UtcNow.AddSeconds(30)
try {
    do {
        if ($process.HasExited) { throw "Player exited with code $($process.ExitCode)" }
        try {
            $response = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/' -UseBasicParsing -TimeoutSec 1 -NoProxy
            if ($response.StatusCode -eq 200) { break }
        } catch { Start-Sleep -Milliseconds 100 }
    } while ([DateTime]::UtcNow -lt $deadline)
    if (-not $response -or $response.StatusCode -ne 200) { throw 'Player did not answer within 30 seconds.' }
    Start-Process 'http://127.0.0.1:8000/'
    Write-Output "Covered: hello, please, sorry, love, tomorrow, friday, book, family, student, happy. Not covered (shows 'not available'): thank, food."
} catch {
    if (-not $process.HasExited) { Stop-Process -Id $process.Id }
    throw
}
