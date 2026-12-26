$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

if (Test-Path ".\venv\Scripts\Activate.ps1") {
    & ".\venv\Scripts\Activate.ps1"
}

$port = if ($env:PORT) { $env:PORT } else { "5000" }
& ".\venv\Scripts\python.exe" -m waitress --listen="127.0.0.1:$port" app:app
