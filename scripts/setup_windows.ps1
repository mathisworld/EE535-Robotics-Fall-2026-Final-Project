param([ValidateSet('paper','reflight')][string]$Mode='paper')
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
Push-Location -LiteralPath $root
try {
    if (!(Get-Command uv -ErrorAction SilentlyContinue)) {throw 'Install uv and restart this shell. See README.md.'}
    & uv run --no-project --python 3.10.20 python -u tools/launch.py setup --target $Mode
    exit $LASTEXITCODE
} finally { Pop-Location }
