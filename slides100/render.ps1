[CmdletBinding()]
param(
    [string]$Dependencies = (Join-Path $HOME '.cache\codex-runtimes\codex-primary-runtime\dependencies'),
    [string]$PresentationSkill = $env:SKILL_DIR,
    [switch]$Preview,
    [switch]$Methods
)
$ErrorActionPreference = 'Stop'
if (-not $PresentationSkill) {
    $Skills = Join-Path $HOME '.codex\plugins\cache\openai-primary-runtime\presentations'
    $PresentationSkill = (Get-ChildItem -Path "$Skills\*\skills\presentations" -Directory |
        Sort-Object -Property LastWriteTime -Descending |
        Select-Object -First 1 -ExpandProperty FullName)
}
$env:SKILL_DIR = $PresentationSkill
$env:RUNTIME_NODE_MODULES = Join-Path $Dependencies 'node\node_modules'
$env:RUNTIME_PYTHON = Join-Path $Dependencies 'python\python.exe'
$env:RUNTIME_BIN_DIR = Join-Path $Dependencies 'bin\override'
$node = Join-Path $Dependencies 'node\bin\node.exe'
$env:PYTHONIOENCODING = 'utf-8'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    foreach ($script in (Get-ChildItem -LiteralPath $PSScriptRoot -File -Filter '*.mjs')) {
        & $node --check $script.FullName
        if ($LASTEXITCODE -ne 0) { throw "Syntax check failed for $script" }
    }
    $arguments = @('slides100/build.mjs')
    if ($Preview -or $Methods) { $arguments += '--preview' }
    if ($Methods) { $arguments += '--methods' }
    & $node @arguments
    if ($LASTEXITCODE -ne 0) { throw 'PowerPoint build failed.' }
} finally {
    Pop-Location
}
