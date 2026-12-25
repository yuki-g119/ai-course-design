param([string]$Python = 'F:\pytorch_gpu\venv\Scripts\python.exe')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    & $Python -m src.task03_detection.splits
    if ($LASTEXITCODE -ne 0) { throw 'Frozen split validation failed' }
    & $Python -m unittest tests.test_task03_splits tests.test_task03_review -v
    if ($LASTEXITCODE -ne 0) { throw 'Boundary tests failed' }
    & $Python -m src.task03_detection.smoke
    if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed' }
    & $Python -m src.task03_detection.probe
    if ($LASTEXITCODE -ne 0) { throw 'Resource probe failed' }
} finally {
    Pop-Location
}
