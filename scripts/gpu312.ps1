param([Parameter(ValueFromRemainingArguments=$true)][string[]]$ArgsForPython)
$env:PYTHONUTF8=1
$env:MPLBACKEND="Agg"
$env:MPLCONFIGDIR=Join-Path $PSScriptRoot "../runs/mpl_cache"
Push-Location "$PSScriptRoot/.."
try { & F:/Python312/python.exe @ArgsForPython; $code=$LASTEXITCODE } finally { Pop-Location }
exit $code
