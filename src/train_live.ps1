$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$log = Join-Path $root 'reports\results\train_live.log'
Write-Host "ML10: MobileNetV3-Small + EfficientNet-B0"
Write-Host "Log: $log"
& $python -u '.\train_cnn.py' | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Training stopped with exit code $LASTEXITCODE." }
Write-Host "Saved model: models\realwaste_cnn.pt"
