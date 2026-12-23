$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
$log = Join-Path $project 'reports\results\train_live.log'
$scriptPath = Join-Path $PSScriptRoot 'train_cnn.py'
Write-Host "ML10: MobileNetV3-Small + EfficientNet-B0"
Write-Host "Log: $log"
& $python -u $scriptPath | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Training stopped with exit code $LASTEXITCODE." }
Write-Host "Saved model: models\realwaste_cnn.pt"
