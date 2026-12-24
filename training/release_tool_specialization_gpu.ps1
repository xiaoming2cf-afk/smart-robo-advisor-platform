param([int]$TimeoutSeconds = 240)

$ErrorActionPreference = 'Stop'
$Root = 'E:\曜金智投资料'
$Run = Join-Path $Root '运行记录\t058-tool-specialization'
$StatusPath = Join-Path $Run 'process.json'
$ReleasePath = Join-Path $Root '运行记录\terra_retest_gpu_released.json'
$Status = Get-Content -Raw -Encoding utf8 -LiteralPath $StatusPath | ConvertFrom-Json -AsHashtable
$Training = Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $Run 'training_result.json') | ConvertFrom-Json
$Behavior = Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $Run 'behavior_comparison.json') | ConvertFrom-Json
if ($Status.training_exit_code -ne 0 -or $Status.evaluation_exit_code -ne 0 -or
    $Training.status -notin 'completed', 'early_stopped' -or $Behavior.status -ne 'complete' -or
    @($Behavior.results.PSObject.Properties).Count -ne 12) {
    throw 'Training and the complete 12-family behavior evaluation must have finished successfully.'
}
$Checkpoint = $Training.final_checkpoint
$Adapter = Join-Path $Checkpoint.save_dir 'adapter_model.safetensors'
$Observed = (Get-FileHash -Algorithm SHA256 -LiteralPath $Adapter).Hash.ToLowerInvariant()
if ($Observed -ne $Checkpoint.adapter_safetensors_sha256 -or $Observed -ne $Behavior.specialized_sha256) {
    throw 'The trained candidate differs from the evaluated adapter.'
}
if (Test-Path -LiteralPath $ReleasePath) {
    throw 'A retest handoff marker already exists. Inspect it before issuing another handoff.'
}

$Deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$GpuFree = $false
do {
    $gpuLines = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    $gpuCode = $LASTEXITCODE
    $line = $gpuLines | Select-Object -First 1
    $usage = $line -split ',\s*'
    $workers = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -match 'train_tool_specialization\.py|compare_tool_specialization\.py|tool_compare\.py'
    })
    if ($gpuCode -eq 0 -and $usage.Count -eq 2 -and [int]$usage[0] -lt 512 -and [int]$usage[1] -le 5 -and $workers.Count -eq 0) {
        $GpuFree = $true
        break
    }
    Start-Sleep -Seconds 3
} while ((Get-Date) -lt $Deadline)
if (-not $GpuFree) {
    throw 'Completed GPU jobs have not yet returned the device to idle.'
}

function Publish-Json($Path, $Payload) {
    $Temporary = "$Path.$PID.tmp"
    [IO.File]::WriteAllText($Temporary, ($Payload | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $Temporary -Destination $Path -Force
}

if ($Status.stage -eq 'failed') {
    $Status['previous_handoff_error'] = $Status.error
    $Status.Remove('error')
}
$Status['stage'] = 'gpu_released'
$Status['finished_at'] = (Get-Date).ToString('o')
$Status['behavior_result'] = Join-Path $Run 'behavior_comparison.json'
$Status['confirmed_idle_memory_mib'] = [int]$usage[0]
$Status['confirmed_idle_utilization'] = [int]$usage[1]
Publish-Json $StatusPath $Status
Publish-Json $ReleasePath ([ordered]@{
    released = $true; new_adapter = $Checkpoint.save_dir; global_step = $Training.last_step; sha256 = $Observed
})
