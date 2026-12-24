param(
    [string]$DataRoot = 'E:\曜金智投资料',
    [int]$TargetStep = 120,
    [string]$ResumeFrom
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $DataRoot '环境\gpu_train\Scripts\python.exe'
$RunDir = Join-Path $DataRoot '运行记录\t058-v2-continue-s120'
$AdapterRoot = Join-Path $DataRoot '模型\微调适配器\qwen35_4b_v2_sft_continue_s120'
$Release = Join-Path $DataRoot '运行记录\terra_gpu_released.json'
$Trainer = Join-Path $PSScriptRoot 'continue_t058.py'
New-Item -ItemType Directory -Force -Path $RunDir, $AdapterRoot | Out-Null

$env:PYTHONUTF8 = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:TRITON_CACHE_DIR = Join-Path $DataRoot '环境\tmp'
$env:TEMP = $env:TRITON_CACHE_DIR
$env:TMP = $env:TRITON_CACHE_DIR
$env:TRITON_DEFAULT_FP_FUSION = '1'

function Publish-JsonFile($Path, $Payload) {
    $TemporaryPath = "$Path.$PID.tmp"
    [IO.File]::WriteAllText($TemporaryPath, ($Payload | ConvertTo-Json -Depth 6), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $TemporaryPath -Destination $Path -Force
}

$ExclusiveRun = [IO.File]::Open((Join-Path $RunDir 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $Started = Get-Date -Format 'yyyyMMdd-HHmmss'
    $Stdout = Join-Path $RunDir "$Started.stdout.log"
    $Stderr = Join-Path $RunDir "$Started.stderr.log"
    $Arguments = @('-B', '-u', ('"{0}"' -f $Trainer), '--run-dir', ('"{0}"' -f $RunDir), '--output-dir', ('"{0}"' -f $AdapterRoot), '--target-step', $TargetStep)
    if ($ResumeFrom) {
        $Arguments += @('--resume-from', ('"{0}"' -f $ResumeFrom))
    }
    $Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $RepoRoot -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
    $Payload = [ordered]@{ launcher_pid = $PID; trainer_pid = $Process.Id; started_at = (Get-Date).ToString('o'); stdout = $Stdout; stderr = $Stderr; target_step = $TargetStep; resume_from = $ResumeFrom }
    Publish-JsonFile (Join-Path $RunDir 'process.json') $Payload
    $Process.WaitForExit()
    $Payload['exit_code'] = $Process.ExitCode
    $Payload['finished_at'] = (Get-Date).ToString('o')
    Publish-JsonFile (Join-Path $RunDir 'process.json') $Payload
    if ($Process.ExitCode -ne 0) {
        exit $Process.ExitCode
    }

    $ResultPath = Join-Path $RunDir 'result.json'
    $Result = Get-Content -Raw -Encoding utf8 -LiteralPath $ResultPath | ConvertFrom-Json
    if ($Result.status -ne 'completed' -or $Result.checkpoint.global_step -ne $TargetStep) {
        throw "Training did not complete step $TargetStep. See $ResultPath"
    }
    if ($TargetStep -eq 120) {
        Publish-JsonFile $Release ([ordered]@{
            released = $true
            new_adapter = $Result.checkpoint.save_dir
            adapter_safetensors_sha256 = $Result.checkpoint.adapter_safetensors_sha256
            global_step = $Result.checkpoint.global_step
            released_at = (Get-Date).ToString('o')
            training_run = $RunDir
        })
    }
} finally {
    $ExclusiveRun.Dispose()
}
