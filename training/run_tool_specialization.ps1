param(
    [ValidateSet('balanced', 'cash-and-fees', 'cash-and-stress')]
    [string]$Profile = 'cash-and-fees',
    [ValidateSet(144, 168, 192, 216)]
    [int]$TargetStep = 216,
    [string]$ResumeFrom,
    [string]$BridgePython
)

$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Root = 'E:\曜金智投资料'
$Run = Join-Path $Root '运行记录\t058-tool-specialization'
$Source = Join-Path $Root '模型\微调适配器\qwen35_4b_v2_sft_continue_s120\step-000120'
$Output = Join-Path $Root '模型\微调适配器\qwen35_4b_tool_specialized'
$GpuPython = Join-Path $Root '环境\gpu_train\Scripts\python.exe'
$Status = Join-Path $Run 'process.json'
$ComparisonStatus = Join-Path $Root '运行记录\terra_tool_compare_status.json'
$Comparison = Get-Content -Raw -Encoding utf8 -LiteralPath $ComparisonStatus | ConvertFrom-Json
if (-not $Comparison.gpu_process_exited -or $Comparison.returncode -ne 0) {
    throw 'The completed Terra tool comparison has not released the GPU.'
}
if (-not $BridgePython) {
    $BridgePython = (& py -3.13 -c 'import sys; print(sys.executable)').Trim()
}

$env:PYTHONUTF8 = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:TRITON_CACHE_DIR = Join-Path $Root '环境\tmp'
$env:TEMP = $env:TRITON_CACHE_DIR
$env:TMP = $env:TRITON_CACHE_DIR
$env:TRITON_DEFAULT_FP_FUSION = '1'

function Save-Status($Value) {
    $Temporary = "$Status.$PID.tmp"
    [IO.File]::WriteAllText($Temporary, ($Value | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $Temporary -Destination $Status -Force
}

function Invoke-GpuStage($Stage, $Arguments, $Record) {
    $Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $Stdout = Join-Path $Run "$Stage-$Stamp.stdout.log"
    $Stderr = Join-Path $Run "$Stage-$Stamp.stderr.log"
    $Process = Start-Process -FilePath $GpuPython -ArgumentList $Arguments -WorkingDirectory $Repo -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
    $Record['stage'] = $Stage
    $Record['stage_pid'] = $Process.Id
    $Record['stdout'] = $Stdout
    $Record['stderr'] = $Stderr
    Save-Status $Record
    $Process.WaitForExit()
    $Record["${Stage}_exit_code"] = $Process.ExitCode
    Save-Status $Record
    if ($Process.ExitCode -ne 0) {
        throw "$Stage exited with $($Process.ExitCode). See $Stderr"
    }
}

$Lock = [IO.File]::Open((Join-Path $Run 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$Record = [ordered]@{ launcher_pid = $PID; started_at = (Get-Date).ToString('o'); profile = $Profile; requested_target_step = $TargetStep }
try {
    $Training = Join-Path $PSScriptRoot 'train_tool_specialization.py'
    $Data = Join-Path $Run 'data-targeted'
    $Arguments = @('-B', '-u', ('"{0}"' -f $Training), '--data', ('"{0}"' -f $Data), '--run-dir', ('"{0}"' -f $Run),
        '--output-dir', ('"{0}"' -f $Output), '--profile', $Profile, '--target-step', $TargetStep)
    if ($ResumeFrom) {
        $Arguments += @('--resume-from', ('"{0}"' -f $ResumeFrom))
    }
    Invoke-GpuStage 'training' $Arguments $Record

    $Result = Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $Run 'training_result.json') | ConvertFrom-Json
    $NewAdapter = $Result.final_checkpoint.save_dir
    if (-not $NewAdapter) {
        throw 'The trainer did not return a new adapter.'
    }
    $Record['candidate_adapter'] = $NewAdapter
    $Record['candidate_step'] = $Result.last_step
    $Evaluator = Join-Path $Repo 'evaluation\compare_tool_specialization.py'
    $EvaluationOutput = Join-Path $Run 'behavior_comparison.json'
    $Arguments = @('-B', '-u', ('"{0}"' -f $Evaluator), '--baseline', ('"{0}"' -f $Source), '--specialized', ('"{0}"' -f $NewAdapter),
        '--dev', ('"{0}"' -f (Join-Path $Data 'specialization_dev.jsonl')), '--bridge-python', ('"{0}"' -f $BridgePython),
        '--out', ('"{0}"' -f $EvaluationOutput))
    Invoke-GpuStage 'evaluation' $Arguments $Record
    $GpuFree = $false
    for ($Try = 0; $Try -lt 20; $Try++) {
        $GpuUsage = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | Select-Object -First 1) -split ', '
        if ($LASTEXITCODE -eq 0 -and $GpuUsage.Count -eq 2 -and [int]$GpuUsage[0] -lt 512 -and [int]$GpuUsage[1] -le 5) {
            $GpuFree = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    if (-not $GpuFree) {
        throw 'The trainer and evaluator exited, but GPU usage did not return to idle.'
    }
    $Record['stage'] = 'gpu_released'
    $Record['finished_at'] = (Get-Date).ToString('o')
    $Record['behavior_result'] = $EvaluationOutput
    Save-Status $Record
    $RetestRelease = Join-Path $Root '运行记录\terra_retest_gpu_released.json'
    $RetestTemporary = "$RetestRelease.$PID.tmp"
    $Retest = @{ released = $true; new_adapter = $NewAdapter; global_step = $Result.last_step; sha256 = $Result.final_checkpoint.adapter_safetensors_sha256 }
    [IO.File]::WriteAllText($RetestTemporary, ($Retest | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $RetestTemporary -Destination $RetestRelease
} catch {
    $Record['stage'] = 'failed'
    $Record['error'] = $_.ToString()
    Save-Status $Record
    throw
} finally {
    $Lock.Dispose()
}
