param([ValidateSet(145,170,195,220)][int]$TargetStep=220, [string]$ResumeFrom)

$ErrorActionPreference='Stop'
$Root='E:\曜金智投资料'
$Repo=Split-Path -Parent $PSScriptRoot
$Run=Join-Path $Root '运行记录\t058-agent-capabilities'
$Output=Join-Path $Root '模型\微调适配器\qwen35_4b_agent_capabilities'
$Python=Join-Path $Root '环境\gpu_train\Scripts\python.exe'
$Source=Join-Path $Root '模型\微调适配器\qwen35_4b_v2_sft_continue_s120\step-000120'
$Status=Join-Path $Run 'process.json'
$Release=Join-Path $Root '运行记录\terra_speed_gpu_released.json'
if (Test-Path -LiteralPath $Release) { throw 'A GPU handoff marker already exists.' }
$env:PYTHONUTF8='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:HF_HUB_OFFLINE='1'; $env:TOKENIZERS_PARALLELISM='false'
$env:TRITON_CACHE_DIR=Join-Path $Root '环境\tmp'; $env:TEMP=$env:TRITON_CACHE_DIR; $env:TMP=$env:TRITON_CACHE_DIR
$env:TRITON_DEFAULT_FP_FUSION='1'

function Save-Json($Path,$Value) {
    $Temporary="$Path.$PID.tmp"
    [IO.File]::WriteAllText($Temporary,($Value | ConvertTo-Json -Depth 8),[Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $Temporary -Destination $Path -Force
}
function Confirm-GpuIdle {
    $gpuLines=& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { return $false }
    $usage=($gpuLines | Select-Object -First 1) -split ',\s*'
    $apps=@(& nvidia-smi --query-compute-apps=pid --format=csv,noheader | Where-Object { $_ -match '^\s*\d+\s*$' })
    return ($LASTEXITCODE -eq 0 -and $usage.Count -eq 2 -and [int]$usage[0] -lt 512 -and [int]$usage[1] -le 5 -and $apps.Count -eq 0)
}
function Invoke-Stage($Stage,$Arguments,$Record) {
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
    $stdout=Join-Path $Run "$Stage-$stamp.stdout.log"; $stderr=Join-Path $Run "$Stage-$stamp.stderr.log"
    $process=Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Repo -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $Record['stage']=$Stage; $Record['stage_pid']=$process.Id; $Record['stdout']=$stdout; $Record['stderr']=$stderr
    Save-Json $Status $Record
    $process.WaitForExit(); $Record["${Stage}_exit_code"]=$process.ExitCode; Save-Json $Status $Record
    if ($process.ExitCode -ne 0) { throw "$Stage failed with $($process.ExitCode): $stderr" }
}

$lock=[IO.File]::Open((Join-Path $Run 'launcher.lock'),'OpenOrCreate','ReadWrite','None')
$record=[ordered]@{launcher_pid=$PID; stage='waiting_for_idle_gpu'; requested_target_step=$TargetStep; started_at=(Get-Date).ToString('o')}
try {
    Save-Json $Status $record
    while (-not (Confirm-GpuIdle)) { Start-Sleep -Seconds 15 }
    $trainer=Join-Path $PSScriptRoot 'train_agent_capabilities.py'; $data=Join-Path $Run 'data-reviewed'
    $arguments=@('-B','-u',('"{0}"' -f $trainer),'--data',('"{0}"' -f $data),'--run-dir',('"{0}"' -f $Run),'--output-dir',('"{0}"' -f $Output),'--target-step',$TargetStep)
    if ($ResumeFrom) { $arguments += @('--resume-from',('"{0}"' -f $ResumeFrom)) }
    Invoke-Stage 'training' $arguments $record
    $result=Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $Run 'training_result.json') | ConvertFrom-Json
    $record['candidate_adapter']=$result.final_checkpoint.save_dir; $record['candidate_step']=$result.last_step
    $evaluator=Join-Path $Repo 'evaluation\compare_agent_capabilities.py'; $evidence=Join-Path $Run 'behavior_comparison.json'
    $arguments=@('-B','-u',('"{0}"' -f $evaluator),'--baseline',('"{0}"' -f $Source),'--candidate',('"{0}"' -f $record.candidate_adapter),'--dev',('"{0}"' -f (Join-Path $data 'behavior.jsonl')),'--out',('"{0}"' -f $evidence))
    Invoke-Stage 'evaluation' $arguments $record
    $behavior=Get-Content -Raw -Encoding utf8 -LiteralPath $evidence | ConvertFrom-Json
    if ($behavior.status -ne 'complete' -or @($behavior.results.PSObject.Properties).Count -ne 13 -or $behavior.candidate_sha256 -ne $result.final_checkpoint.adapter_safetensors_sha256) { throw 'Paired evaluation incomplete or adapter digest mismatch' }
    $record['stage']='waiting_for_gpu_release'; Save-Json $Status $record
    while (-not (Confirm-GpuIdle)) { Start-Sleep -Seconds 5 }
    $record['stage']='gpu_released';$record['finished_at']=(Get-Date).ToString('o');Save-Json $Status $record
    Save-Json $Release @{released=$true; candidate_adapter=$record.candidate_adapter; global_step=$record.candidate_step; released_at=$record.finished_at}
} catch {
    $record['stage']='failed';$record['error']=$_.ToString();Save-Json $Status $record;throw
} finally { $lock.Dispose() }
