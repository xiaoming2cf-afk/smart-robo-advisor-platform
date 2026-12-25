param([string]$Run='E:\曜金智投资料\agent_capabilities_round2_20261224')
$ErrorActionPreference='Stop'
$Root='E:\曜金智投资料'
$Repo=Split-Path -Parent $PSScriptRoot
$Python=Join-Path $Root '环境\gpu_train\Scripts\python.exe'
$Status=Join-Path $Run 'process.json'
$env:PYTHONUTF8='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:HF_HUB_OFFLINE='1'; $env:TOKENIZERS_PARALLELISM='false'
$env:TRITON_CACHE_DIR=Join-Path $Root '环境\tmp'; $env:TEMP=$env:TRITON_CACHE_DIR; $env:TMP=$env:TRITON_CACHE_DIR
$env:TRITON_DEFAULT_FP_FUSION='1'
function Save-Json($Path,$Value) {
    $Temporary="$Path.$PID.tmp"
    [IO.File]::WriteAllText($Temporary,($Value | ConvertTo-Json -Depth 8),[Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $Temporary -Destination $Path -Force
}
function Confirm-GpuIdle {
    $gpuLines = & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { return $false }
    $usage=($gpuLines | Select-Object -First 1) -split ',\s*'
    $apps=@(& nvidia-smi --query-compute-apps=pid --format=csv,noheader | Where-Object { $_ -match '^\s*\d+\s*$' })
    return ($usage.Count -eq 2 -and [int]$usage[0] -lt 512 -and [int]$usage[1] -le 5 -and $apps.Count -eq 0)
}
function Invoke-Stage($Stage,$Arguments,$Record) {
    while (-not (Confirm-GpuIdle)) { Start-Sleep -Seconds 10 }
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
    $stdout=Join-Path $Run "$Stage-$stamp.stdout.log"; $stderr=Join-Path $Run "$Stage-$stamp.stderr.log"
    $process=Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Repo -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $null=$process.Handle
    $Record['stage']=$Stage; $Record['stage_pid']=$process.Id; $Record['stdout']=$stdout; $Record['stderr']=$stderr
    Save-Json $Status $Record
    $process.WaitForExit()
    $Record["${Stage}_exit_code"]=$process.ExitCode
    Save-Json $Status $Record
    if (($null -ne $process.ExitCode) -and ($process.ExitCode -ne 0)) { throw "$Stage failed with $($process.ExitCode): $stderr" }
}
$lock=[IO.File]::Open((Join-Path $Run 'launcher.lock'),'OpenOrCreate','ReadWrite','None')
$record=[ordered]@{launcher_pid=$PID; stage='waiting_for_idle_gpu'; started_at=(Get-Date).ToString('o')}
try {
    Save-Json $Status $record
    $trainer=Join-Path $PSScriptRoot 'train_agent_capabilities_round2.py'
    foreach ($start in @(120,220)) {
        $arm=Join-Path $Run "arm-s$start"
        $result=Join-Path $arm 'training_result.json'
        if (-not (Test-Path -LiteralPath $result)) {
            $arguments=@('-B','-u',('"{0}"' -f $trainer),'--data',('"{0}"' -f (Join-Path $Run 'data')),'--run-dir',('"{0}"' -f $arm),'--source',$start)
            Invoke-Stage "training-s$start" $arguments $record
        }
        $summary=Get-Content -Raw -Encoding utf8 -LiteralPath $result | ConvertFrom-Json
        if ($summary.status -ne 'completed' -or $summary.last_step -ne ($start+100)) { throw "Incomplete arm $start" }
        $record["arm_s$start"]=$summary.final_checkpoint.save_dir
        Save-Json $Status $record
    }
    $record['stage']='training_complete'; Save-Json $Status $record
    $evaluator=Join-Path $Repo 'evaluation\compare_agent_capabilities_round2.py'
    $arguments=@('-B','-u',('"{0}"' -f $evaluator),'--run',('"{0}"' -f $Run))
    Invoke-Stage 'evaluation' $arguments $record
    $evaluation=Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $Run 'four_arm_comparison.json') | ConvertFrom-Json
    if ($evaluation.status -ne 'complete' -or @($evaluation.results.PSObject.Properties).Count -ne 17) { throw 'Four-arm comparison incomplete' }
    $record['stage']='waiting_for_gpu_release'; Save-Json $Status $record
    while (-not (Confirm-GpuIdle)) { Start-Sleep -Seconds 5 }
    $record['stage']='gpu_released';$record['finished_at']=(Get-Date).ToString('o');Save-Json $Status $record
} catch {
    $record['stage']='failed';$record['error']=$_.ToString();Save-Json $Status $record;throw
} finally { $lock.Dispose() }
