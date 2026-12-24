$ErrorActionPreference='Stop'
$Root='E:\曜金智投资料'
$Repo=Split-Path -Parent $PSScriptRoot
$Run=Join-Path $Root '运行记录\t058-agent-capabilities\strict-holdout-reviewed'
$Gate=Join-Path $Run 'gpu_handoff_confirmed.json'
$Status=Join-Path $Run 'process.json'
$Python=Join-Path $Root '环境\gpu_train\Scripts\python.exe'
$Old=Join-Path $Root '模型\微调适配器\qwen35_4b_v2_sft_continue_s120\step-000120'
$New=Join-Path $Root '模型\微调适配器\qwen35_4b_agent_capabilities\step-000220'
$env:PYTHONUTF8='1';$env:TRANSFORMERS_OFFLINE='1';$env:HF_HUB_OFFLINE='1';$env:TOKENIZERS_PARALLELISM='false'
$env:TRITON_CACHE_DIR=Join-Path $Root '环境\tmp';$env:TEMP=$env:TRITON_CACHE_DIR;$env:TMP=$env:TRITON_CACHE_DIR;$env:TRITON_DEFAULT_FP_FUSION='1'
function Write-Status($Record) {
    $Temp="$Status.$PID.tmp"
    [IO.File]::WriteAllText($Temp,($Record|ConvertTo-Json -Depth 6),[Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $Temp -Destination $Status -Force
}
function Confirm-Idle {
    $gpuLines=& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
    $gpuExit=$LASTEXITCODE
    $usage=($gpuLines | Select-Object -First 1) -split ',\s*'
    if ($gpuExit -ne 0 -or $usage.Count -ne 2) {return $false}
    $apps=@(& nvidia-smi --query-compute-apps=pid --format=csv,noheader | Where-Object {$_ -match '^\s*\d+\s*$'})
    return ($LASTEXITCODE -eq 0 -and [int]$usage[0]-lt 512 -and [int]$usage[1]-le 5 -and $apps.Count -eq 0)
}
$lock=[IO.File]::Open((Join-Path $Run 'launcher.lock'),'OpenOrCreate','ReadWrite','None')
$r=[ordered]@{launcher_pid=$PID;stage='waiting_for_terra_handoff';started_at=(Get-Date).ToString('o')}
try {
    Write-Status $r
    while (-not (Test-Path -LiteralPath $Gate)) {Start-Sleep -Seconds 20}
    $handoff=Get-Content -Raw -Encoding utf8 -LiteralPath $Gate | ConvertFrom-Json
    if (-not $handoff.released -or -not $handoff.terra_speed_completed) {throw 'Terra GPU handoff is not verified.'}
    $r['stage']='waiting_for_idle_gpu';Write-Status $r
    while (-not (Confirm-Idle)) {Start-Sleep -Seconds 15}
    $script=Join-Path $Repo 'evaluation\compare_agent_strict_holdout.py'
    $out=Join-Path $Run 'comparison.json';$stdout=Join-Path $Run 'evaluation.stdout.log';$stderr=Join-Path $Run 'evaluation.stderr.log'
    $argsList=@('-B','-u',('"{0}"' -f $script),'--data',('"{0}"' -f $Run),'--baseline',('"{0}"' -f $Old),'--candidate',('"{0}"' -f $New),'--out',('"{0}"' -f $out))
    $p=Start-Process -FilePath $Python -ArgumentList $argsList -WorkingDirectory $Repo -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $r['stage']='evaluation';$r['stage_pid']=$p.Id;$r['stdout']=$stdout;$r['stderr']=$stderr;Write-Status $r
    $p.WaitForExit();$r['exit_code']=$p.ExitCode
    if ($p.ExitCode -ne 0) {throw "Strict holdout evaluation failed: $($p.ExitCode)"}
    $report=Get-Content -Raw -Encoding utf8 -LiteralPath $out|ConvertFrom-Json
    if ($report.status -ne 'complete' -or @($report.results.PSObject.Properties).Count -ne 13) {throw 'Incomplete pair evidence'}
    $r['stage']='waiting_for_gpu_release';Write-Status $r
    while (-not (Confirm-Idle)) {Start-Sleep -Seconds 5}
    $r['stage']='gpu_released';$r['finished_at']=(Get-Date).ToString('o');Write-Status $r
} catch {
    $r['stage']='failed';$r['error']=$_.ToString();Write-Status $r;throw
} finally {$lock.Dispose()}
