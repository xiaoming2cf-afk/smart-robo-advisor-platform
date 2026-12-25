param(
    [string]$Run='E:\曜金智投资料\agent_capabilities_round3_20261225',
    [string]$Previous='E:\曜金智投资料\agent_capabilities_round2_20261224',
    [string]$Python='E:\曜金智投资料\环境\gpu_train\Scripts\python.exe',
    [int]$ExistingPromptPid=0,
    [switch]$IncludeCompact,
    [switch]$StreamSupplementWeights
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:TRITON_CACHE_DIR=Join-Path (Split-Path -Parent $Run) '环境\tmp'
$env:TEMP=$env:TRITON_CACHE_DIR
$env:TMP=$env:TRITON_CACHE_DIR
$env:TRITON_DEFAULT_FP_FUSION='1'
$Compare = Join-Path $Repo 'evaluation\compare_agent_capabilities_round3.py'
$Training = Join-Path $Repo 'training\train_agent_capabilities_round3.py'
$SourceData = Join-Path $Previous 'data'
$Arm = Join-Path $Run 'corrected-s120'
$Encoding = Join-Path $Run 'encoding'
$Result = Join-Path $Arm 'training_result.json'
$Events = Join-Path $Run 'stage-events.jsonl'

function Write-StageEvent([string]$Name, [string]$Status, $Details) {
    $state = [ordered]@{time=(Get-Date -Format o);stage=$Name;status=$Status;launcher=$PID;info=$Details}
    $str = ConvertTo-Json -InputObject $state -Compress -Depth 5
    [IO.File]::AppendAllText($Events, $str+[Environment]::NewLine,[Text.UTF8Encoding]::new($false))
    Write-Output $str
}

function Test-CompletedStudy([string]$Study) {
    $file=Join-Path $Run "$Study.json"
    return ((Test-Path -LiteralPath $file) -and
        (Get-Content -LiteralPath $file -Encoding utf8 -Raw|ConvertFrom-Json).status -eq 'complete')
}

function Start-StudyProcess([string]$Name,[string[]]$Parameters,[bool]$Gpu) {
    if ($Gpu) {
        Write-StageEvent $Name 'waiting_for_free_memory' $null
        do {
            $free = & nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits
            if ($LASTEXITCODE -ne 0) {throw 'nvidia-smi failed'}
            if ([int]$free -ge 6400) {break}
            Start-Sleep -Seconds 15
        } while ($true)
    }
    $stem = Join-Path $Run ($Name+'-'+(Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
    $quoted = @($Parameters|ForEach-Object{'"'+$_+'"'})
    $proc = Start-Process -FilePath $Python -ArgumentList $quoted -WorkingDirectory $Repo -WindowStyle Hidden -PassThru -RedirectStandardOutput "$stem.out" -RedirectStandardError "$stem.err"
    $null=$proc.Handle
    Write-StageEvent $Name 'running' @{pid=$proc.Id;stdout="$stem.out";stderr="$stem.err"}
    $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) {throw "$Name exit $($proc.ExitCode), see $stem.err"}
    Write-StageEvent $Name 'finished' @{exit_code=$proc.ExitCode}
}

if (!(Test-Path -LiteralPath (Join-Path $Run 'fresh\manifest.json'))) {
    throw 'Freeze the independent development cases first with evaluation/build_round3_fresh_cases.py'
}
$lock=[IO.File]::Open((Join-Path $Run 'gpu-queue.lock'),'OpenOrCreate','ReadWrite','None')
try {
    if ($ExistingPromptPid) {
        $existing = Get-CimInstance Win32_Process -Filter "ProcessId=$ExistingPromptPid"
        if ($existing) {
            if ($existing.CommandLine -notmatch 'compare_agent_capabilities_round3\.py' -or
                $existing.CommandLine -notmatch 'prompts' -or !$existing.CommandLine.Contains($Run)) {
                throw 'Unexpected existing inference process'
            }
            Write-StageEvent 'prompts' 'attached' @{pid=$ExistingPromptPid}
            Wait-Process -Id $ExistingPromptPid -ErrorAction SilentlyContinue
        }
    }
    Start-StudyProcess 'audit' @('-B','-u','evaluation/audit_round3_cases.py','--previous',$Previous,'--run',$Run) $false
    if (!(Test-CompletedStudy 'prompts')) {
        Start-StudyProcess 'prompts' @('-B','-u',$Compare,'--previous',$Previous,'--run',$Run,'--study','prompts') $true
    }
    if (!(Test-CompletedStudy 'prompts')) {throw 'Prompt experiment incomplete'}
    if (!(Test-Path -LiteralPath $Result)) {
        Start-StudyProcess 'train' @('-B','-u',$Training,'--data',$SourceData,'--run-dir',$Arm,'--encoding-dir',$Encoding) $true
    }
    $trained=Get-Content -Raw -Encoding utf8 -LiteralPath $Result|ConvertFrom-Json
    if ($trained.status -ne 'completed' -or $trained.last_step -ne 220 -or $trained.optimizer_steps -ne 100) {
        throw 'Training outputs incomplete'
    }
    Start-StudyProcess 'validation' @('-B','-u',$Compare,'--previous',$Previous,'--run',$Run,'--study','validation') $true
    if (!(Test-CompletedStudy 'encoding') -or !(Test-CompletedStudy 'fresh')) { throw 'Generation incomplete' }
    if ($IncludeCompact) {
        if (!(Test-Path -LiteralPath (Join-Path $Run 'compact-plan.json'))) {
            throw 'Freeze the separate compact prompt plan before running the supplement'
        }
        $extra = @('-B','-u','evaluation/compare_round3_compact.py','--previous',$Previous,'--run',$Run)
        if ($StreamSupplementWeights) { $extra += '--stream-weights' }
        Start-StudyProcess 'compact' $extra $true
        if (!(Test-CompletedStudy 'fresh-compact')) {throw 'Supplement incomplete'}
    }
    Write-StageEvent 'queue' 'complete' @{semantic_review='separate'}
} catch {
    Write-StageEvent 'queue' 'failed' $_.Exception.Message
    throw
} finally { $lock.Dispose() }
