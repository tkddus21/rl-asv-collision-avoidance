<#
.SYNOPSIS
    이산/연속 제어 비교 실험을 시드별로 학습·평가한다.

.DESCRIPTION
    6개 설정(ppo / ppo-discrete / a2c / a2c-discrete / dqn / sarsa)을 지정한 시드로 실행한다.
    결과는 results/metrics.csv에 누적되고, 학습 곡선은 results/logs/<run>_s<seed>/monitor.monitor.csv에 남는다.

    실측(5시드 x 6설정 = 30회, 순차): 1회당 평균 10.0분, 전체 약 5.0시간.

    -Parallel N 을 주면 N개를 동시에 돌린다. 학습 시간의 63%가 단일 스레드 환경
    시뮬레이션이라(실측 793스텝/초) 코어 수만큼 거의 선형으로 빨라진다.
    metrics.csv 동시 기록은 src/evaluate.py의 파일 락으로 직렬화된다.

.EXAMPLE
    # 파일럿 — 시드 0만
    .\run_comparison.ps1 -Seeds 0

.EXAMPLE
    # 본 실험을 4개 동시 실행으로 (5시간 -> 약 1.7시간)
    .\run_comparison.ps1 -Seeds 0,1,2,3,4 -Parallel 4

.EXAMPLE
    # 학습은 끝났고 평가만 다시
    .\run_comparison.ps1 -Seeds 0 -SkipTrain
#>
param(
    [int[]]$Seeds = @(0),
    [string[]]$Configs = @(
        "ppo_ocean_calm",
        "ppo_ocean_calm_discrete",
        "a2c_ocean_calm",
        "a2c_ocean_calm_discrete",
        "dqn_ocean_calm",
        "sarsa_ocean_calm"
    ),
    # 동시 실행 수. 1이면 기존과 같은 순차 실행.
    [ValidateRange(1, 32)]
    [int]$Parallel = 1,
    # 실행 하나가 쓸 BLAS/torch 스레드 수.
    #
    # 반드시 -Parallel과 무관한 고정값이어야 한다. 스레드 수가 바뀌면 BLAS 누적 순서가
    # 바뀌어 같은 시드라도 학습 궤적이 갈린다(실측: 10 롤아웃 만에 파라미터 26% 발산,
    # 같은 스레드 수면 비트 단위로 동일). 이 값이 Parallel에 따라 달라지면 "몇 개를
    # 동시에 돌렸는가"가 결과에 섞여 시드로 짝지은 비교가 성립하지 않는다.
    #
    # 1로 고정한 이유: 학습 시간의 63%가 단일 스레드 환경 시뮬레이션이라 스레드를
    # 늘려도 이득이 작고, 1이면 코어 수만큼 동시 실행할 수 있다.
    [ValidateRange(1, 64)]
    [int]$ThreadsPerRun = 1,
    # 최종 모델 외에 추가로 평가할 체크포인트 스텝. 설정의 output.checkpoints에
    # 같은 값이 있어야 저장된다. 예: -AtSteps 300000 (600k 학습의 중간 지점)
    [int[]]$AtSteps = @(),
    [switch]$SkipTrain,
    [switch]$SkipEval
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "가상환경을 찾을 수 없습니다: $py" }

# 설정 파일은 시작 전에 모두 확인한다 — 오타 하나로 몇 시간을 버리지 않기 위해.
foreach ($cfg in $Configs) {
    $p = Join-Path $root "configs\$cfg.yaml"
    if (-not (Test-Path $p)) { throw "설정 파일이 없습니다: configs/$cfg.yaml" }
}

# 물리코어 기준으로 스레드를 배분한다(SMT 논리코어까지 쓰면 오히려 느려진다).
$physical = try {
    (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
} catch { [int]([Environment]::ProcessorCount / 2) }
if (-not $physical -or $physical -lt 1) { $physical = [Environment]::ProcessorCount }
if (($Parallel * $ThreadsPerRun) -gt $physical) {
    Write-Warning ("동시 실행 $Parallel x 실행당 $ThreadsPerRun 스레드 = $($Parallel * $ThreadsPerRun) 이 " +
        "물리코어 $physical 개를 넘습니다. 경합으로 느려질 수 있습니다.")
}
if ($ThreadsPerRun -ne 1) {
    Write-Warning ("ThreadsPerRun=$ThreadsPerRun 입니다. 기본값(1)으로 얻은 기존 결과와 같은 시드라도 " +
        "학습 궤적이 달라져 시드로 짝지은 비교가 성립하지 않습니다.")
}

# 자식 python이 상속한다. 병렬 실행 시 스레드 과다구독을 막는 핵심 설정.
$env:OMP_NUM_THREADS = "$ThreadsPerRun"
$env:MKL_NUM_THREADS = "$ThreadsPerRun"
$env:OPENBLAS_NUM_THREADS = "$ThreadsPerRun"

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = Join-Path $root "results\run_logs"
$runLogDir = Join-Path $logDir "comparison_$stamp"
New-Item -ItemType Directory -Force -Path $runLogDir | Out-Null
$log = Join-Path $logDir "comparison_$stamp.log"

function Write-Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Write-Output $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

# 같은 시드끼리 몰리지 않게 (설정, 시드) 순서로 펼친다 — 병렬 슬롯에 서로 다른
# 알고리즘이 섞여 메모리·CPU 사용 패턴이 고르게 된다.
$jobs = foreach ($seed in $Seeds) {
    foreach ($cfg in $Configs) {
        [pscustomobject]@{ Seed = $seed; Config = $cfg }
    }
}
$total = $jobs.Count
$runStart = Get-Date

Write-Log "=== 비교 실험 시작 ==="
Write-Log "시드: $($Seeds -join ', ')  |  설정 $($Configs.Count)개  |  총 $total 회 학습"
Write-Log "동시 실행: $Parallel  |  실행당 스레드: $ThreadsPerRun (고정)  |  물리코어: $physical"
Write-Log "로그: $log"
Write-Log "실행별 상세 로그: $runLogDir"

# ForEach-Object 블록 안의 대입은 지역 변수를 만들 수 있으므로 스코프를 명시한다.
$script:done = 0
$script:failed = @()
$script:sumMinutes = 0.0

$jobs | ForEach-Object -ThrottleLimit $Parallel -Parallel {
    $py = $using:py
    $root = $using:root
    $runLogDir = $using:runLogDir
    $skipTrain = $using:SkipTrain
    $skipEval = $using:SkipEval

    # 병렬 러너스페이스는 부모의 현재 위치를 물려받지 않는다. `-m src.train`과
    # 상대경로 설정을 쓰므로 반드시 저장소 루트로 옮겨야 한다.
    Set-Location $root

    $cfg = $_.Config
    $seed = $_.Seed
    $path = "configs/$cfg.yaml"
    $runLog = Join-Path $runLogDir "${cfg}_s${seed}.log"
    $t0 = Get-Date
    $err = $null
    $summary = ""

    if (-not $skipTrain) {
        & $py -m src.train --config $path --seed $seed 2>&1 |
            Out-File -FilePath $runLog -Append -Encoding utf8
        if ($LASTEXITCODE -ne 0) { $err = "학습 실패 (exit $LASTEXITCODE)" }
    }

    if (-not $err -and -not $skipEval) {
        # 중간 체크포인트를 먼저 평가하고 최종을 마지막에 — 요약줄은 최종 결과가 남는다
        foreach ($step in $using:AtSteps) {
            $ckOut = & $py -m src.evaluate --config $path --seed $seed --at-step $step 2>&1
            $ckOut | Out-File -FilePath $runLog -Append -Encoding utf8
            if ($LASTEXITCODE -ne 0) { $err = "체크포인트($step) 평가 실패 (exit $LASTEXITCODE)"; break }
        }
    }

    if (-not $err -and -not $skipEval) {
        $evalOut = & $py -m src.evaluate --config $path --seed $seed 2>&1
        $evalOut | Out-File -FilePath $runLog -Append -Encoding utf8
        if ($LASTEXITCODE -ne 0) {
            $err = "평가 실패 (exit $LASTEXITCODE)"
        } else {
            $hit = $evalOut | Select-String "success_rate" | Select-Object -Last 1
            if ($hit) { $summary = $hit.ToString() }
        }
    }

    [pscustomobject]@{
        Config  = $cfg
        Seed    = $seed
        Minutes = ((Get-Date) - $t0).TotalMinutes
        Summary = $summary
        Error   = $err
    }
} | ForEach-Object {
    $script:done++
    $script:sumMinutes += $_.Minutes
    if ($_.Error) {
        $script:failed += "$($_.Config) (seed=$($_.Seed)): $($_.Error)"
        Write-Log "!! [$script:done/$total] $($_.Config) (seed=$($_.Seed)) $($_.Error) — 로그: $($_.Config)_s$($_.Seed).log"
    } else {
        if ($_.Summary) { Write-Log "    $($_.Summary)" }
        $elapsed = ((Get-Date) - $runStart).TotalMinutes
        # 병렬이어도 그대로 맞는다: 남은시간 = 남은개수 / (지금까지 실측 처리율)
        $eta = ($elapsed / $script:done) * ($total - $script:done)
        Write-Log ("[$script:done/$total] $($_.Config) (seed=$($_.Seed)) 완료 — {0:N1}분 | 경과 {1:N1}분 | 남은 예상 {2:N1}분" -f $_.Minutes, $elapsed, $eta)
    }
}

$wall = ((Get-Date) - $runStart).TotalMinutes
Write-Log ("=== 전체 완료 — 총 {0:N1}분 ===" -f $wall)
if ($Parallel -gt 1 -and $wall -gt 0) {
    # 실제로 얻은 가속비 = 각 실행 소요시간의 합 / 벽시계 시간
    Write-Log ("실행시간 합계 {0:N1}분 / 벽시계 {1:N1}분 = 실측 가속 {2:N2}배 (동시 {3}개)" -f $script:sumMinutes, $wall, ($script:sumMinutes / $wall), $Parallel)
}
Write-Log "지표: results/metrics.csv"
Write-Log "학습곡선: results/logs/<설정>_s<시드>/monitor.monitor.csv"

if ($script:failed.Count -gt 0) {
    Write-Log "!! 실패 $($script:failed.Count)건:"
    foreach ($f in $script:failed) { Write-Log "     $f" }
    exit 1
}
