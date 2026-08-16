#!/usr/bin/env bash
# run_comparison.ps1의 macOS/bash 이식판.
#
# 이산/연속 제어 비교 실험을 시드별로 학습·평가한다. 결과는 results/metrics.csv에
# 누적되고, 학습 곡선은 results/logs/<run>_s<seed>/monitor.monitor.csv에 남는다.
#
# -Parallel N을 주면 N개를 동시에 돌린다(BSD xargs -P 사용). metrics.csv 동시 기록은
# src/evaluate.py의 파일 락으로 직렬화되므로 병렬 실행해도 안전하다.
#
# 예시:
#   ./run_comparison.sh                              # 기본 6설정, 시드 0만
#   ./run_comparison.sh --seeds "0 1 2 3 4"          # 본 실험 (5시드 x 6설정 = 30회)
#   ./run_comparison.sh --seeds "0 1 2 3 4" --parallel 4
#   ./run_comparison.sh --seeds 0 --skip-train        # 학습은 끝났고 평가만 다시
#   ./run_comparison.sh --preset full --seeds "0 1 2 3 4" --at-steps 300000
#                                                      # sac/파일럿/600k까지 포함한 확장 세트
#
# ThreadsPerRun(=OMP/MKL/OPENBLAS_NUM_THREADS)은 기본값(1)에서 절대 바꾸지 말 것 —
# 스레드 수가 바뀌면 BLAS 누적 순서가 달라져 같은 시드라도 학습 궤적이 갈린다
# (실측: 10 롤아웃 만에 파라미터 26% 발산). 이 값이 --parallel에 따라 달라지면
# "몇 개를 동시에 돌렸는가"가 결과에 섞여 시드로 짝지은 비교가 성립하지 않는다.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$ROOT/$(basename "${BASH_SOURCE[0]}")"
PY="${RL_ASV_PYTHON:-/opt/miniconda3/envs/rl-asv/bin/python}"

# ── 내부용 서브커맨드: xargs가 병렬로 호출하는 "실행 1건" ──────────────────
# (사용자가 직접 호출하지 않는다. 아래 메인 로직이 "$SELF" __run_one cfg seed 형태로 부른다.)
if [[ "${1:-}" == "__run_one" ]]; then
    cfg="$2"
    seed="$3"
    path="configs/${cfg}.yaml"
    run_log="${RUN_LOG_DIR}/${cfg}_s${seed}.log"
    t0=$(date +%s)
    err=""

    cd "$ROOT" || exit 1

    if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
        "$PY" -m src.train --config "$path" --seed "$seed" >>"$run_log" 2>&1 || err="학습 실패"
    fi

    if [[ -z "$err" && "${SKIP_EVAL:-0}" != "1" ]]; then
        # 중간 체크포인트를 먼저 평가하고 최종을 마지막에 — 요약줄은 최종 결과가 남는다
        for step in ${AT_STEPS_STR:-}; do
            "$PY" -m src.evaluate --config "$path" --seed "$seed" --at-step "$step" >>"$run_log" 2>&1 \
                || { err="체크포인트(${step}) 평가 실패"; break; }
        done
    fi

    summary=""
    if [[ -z "$err" && "${SKIP_EVAL:-0}" != "1" ]]; then
        eval_out=$("$PY" -m src.evaluate --config "$path" --seed "$seed" 2>&1)
        rc=$?
        printf '%s\n' "$eval_out" >>"$run_log"
        if [[ $rc -ne 0 ]]; then
            err="평가 실패"
        else
            summary=$(printf '%s\n' "$eval_out" | grep "success_rate" | tail -1)
        fi
    fi

    minutes=$(awk -v a="$t0" -v b="$(date +%s)" 'BEGIN{printf "%.1f", (b-a)/60}')
    if [[ -n "$err" ]]; then
        printf 'FAIL|%s|%s|%s|%s\n' "$cfg" "$seed" "$minutes" "$err"
    else
        printf 'OK|%s|%s|%s|%s\n' "$cfg" "$seed" "$minutes" "$summary"
    fi
    exit 0
fi

# ── 메인 ─────────────────────────────────────────────────────────────────

BASE_CONFIGS=(ppo_ocean_calm ppo_ocean_calm_discrete a2c_ocean_calm a2c_ocean_calm_discrete dqn_ocean_calm sarsa_ocean_calm)
FULL_EXTRA_CONFIGS=(
    sac_ocean_calm
    pilot_ppo_g995 pilot_ppo_g999
    pilot_a2c_g995 pilot_a2c_g999
    pilot_dqn_g995 pilot_dqn_g999
    ppo_ocean_calm_600k ppo_ocean_calm_discrete_600k
    a2c_ocean_calm_600k a2c_ocean_calm_discrete_600k
    dqn_ocean_calm_600k sarsa_ocean_calm_600k
)

SEEDS=(0)
CONFIGS=("${BASE_CONFIGS[@]}")
PARALLEL=1
THREADS_PER_RUN=1
AT_STEPS=()
SKIP_TRAIN=0
SKIP_EVAL=0

usage() {
    cat <<USAGE
사용법: $(basename "$SELF") [옵션]
  --seeds "0 1 2 3 4"        시드 목록 (기본: "0", 공백구분 문자열)
  --configs "cfg1 cfg2 .."   설정 목록 (기본: 6개 비교실험 세트, 공백구분)
  --preset base|full          base=기본 6설정(기본값), full=+sac/파일럿/600k (--configs 무시)
  --parallel N                 동시 실행 수 (기본 1)
  --threads-per-run N          실행당 BLAS/torch 스레드 수 (기본 1, 바꾸지 말 것 — 위 주석 참고)
  --at-steps "300000"          최종 모델 외 추가로 평가할 체크포인트 스텝 (공백구분, 600k 설정용)
  --skip-train                 학습 건너뛰고 평가만
  --skip-eval                  평가 건너뛰고 학습만
  -h, --help                   도움말
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seeds) read -r -a SEEDS <<<"$2"; shift 2 ;;
        --configs) read -r -a CONFIGS <<<"$2"; shift 2 ;;
        --preset)
            case "$2" in
                base) CONFIGS=("${BASE_CONFIGS[@]}") ;;
                full) CONFIGS=("${BASE_CONFIGS[@]}" "${FULL_EXTRA_CONFIGS[@]}") ;;
                *) echo "알 수 없는 preset: $2 (base|full)" >&2; exit 1 ;;
            esac
            shift 2 ;;
        --parallel) PARALLEL="$2"; shift 2 ;;
        --threads-per-run) THREADS_PER_RUN="$2"; shift 2 ;;
        --at-steps) read -r -a AT_STEPS <<<"$2"; shift 2 ;;
        --skip-train) SKIP_TRAIN=1; shift ;;
        --skip-eval) SKIP_EVAL=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "알 수 없는 옵션: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ ! -x "$PY" ]]; then
    echo "python을 찾을 수 없습니다: $PY (RL_ASV_PYTHON 환경변수로 conda env 경로를 지정하세요)" >&2
    exit 1
fi

# 설정 파일은 시작 전에 모두 확인한다 — 오타 하나로 시간을 버리지 않기 위해.
for cfg in "${CONFIGS[@]}"; do
    if [[ ! -f "$ROOT/configs/${cfg}.yaml" ]]; then
        echo "설정 파일이 없습니다: configs/${cfg}.yaml" >&2
        exit 1
    fi
done

PHYSICAL=$(sysctl -n hw.physicalcpu 2>/dev/null || nproc 2>/dev/null || echo 1)
if (( PARALLEL * THREADS_PER_RUN > PHYSICAL )); then
    echo "경고: 동시 실행 ${PARALLEL} x 실행당 ${THREADS_PER_RUN} 스레드 = $((PARALLEL * THREADS_PER_RUN))개가 물리코어 ${PHYSICAL}개를 넘습니다. 경합으로 느려질 수 있습니다." >&2
fi
if (( THREADS_PER_RUN != 1 )); then
    echo "경고: --threads-per-run=${THREADS_PER_RUN}. 기본값(1)과 다르면 같은 시드라도 학습 궤적이 달라져 시드로 짝지은 비교가 성립하지 않습니다." >&2
fi

export PY ROOT
export OMP_NUM_THREADS="$THREADS_PER_RUN"
export MKL_NUM_THREADS="$THREADS_PER_RUN"
export OPENBLAS_NUM_THREADS="$THREADS_PER_RUN"
export SKIP_TRAIN SKIP_EVAL
export AT_STEPS_STR="${AT_STEPS[*]:-}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$ROOT/results/run_logs"
RUN_LOG_DIR="$LOG_DIR/comparison_${STAMP}"
mkdir -p "$RUN_LOG_DIR"
LOG="$LOG_DIR/comparison_${STAMP}.log"
export RUN_LOG_DIR

log() {
    local line
    line="[$(date +%H:%M:%S)] $*"
    echo "$line"
    echo "$line" >>"$LOG"
}

# 같은 시드끼리 몰리지 않게 (시드, 설정) 순서로 펼친다.
JOBS_FILE="$(mktemp)"
FAILED_FILE="$(mktemp)"
trap 'rm -f "$JOBS_FILE" "$FAILED_FILE"' EXIT
for seed in "${SEEDS[@]}"; do
    for cfg in "${CONFIGS[@]}"; do
        printf '%s\n%s\n' "$cfg" "$seed" >>"$JOBS_FILE"
    done
done
TOTAL=${#SEEDS[@]}
TOTAL=$(( TOTAL * ${#CONFIGS[@]} ))
RUN_START=$(date +%s)

log "=== 비교 실험 시작 ==="
log "시드: ${SEEDS[*]}  |  설정 ${#CONFIGS[@]}개  |  총 ${TOTAL} 회 학습"
log "동시 실행: ${PARALLEL}  |  실행당 스레드: ${THREADS_PER_RUN} (고정)  |  물리코어: ${PHYSICAL}"
log "로그: $LOG"
log "실행별 상세 로그: $RUN_LOG_DIR"

done_count=0
sum_minutes=0

while IFS='|' read -r status cfg seed minutes info; do
    done_count=$((done_count + 1))
    sum_minutes=$(awk -v s="$sum_minutes" -v m="$minutes" 'BEGIN{printf "%.2f", s + m}')
    if [[ "$status" == "FAIL" ]]; then
        echo "${cfg} (seed=${seed}): ${info}" >>"$FAILED_FILE"
        log "!! [${done_count}/${TOTAL}] ${cfg} (seed=${seed}) ${info} — 로그: ${cfg}_s${seed}.log"
    else
        [[ -n "$info" ]] && log "    ${info}"
        now=$(date +%s)
        elapsed_min=$(awk -v a="$RUN_START" -v b="$now" 'BEGIN{printf "%.2f", (b-a)/60}')
        eta_min=$(awk -v e="$elapsed_min" -v d="$done_count" -v t="$TOTAL" 'BEGIN{printf "%.1f", (d>0)?(e/d)*(t-d):0}')
        log "[${done_count}/${TOTAL}] ${cfg} (seed=${seed}) 완료 — ${minutes}분 | 경과 ${elapsed_min}분 | 남은 예상 ${eta_min}분"
    fi
done < <(xargs -P "$PARALLEL" -n 2 "$SELF" __run_one <"$JOBS_FILE")

WALL_MIN=$(awk -v a="$RUN_START" -v b="$(date +%s)" 'BEGIN{printf "%.1f", (b-a)/60}')
log "=== 전체 완료 — 총 ${WALL_MIN}분 ==="
if (( PARALLEL > 1 )); then
    SPEEDUP=$(awk -v s="$sum_minutes" -v w="$WALL_MIN" 'BEGIN{ if (w>0) printf "%.2f", s/w; else print "0" }')
    log "실행시간 합계 ${sum_minutes}분 / 벽시계 ${WALL_MIN}분 = 실측 가속 ${SPEEDUP}배 (동시 ${PARALLEL}개)"
fi
log "지표: results/metrics.csv"
log "학습곡선: results/logs/<설정>_s<시드>/monitor.monitor.csv"

if [[ -s "$FAILED_FILE" ]]; then
    FAILED_COUNT=$(wc -l <"$FAILED_FILE" | tr -d ' ')
    log "!! 실패 ${FAILED_COUNT}건:"
    while IFS= read -r f; do log "     $f"; done <"$FAILED_FILE"
    exit 1
fi
