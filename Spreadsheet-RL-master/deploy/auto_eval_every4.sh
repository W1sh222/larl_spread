#!/bin/bash
# 每 4 步自动做一次独立 300 条评估：
#   等 global_step_N（N 为 4 的倍数）完整落盘 -> 停训练 -> eval_ckpt.sh 评 300 条 -> 从该 ckpt 续训
# 用法: setsid nohup bash deploy/auto_eval_every4.sh >/dev/null 2>&1 &
# 说明：评估与训练共用 GPU 4-7，只能串行；评估期间训练暂停（约 1 小时/次）。
set -u
REPO=${REPO:-/remote-home/yichengfu/larl/Spreadsheet-RL-master}
EXP=${EXP_NAME:-fullparam-4b-32x16-paper}
CKPT_ROOT=${CKPT_ROOT:-/remote-home/share/yichengfu/checkpoints}
CK="$CKPT_ROOT/spreadsheet-rl/$EXP"
VALF=${VAL_FILES:-data/val_300_seed42.parquet}
STEP_EVERY=${STEP_EVERY:-4}
TOTAL_STEPS=${TOTAL_STEPS:-60}
SAVE_FREQ=${SAVE_FREQ:-2}
TEST_FREQ=${TEST_FREQ:--1}
LOG_DIR="$REPO/logs/debug"
STATE="$LOG_DIR/auto_eval_state.txt"
ALOG="$LOG_DIR/auto_eval_every4.log"
RAY_BIN=/remote-home/yichengfu/anaconda3/envs/spread/bin/ray
mkdir -p "$LOG_DIR"

log(){ echo "[$(date '+%F %T')] $*" >> "$ALOG"; }

exec 9>"$LOG_DIR/auto_eval.lock"
flock -n 9 || { echo "已有编排实例在运行"; exit 1; }

gpu_used(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F', *' '$1>=4 && $2>2000 {c++} END{print c+0}'; }
training_alive(){ pgrep -f "verl.trainer.main_ppo" >/dev/null 2>&1; }

# 相对当前时间 1 分钟内还有改动 -> 可能正在写
recently_touched(){ [ -n "$(find "$1" -maxdepth 0 -mmin -1 2>/dev/null)" ]; }

ckpt_ready(){
  local d=$1 r f
  [ -f "$d/data.pt" ] || return 1
  recently_touched "$d" && return 1
  for r in 0 1 2 3; do
    f="$d/actor/model_world_size_4_rank_$r.pt"
    [ -f "$f" ] || return 1
    [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -gt 4000000000 ] || return 1
  done
  return 0
}

cleanup_procs(){
  pkill -TERM -f "deploy/run_paper.sh" 2>/dev/null
  pkill -TERM -f "deploy/run_grpo.sh" 2>/dev/null
  pkill -TERM -f "verl.trainer.main_ppo" 2>/dev/null
  sleep 20
  pkill -KILL -f "deploy/run_paper.sh" 2>/dev/null
  pkill -KILL -f "deploy/run_grpo.sh" 2>/dev/null
  pkill -KILL -f "verl.trainer.main_ppo" 2>/dev/null
  pkill -KILL -f "vLLMHttpServer" 2>/dev/null
  pkill -KILL -f "ray::" 2>/dev/null
  [ -x "$RAY_BIN" ] && "$RAY_BIN" stop --force >/dev/null 2>&1
  local i
  for i in $(seq 1 60); do
    [ "$(gpu_used)" -eq 0 ] && { log "GPU 4-7 已释放"; return 0; }
    sleep 10
  done
  log "警告：GPU 4-7 仍有占用（$(gpu_used) 张）"
  return 1
}

start_training(){
  local n=$1
  local lg="$LOG_DIR/paper_step${n}_$(date +%Y%m%d_%H%M%S).outer.log"
  ( cd "$REPO" && RESUME_DIR="$CK/global_step_$n" VAL_BEFORE_TRAIN=False \
      TOTAL_STEPS="$TOTAL_STEPS" SAVE_FREQ="$SAVE_FREQ" TEST_FREQ="$TEST_FREQ" \
      SPREADSHEET_RL_REWARD_MAX_CONCURRENT="${REWARD_CONC:-2}" \
      SHEET_ARENA_RECALC_MAX_CONCURRENT="${RECALC_CONC:-2}" \
      ACTOR_MAX_TOKEN_LEN="${ACTOR_MAX_TOKEN_LEN:-29696}" \
      setsid nohup bash deploy/run_paper.sh ${PAPER_EXTRA_ARGS:-} > "$lg" 2>&1 < /dev/null & )
  log "已从 global_step_$n 续训，日志: $lg"
}

last=$(cat "$STATE" 2>/dev/null || echo 4)
log "编排启动：每 $STEP_EVERY 步做一次 300 条独立评估，已评估到 step $last"

while true; do
  next=""
  for d in $(ls -d "$CK"/global_step_* 2>/dev/null | sed 's|.*/||' | sed 's/global_step_//' | sort -n); do
    [ $((d % STEP_EVERY)) -eq 0 ] || continue
    [ "$d" -gt "$last" ] || continue
    ckpt_ready "$CK/global_step_$d" || continue
    next=$d
    break
  done

  if [ -z "$next" ]; then
    if ! training_alive; then
      log "训练进程已消失且没有待评估的新 checkpoint，编排退出"
      exit 1
    fi
    sleep 60
    continue
  fi

  log "检测到 global_step_$next 完整保存，暂停训练做 300 条评估"
  cleanup_procs
  evlog="$LOG_DIR/eval_step${next}_300_auto.log"
  ( cd "$REPO" && timeout 7200 env SPREADSHEET_RL_REWARD_MAX_CONCURRENT="${EVAL_REWARD_CONC:-2}" SHEET_ARENA_RECALC_MAX_CONCURRENT="${EVAL_REWARD_CONC:-2}" \
      bash deploy/eval_ckpt.sh "$CK/global_step_$next" "$VALF" "eval-step${next}-300" 64 ) > "$evlog" 2>&1
  rc=$?
  acc=$(grep -oE "val-core/sheet_arena/acc/mean@1:[0-9.]+" "$evlog" 2>/dev/null | tail -1)
  log "step $next 评估结束 rc=$rc ${acc:-未取到acc}（日志 $evlog）"
  echo "$next" > "$STATE"
  last=$next
  if [ "$next" -ge "$TOTAL_STEPS" ]; then
    log "已到最终步 $next，编排结束"
    exit 0
  fi
  cleanup_procs
  start_training "$next"
  sleep 90
done
