#!/bin/bash
# GMU=0.7 训练看门狗：训练/评估进程异常消失时，回退 GMU=0.6 重启训练与编排。
# 只自动回退一次（0.7 -> 0.6）；回退后若再崩溃则仅记录日志，等待人工处理。
# 正常跑完 60 步或编排存在期间不动作。
set -u
REPO=/remote-home/yichengfu/larl/Spreadsheet-RL-master
CK=/remote-home/share/yichengfu/checkpoints/spreadsheet-rl/fullparam-4b-32x16-paper
LOG_DIR="$REPO/logs/debug"
WLOG="$LOG_DIR/gmu_watchdog.log"
STATE="$LOG_DIR/gmu_watchdog_fallback.done"
BASE="actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False trainer.balance_batch=True"
mkdir -p "$LOG_DIR"
log(){ echo "[$(date '+%F %T')] $*" >> "$WLOG"; }

exec 8>"$LOG_DIR/gmu_watchdog.lock"
flock -n 8 || { echo "已有 watchdog 在运行"; exit 1; }

log "watchdog 启动（GMU=0.7 守护，异常回退 0.6）"
while true; do
  sleep 180
  # 训练或评估任一存活即正常
  if pgrep -f "verl.trainer.main_ppo" >/dev/null 2>&1 || pgrep -f "deploy/eval_ckpt.sh" >/dev/null 2>&1; then
    continue
  fi
  latest=$(ls -d "$CK"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1)
  latest=${latest:-0}
  if [ "$latest" -ge 60 ]; then
    log "已跑完 60 步，watchdog 退出"
    break
  fi
  if [ -f "$STATE" ]; then
    log "训练/评估再次消失（已回退过一次，最新 step $latest），不再自动重启，等待人工处理"
    break
  fi
  log "检测到训练/评估均消失（最新 step $latest），回退 GMU=0.6 重启训练与编排"
  pkill -KILL -f "deploy/auto_eval_every4.sh" 2>/dev/null
  pkill -KILL -f "deploy/run_paper.sh" 2>/dev/null
  pkill -KILL -f "vLLMHttpServer" 2>/dev/null
  /remote-home/yichengfu/anaconda3/envs/spread/bin/ray stop --force >/dev/null 2>&1
  sleep 30
  ( cd "$REPO" && GMU=0.6 RESUME_DIR="$CK/global_step_$latest" TOTAL_STEPS=60 SAVE_FREQ=1 \
      SPREADSHEET_RL_REWARD_MAX_CONCURRENT=2 SHEET_ARENA_RECALC_MAX_CONCURRENT=2 \
      ACTOR_MAX_TOKEN_LEN=29696 \
      setsid nohup bash deploy/run_paper.sh $BASE > "$LOG_DIR/paper_60step_gmu06_fallback_$(date +%Y%m%d_%H%M%S).outer.log" 2>&1 < /dev/null 8>&- & )
  sleep 120
  ( cd "$REPO" && GMU=0.6 TOTAL_STEPS=60 SAVE_FREQ=1 PAPER_EXTRA_ARGS="$BASE" \
      REWARD_CONC=2 RECALC_CONC=2 EVAL_REWARD_CONC=2 ACTOR_MAX_TOKEN_LEN=29696 \
      setsid nohup bash deploy/auto_eval_every4.sh >/dev/null 2>&1 < /dev/null 8>&- & )
  touch "$STATE"
  log "已按 GMU=0.6 从 global_step_$latest 恢复训练并重启编排"
done
