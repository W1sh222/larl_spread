#!/bin/bash
# 等待当前单步加速实验（step 11）结束：成功、报错退出或长时间停滞均视为结束。
# 结束后自动选择最优参数，从最新完整 checkpoint 启动 60 步训练，并挂上每 4 步 300 条评估编排。
# 用法: setsid nohup bash deploy/auto_continue_60.sh >/dev/null 2>&1 &
set -u
REPO=${REPO:-/remote-home/yichengfu/larl/Spreadsheet-RL-master}
EXP=${EXP_NAME:-fullparam-4b-32x16-paper}
CKPT_ROOT=${CKPT_ROOT:-/remote-home/share/yichengfu/checkpoints}
CK="$CKPT_ROOT/spreadsheet-rl/$EXP"
LOG_DIR="$REPO/logs/debug"
WLOG="$LOG_DIR/auto_continue_60.log"
RAY_BIN=/remote-home/yichengfu/anaconda3/envs/spread/bin/ray
TOTAL_STEPS=60
SAVE_FREQ=1
BASELINE_UPD=3397          # step 9（offload 关闭、balance_batch=False）的 update_actor 秒数
STALL_MIN=45               # 训练侧日志持续多少分钟无进展则判定卡死
mkdir -p "$LOG_DIR"
log(){ echo "[$(date '+%F %T')] $*" >> "$WLOG"; }

exec 8>"$LOG_DIR/auto_continue_60.lock"
flock -n 8 || { echo "已有 auto_continue_60 在运行"; exit 1; }

CURLOG=$(cat /tmp/last_run_log.txt 2>/dev/null)
[ -n "$CURLOG" ] || { log "找不到当前训练日志，退出"; exit 1; }
log "watcher 启动，监控 $CURLOG；基线 update_actor=${BASELINE_UPD}s"

progress_cnt(){ grep -ac "AgentLoopWorker\|RewardLoopWorker\|WorkerDict\|TaskRunner" "$CURLOG" 2>/dev/null || echo 0; }

RESULT=running
last_cnt=$(progress_cnt)
stall=0
while true; do
  if grep -qa "step:11" "$CURLOG" 2>/dev/null; then RESULT=finished; break; fi
  if ! pgrep -f "verl.trainer.main_ppo" >/dev/null 2>&1; then RESULT=exited; break; fi
  cnt=$(progress_cnt)
  if [ "$cnt" -gt "$last_cnt" ]; then stall=0; last_cnt=$cnt; else stall=$((stall+1)); fi
  if [ "$stall" -ge "$STALL_MIN" ]; then RESULT=stalled; break; fi
  sleep 60
done
log "step 11 结束，原因=$RESULT（连续无进展 ${stall} 分钟）"

UPD=$(grep -aoE "timing_s/update_actor:[0-9.]+" "$CURLOG" 2>/dev/null | tail -1 | cut -d: -f2)
BAL=False
if [ "$RESULT" = "finished" ] && [ -n "$UPD" ]; then
  keep=$(awk -v u="$UPD" -v b="$BASELINE_UPD" 'BEGIN{print (u < b*0.9) ? 1 : 0}')
  [ "$keep" = "1" ] && BAL=True
fi
log "update_actor=${UPD:-无}；balance_batch 选择 $BAL（规则：完成且比基线快 10% 以上才保留）"

# 最新完整 checkpoint
latest=""
for d in $(ls -d "$CK"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n); do
  [ -f "$CK/global_step_$d/data.pt" ] || continue
  [ -f "$CK/global_step_$d/actor/model_world_size_4_rank_0.pt" ] || continue
  latest=$d
done
[ -n "$latest" ] || { log "没有可用 checkpoint，退出"; exit 1; }
log "续训起点 global_step_$latest"

# 清理旧进程
pkill -TERM -f "deploy/run_paper.sh" 2>/dev/null
pkill -TERM -f "verl.trainer.main_ppo" 2>/dev/null
sleep 20
pkill -KILL -f "deploy/run_paper.sh" 2>/dev/null
pkill -KILL -f "verl.trainer.main_ppo" 2>/dev/null
pkill -KILL -f "vLLMHttpServer" 2>/dev/null
[ -x "$RAY_BIN" ] && "$RAY_BIN" stop --force >/dev/null 2>&1
sleep 15
log "旧训练进程已清理，GPU 占用: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '$1>=4 && $2>2000 {c++} END{print c+0}') 张"

EXTRA="actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False trainer.balance_batch=$BAL"
LG="$LOG_DIR/paper_60step_$(date +%Y%m%d_%H%M%S).outer.log"
( cd "$REPO" && RESUME_DIR="$CK/global_step_$latest" TOTAL_STEPS=$TOTAL_STEPS SAVE_FREQ=$SAVE_FREQ \
    SPREADSHEET_RL_REWARD_MAX_CONCURRENT=2 SHEET_ARENA_RECALC_MAX_CONCURRENT=2 \
    ACTOR_MAX_TOKEN_LEN=29696 \
    setsid nohup bash deploy/run_paper.sh $EXTRA > "$LG" 2>&1 < /dev/null & )
log "60 步训练已启动：resume=global_step_$latest TOTAL_STEPS=60 SAVE_FREQ=1 balance_batch=$BAL token=29696 offload=False 评分/重算并发=2"
log "训练日志 $LG"
echo "$LG" > /tmp/last_run_log.txt

sleep 120
( cd "$REPO" && TOTAL_STEPS=$TOTAL_STEPS SAVE_FREQ=$SAVE_FREQ PAPER_EXTRA_ARGS="$EXTRA" \
    REWARD_CONC=2 RECALC_CONC=2 EVAL_REWARD_CONC=2 ACTOR_MAX_TOKEN_LEN=29696 \
    setsid nohup bash deploy/auto_eval_every4.sh >/dev/null 2>&1 < /dev/null & )
log "每 4 步 300 条评估编排已启动"
log "watcher 完成"
