#!/bin/bash
# 等 global_step_14 落盘后，按顺序做单变量加速实验，每个实验只跑一步：
#   E1 balance_batch=True                  14 -> 15
#   E2 reshard_after_forward=False         15 -> 16
#   E3 enable_gradient_checkpointing=False 16 -> 17（token 上限固定 29696）
# 串联依赖（边实验边训练）：实验 checkpoint 直接写入主训练目录，权重不浪费。
# 某步失败则该步权重不推进，下一实验自动从最近可用 checkpoint 重跑同一步（不同变量）。
# 结束后从主目录最新 checkpoint 恢复基线 60 步训练 + 每 4 步评估编排。
# 用法: setsid nohup bash deploy/speed_experiments.sh >/dev/null 2>&1 &
#
# 修复记录（2026-12-03）：
#   1. run_one 启动宽限 180s + 连续 3 次 pgrep miss 才判定退出。
#      旧版启动后立即 pgrep，bash 脚本链尚未 fork 出 main_ppo，误判退出并 cleanup
#      把正在启动的进程 pkill，导致 E1 秒死、E2/E3 连环失败。
#   2. 完成检测改为 ckpt_ready（含 2 分钟 mtime 稳定检查），不再 grep 日志行首：
#      verl 日志行首是 ANSI 颜色码 + (TaskRunner pid=...) 前缀，"^step:N " 匹配不上。
#   3. cleanup 后新增 wait_gpu_free，等 GPU 4-7 显存真正释放再启动下一进程。
#   4. fd 7 锁文件会被 setsid 子进程继承导致 flock 永不释放，锁文件名带 v2
#      避开旧继承者，且所有后台启动处加 7>&- 切断继承。
set -u
REPO=${REPO:-/remote-home/yichengfu/larl/Spreadsheet-RL-master}
EXP=${EXP_NAME:-fullparam-4b-32x16-paper}
CKPT_ROOT=${CKPT_ROOT:-/remote-home/share/yichengfu/checkpoints}
CK="$CKPT_ROOT/spreadsheet-rl/$EXP"
LOG_DIR="$REPO/logs/debug"
ELOG="$LOG_DIR/speed_experiments.log"
RESULT="$LOG_DIR/speed_experiments_result.txt"
RAY_BIN=/remote-home/yichengfu/anaconda3/envs/spread/bin/ray
BASE="actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"
mkdir -p "$LOG_DIR"
log(){ echo "[$(date '+%F %T')] $*" >> "$ELOG"; }

# 注意：fd 7 会被 setsid 子进程继承导致锁永不释放（旧版教训），
# 因此所有后台启动处必须 7>&- 切断继承；锁文件名带 v2 避开旧继承者持有的锁。
exec 7>"$LOG_DIR/speed_experiments_v2.lock"
flock -n 7 || { echo "已有 speed_experiments 在运行"; exit 1; }

ckpt_ready(){
  local d=$1 r f
  [ -f "$d/data.pt" ] || return 1
  [ -n "$(find "$d" -maxdepth 0 -mmin -2 2>/dev/null)" ] && return 1
  for r in 0 1 2 3; do
    f="$d/actor/model_world_size_4_rank_$r.pt"
    [ -f "$f" ] || return 1
    [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -gt 4000000000 ] || return 1
  done
  return 0
}

wait_gpu_free(){
  local n=0 used=0
  while [ $n -lt 20 ]; do
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F', *' '$1>=4{s+=$2}END{print s+0}')
    [ "$used" -lt 4000 ] && return 0
    sleep 15; n=$((n+1))
  done
  log "警告：等待 5 分钟后 GPU 4-7 显存仍未释放（合计 ${used}MiB），继续执行"
}

cleanup(){
  pkill -TERM -f "deploy/auto_eval_every4.sh" 2>/dev/null
  pkill -TERM -f "deploy/run_paper.sh" 2>/dev/null
  pkill -TERM -f "verl.trainer.main_ppo" 2>/dev/null
  sleep 20
  pkill -KILL -f "deploy/run_paper.sh" 2>/dev/null
  pkill -KILL -f "verl.trainer.main_ppo" 2>/dev/null
  pkill -KILL -f "vLLMHttpServer" 2>/dev/null
  [ -x "$RAY_BIN" ] && "$RAY_BIN" stop --force >/dev/null 2>&1
  sleep 15
  wait_gpu_free
}

# 1) 等 step 14 完整落盘
log "等待 global_step_14 落盘"
while ! ckpt_ready "$CK/global_step_14"; do
  if ! pgrep -f "verl.trainer.main_ppo" >/dev/null 2>&1; then
    log "训练进程已退出且 step 14 未落盘，中止实验"
    exit 1
  fi
  sleep 60
done
log "step 14 已落盘，暂停训练与编排，开始单变量实验"
cleanup

run_one(){
  local name=$1 extra=$2 from=$3 to=$4
  local lg="$LOG_DIR/exp_${name}_step${to}_$(date +%Y%m%d_%H%M%S).outer.log"
  local memf="$LOG_DIR/exp_${name}_step${to}_mem.txt"
  log "实验 $name 开始：global_step_$from -> $to，参数 $extra"
  ( while true; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F', *' '$1>=4{print $1,$2}'; sleep 30; done > "$memf" 2>/dev/null & echo $! > "$memf.pid" ) 7>&-
  ( cd "$REPO" && RESUME_DIR="$CK/global_step_$from" TOTAL_STEPS=$to SAVE_FREQ=1 \
      SPREADSHEET_RL_REWARD_MAX_CONCURRENT=2 SHEET_ARENA_RECALC_MAX_CONCURRENT=2 \
      ACTOR_MAX_TOKEN_LEN=29696 \
      setsid nohup bash deploy/run_paper.sh $BASE $extra > "$lg" 2>&1 < /dev/null 7>&- & )
  echo "$lg" > /tmp/last_run_log.txt

  # 启动宽限：run_paper -> run_grpo -> qwen3-4b -> python 链路需数十秒
  sleep 180
  local wait_min=3 miss=0
  while true; do
    if ckpt_ready "$CK/global_step_$to"; then break; fi
    if ! pgrep -f "verl.trainer.main_ppo" >/dev/null 2>&1; then
      miss=$((miss+1))
      if [ $miss -ge 3 ]; then log "实验 $name 训练进程连续 3 次检测不到，判定退出"; break; fi
    else
      miss=0
    fi
    wait_min=$((wait_min+1))
    if [ "$wait_min" -gt 300 ]; then log "实验 $name 超过 300 分钟未完成，强制结束"; break; fi
    sleep 60
  done
  kill "$(cat "$memf.pid" 2>/dev/null)" 2>/dev/null

  local upd gen step_t peak vllm oom comm reshard_cfg
  upd=$(grep -aoE "timing_s/update_actor:[0-9.]+" "$lg" | tail -1 | cut -d: -f2)
  gen=$(grep -aoE "timing_s/gen:[0-9.]+" "$lg" | tail -1 | cut -d: -f2)
  step_t=$(grep -aoE "timing_s/step:[0-9.]+" "$lg" | tail -1 | cut -d: -f2)
  # 每张卡各自的峰值（memf 每行格式: "gpu_index mem_mib"）
  peak=$(awk '{if($2>m[$1])m[$1]=$2}END{for(i=4;i<=7;i++)printf "gpu%d:%d ",i,m[i]}' "$memf" 2>/dev/null)
  # vLLM 唤醒/生成判定：出现引擎死亡或 ERROR 判 FAIL；正常接收生成请求判 OK
  vllm=NA
  if grep -qaE "EngineCore.*(died|failed)|vLLM.*ERROR" "$lg" 2>/dev/null; then vllm=FAIL
  elif grep -qa "override_generation_config" "$lg" 2>/dev/null; then vllm=OK; fi
  oom=$(grep -qaE "CUDA out of memory|OutOfMemoryError" "$lg" 2>/dev/null && echo YES || echo NO)
  comm=$(grep -qaE "NCCL error|Watchdog caught collective|collective operation timed out|RPC timeout" "$lg" 2>/dev/null && echo YES || echo NO)
  # FSDP2 配置生效验证：从 config dump 提取实际值（E2 时应能看到 False）
  reshard_cfg=$(grep -aoE "'reshard_after_forward': (True|False)" "$lg" 2>/dev/null | sort -u | awk -F': ' '{print $2}' | tr '\n' '/' | sed 's:/$::')
  echo "$name step$from->$to update_actor=${upd:-NA}s gen=${gen:-NA}s step=${step_t:-NA}s peak[${peak}] vllm=$vllm oom=$oom comm=$comm reshard_cfg=${reshard_cfg:-NA} log=$lg" >> "$RESULT"
  log "实验 $name 结束：update_actor=${upd:-NA}s gen=${gen:-NA}s step=${step_t:-NA}s 各卡峰值=[${peak}] vllm=$vllm oom=$oom comm=$comm reshard_cfg=${reshard_cfg:-NA}"
  cleanup
}

# 串联执行：实验成功（checkpoint 完整落盘）才推进起点，失败则下一实验重跑同一步
cur=14
run_one "balance_batch" "trainer.balance_batch=True" $cur $((cur+1))
ckpt_ready "$CK/global_step_$((cur+1))" && cur=$((cur+1))
run_one "reshard_off" "actor_rollout_ref.actor.fsdp_config.reshard_after_forward=False" $cur $((cur+1))
ckpt_ready "$CK/global_step_$((cur+1))" && cur=$((cur+1))
run_one "no_grad_ckpt" "actor_rollout_ref.model.enable_gradient_checkpointing=False" $cur $((cur+1))
ckpt_ready "$CK/global_step_$((cur+1))" && cur=$((cur+1))
log "三组实验完成，权重推进到 global_step_$cur"

log "三组实验完成，恢复基线 60 步训练与每 4 步评估编排"
latest=$(ls -d "$CK"/global_step_* | sed 's/.*global_step_//' | sort -n | tail -1)
LG="$LOG_DIR/paper_60step_resume_$(date +%Y%m%d_%H%M%S).outer.log"
( cd "$REPO" && RESUME_DIR="$CK/global_step_$latest" TOTAL_STEPS=60 SAVE_FREQ=1 \
    SPREADSHEET_RL_REWARD_MAX_CONCURRENT=2 SHEET_ARENA_RECALC_MAX_CONCURRENT=2 \
    ACTOR_MAX_TOKEN_LEN=29696 \
    setsid nohup bash deploy/run_paper.sh $BASE > "$LG" 2>&1 < /dev/null 7>&- & )
echo "$LG" > /tmp/last_run_log.txt
log "已从 global_step_$latest 恢复基线训练，日志 $LG"
sleep 120
( cd "$REPO" && TOTAL_STEPS=60 SAVE_FREQ=1 PAPER_EXTRA_ARGS="$BASE" \
    REWARD_CONC=2 RECALC_CONC=2 EVAL_REWARD_CONC=2 ACTOR_MAX_TOKEN_LEN=29696 \
    setsid nohup bash deploy/auto_eval_every4.sh >/dev/null 2>&1 < /dev/null 7>&- & )
log "编排已恢复，实验流程结束"
