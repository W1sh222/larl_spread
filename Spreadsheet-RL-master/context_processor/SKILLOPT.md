# Spreadsheet-RL 的 SkillOpt slow update

实现依据是 [SkillOpt 论文](https://arxiv.org/html/2605.23904v1) 的 Epoch-Wise
Slow/Meta Update、算法 1 和附录 C.2.7–C.2.8。运行接口参照
[官方实现的训练流程](https://github.com/microsoft/SkillOpt/blob/main/docs/guide/training-loop.md)。
这个入口实现独立的 epoch 边界流程。已有快速更新和 GRPO 入口仍负责生成普通 skill。

## 用现有 32×16 轨迹生成初始候选

在服务器的 `Spreadsheet-RL-master` 根目录运行，以下以已有 b1 批次为例。
原有驱动在写出 `skill_b1.md` 后用它运行 `rollouts_b1.jsonl`。

```bash
conda activate spread
SRC=../rollout_compress/out/skillopt_live
RUN=../rollout_compress/out/skillopt_paper
python -m context_processor.skillopt_slow propose \
  --recorded "$SRC/rollouts_b1.jsonl" --current-skill "$SRC/skill_b1.md" \
  --audit-only --out "$RUN/audit_b1"

# 在已有可访问学校模型 API 的环境中设置 MODELS_API_KEY
python -m context_processor.skillopt_slow propose \
  --recorded "$SRC/rollouts_b1.jsonl" --current-skill "$SRC/skill_b1.md" \
  --out "$RUN/bootstrap_b1"
```

每组 16 条有效轨迹全部进入反思，较长的输入分块，之后按任务和结果类别合并。
单条轨迹超过 `--chunk-chars` 时按动作分组切分成多片（每片重复轨迹头并标注 `part=i/n`），
不会因证据过长中止；只有单个动作自身超限时才截断该动作的观测并标注截断长度。
优化器输出不是严格 JSON 时会重试 3 次，并从解释文字或代码围栏中提取第一个完整 JSON 对象；
字段超长按上限截断而不是报错。
默认使用完整的 **已保存** 轨迹，旧文件的工具观察曾被截到 1200 字符，当时也没有单独存 plan。
新采集会保留首轮 plan（API 返回时）和完整工具观察。`--evidence fork` 是压缩对照，
保留匹配分支的原始动作、观察及最多前三个动作，找不到关键分叉时回退到完整轨迹。
该开关没有固定压缩率。旧 b0 有重复 UID 和崩溃记录，只有显式指定
`--latest-wins --allow-invalid` 才允许用于初始反思，且无效项从证据中排除。

## 跨 epoch 慢更新

从 epoch 2 起，提供前后两个 epoch 末的**不同** skill 文件。默认按固定种子从训练集
抽取 20 个任务，在同一个 Qwen API 模型上分别执行两版 skill，每题每版 16 次。
`--task-source` 可以把抽样限制到现有 32 题。以下路径为示例，替换为实际 epoch 快照。

```bash
python -m context_processor.skillopt_slow collect-pair \
  --previous-skill epoch1_skill.md --current-skill epoch2_skill.md \
  --task-source "$SRC/rollouts_b1.jsonl" --out "$RUN/paired_e2"

python -m context_processor.skillopt_slow propose \
  --pair "$RUN/paired_e2" --current-skill epoch2_skill.md \
  --out "$RUN/slow_e2"
```

论文按成败对单个任务分四类。本实现用反复采样的成功率方向判定改善和退化，
两边全失败或全成功分别判为持续失败或稳定成功，混合且同分单列。
优化器只重写 `SLOW_UPDATE_START/END` 保护区，`meta_skill.md` 单独存放，
后续用 `--meta-skill` 将它传给优化器。线上 agent 只加载通过门控的 skill 文件。
采样用 temperature 0.6，两个条件使用独立模型采样，不把 rollout 下标视为公共随机种子。

## 独立选择集门控

对同一份不参与反思的 selection parquet，实际执行两版 skill 并送 Excel 奖励服务判分。
默认按 `--gate-seed 42` 从 selection 集抽 **50 条**（`--gate-samples`，0=全量）真跑，
抽中的任务 id 与两个 seed 一起写进 `gate.json`，便于复现。
仅当候选多通过至少一题时接收，同分回滚。未判定、缺任务或重复任务都会中止。
测试集另留，不作为 selection parquet。正式数据使用不同题目并保留完整任务文件。

```bash
python -m context_processor.skillopt_slow gate \
  --proposal "$RUN/slow_e2" --selection-set /path/to/selection.parquet \
  --out "$RUN/gate_e2"
```

初始候选同样可用 gate，把 `--proposal` 换为 `"$RUN/bootstrap_b1"`。
部署和下一轮输入从门控目录取 `best_skill.md`。可用原来的 Qwen API 或
现有的 `../rollout_compress/live_eval.py --skill "$RUN/gate_e2/best_skill.md"` 评测。
真实运行需要现有模型 API、Excel 奖励服务和 Windows 目录同步环境。生成及验证目录每次
使用新路径，避免复用其他 skill 的 rollout 或判分缓存。不要在运行中的 Excel 服务上
并行同步另一套同名评测目录。
