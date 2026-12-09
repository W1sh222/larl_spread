#!/usr/bin/env python3
"""对压缩后的轨迹打分：估计「Qwen3-4B 从压缩文本能学到原轨迹的百分之多少」。

三种后端：
  --backend prepare  生成待评样本包（压缩文本 + 原轨迹）到 packets/
  --backend codex    逐条调用 codex CLI（默认 `codex exec --model <model>`）打分
  --backend file     读取人工/外部模型产出的 scores.json 并汇总出报告

评分口径固定为 5 个维度加权（见 RUBRIC），并要求返回可解析的 JSON。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shlex
import subprocess
import sys
from pathlib import Path

RUBRIC = """你是 RL 训练数据质量评估员。给定同一条 spreadsheet agent 轨迹的「原版」「压缩版」以及「被删内容摘要」，
请估计：如果用压缩版替代原版去训练 Qwen3-4B-Thinking 做 GRPO，模型能学到的信息相当于原版的百分之多少。

最终保留率 = 65% × 关键信息保留 + 35% × 过程 token 保留（过程 token 保留 = 压缩后长度 / 原长，由输入给出，不用你估）。

关键信息保留含 5 个维度（各 0-100）：
1. task（权重 15）：任务描述、工作表结构、目标区域、约束是否完整。
2. actions（权重 30）：决定性工具调用的名称、参数、顺序。少一个关键调用或参数写错，直接大幅扣分。
3. observations（权重 20）：工具返回的观测（状态、单元格值、公式结果、错误信息）。模型靠 action→observation 学因果，观测缺失即丢失学习信号。
4. branches（权重 20）：错误、失败重试、换方案等关键分叉及其前因。只保留结论而丢掉失败过程要扣分；若原轨迹本身没有分叉，该维度取其余四项均值（中性）。
5. final（权重 15）：最终改动/最终答案与收尾说明是否保留。

锚点：
100 = 该维度与原轨迹等价；
80 = 决定性信息全在，只少了冗余复述；
60 = 动作齐全但部分观测或推理依据被删；
40 = 只剩任务与最终结论；
20 = 只有任务描述。

要求：
- 只看「压缩版能否支撑同等学习」，不要因为更短就加分或减分。
- 若压缩版保留了失败观测和后续修正，branches 可给高分；若失败过程被整段删除，不给高分。
- 只输出一个 JSON 对象，不要多余文字：
{"task": <0-100>, "actions": <0-100>, "observations": <0-100>, "branches": <0-100>, "final": <0-100>, "reason": "<不超过 60 字>"}
"""

WEIGHTS = {"task": 0.15, "actions": 0.30, "observations": 0.20, "branches": 0.20, "final": 0.15}


def final_retention(dims: dict, ratio: float) -> float:
    info = sum(dims[k] * w for k, w in WEIGHTS.items())
    return round(0.65 * info + 0.35 * ratio * 100, 1)


def build_prompt(original: str, compressed: str, removed: str, score: float, ratio: float) -> str:
    return (
        RUBRIC + f"\n\n[原轨迹得分] {score}\n[压缩比] {ratio:.3f}（过程 token 保留 {ratio*100:.0f}%）\n"
        f"\n===== 原版 =====\n{original}\n\n===== 压缩版 =====\n{compressed}\n"
        f"\n===== 被删内容摘要 =====\n{removed}\n"
    )


def pick_samples(compressed_file: Path, k: int, seed: int, max_orig_len: int):
    rows = [json.loads(l) for l in compressed_file.open()]
    rng = random.Random(seed)
    pos = [r for r in rows if (r.get("score") or 0) >= 1.0 and r["orig_len"] <= max_orig_len]
    neg = [r for r in rows if (r.get("score") or 0) < 1.0 and r["orig_len"] <= max_orig_len]
    if not pos:
        pos = [r for r in rows if (r.get("score") or 0) >= 1.0]
    if not neg:
        neg = [r for r in rows if (r.get("score") or 0) < 1.0]
    kp = (k + 1) // 2
    kn = k - kp
    return rng.sample(pos, min(kp, len(pos))) + rng.sample(neg, min(kn, len(neg)))


def load_original(rollout_dir: Path, step: str, idx: int) -> str:
    with (rollout_dir / f"{step}.jsonl").open() as f:
        for i, line in enumerate(f):
            if i == idx:
                return json.loads(line)["output"]
    raise IndexError(idx)


def compress_at_level(orig: str, level: float) -> str:
    sys.path.insert(0, str(Path(__file__).parent))
    from compress_rollouts import compress_trajectory

    return compress_trajectory(orig, level)["compressed"]


def cmd_prepare(args):
    out = Path(args.out_dir) / "packets"
    out.mkdir(parents=True, exist_ok=True)
    rollout_dir = Path(args.rollout_dir)
    sys.path.insert(0, str(Path(__file__).parent))
    from compress_rollouts import removed_digest

    manifest = []
    for step in args.steps:
        cf = Path(args.out_dir) / f"compressed_step{step}.jsonl"
        for rec in pick_samples(cf, args.sample_per_step, args.seed, args.max_orig_len):
            idx = int(rec["id"].split("-")[-1])
            orig = load_original(rollout_dir, step, idx)
            pkt = {
                "id": rec["id"],
                "step": int(step),
                "score": rec["score"],
                "ratio": rec["ratio"],
                "n_steps": rec["n_steps"],
                "branches": rec["branches"],
                "orig_len": len(orig),
                "original": orig,
                "compressed": rec["compressed"],
                "removed": removed_digest(orig, rec.get("level", 0.5)),
            }
            (out / f"{rec['id']}.json").write_text(json.dumps(pkt, ensure_ascii=False))
            manifest.append({"id": rec["id"], "step": int(step), "score": rec["score"]})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"已生成 {len(manifest)} 个样本包 -> {out}")


def cmd_codex(args):
    packets = sorted(Path(args.out_dir).joinpath("packets").glob("step*.json"))
    scores_path = Path(args.out_dir) / "scores.json"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    for p in packets:
        pkt = json.loads(p.read_text())
        if pkt["id"] in scores:
            continue
        prompt = build_prompt(pkt["original"], pkt["compressed"], pkt.get("removed", ""), pkt["score"], pkt["ratio"])
        cmd = args.codex_cmd.split() + (["--model", args.model] if args.model else [])
        proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True)
        m = re.search(r"\{.*\}", proc.stdout, re.S)
        if not m:
            print(f"[warn] {pkt['id']} codex 输出无法解析: {proc.stdout[-200:]}")
            continue
        obj = json.loads(m.group(0))
        rec = {k: float(obj.get(k, 0)) for k in WEIGHTS}
        rec["info"] = round(sum(rec[k] * w for k, w in WEIGHTS.items()), 1)
        rec["retention"] = final_retention(rec, pkt["ratio"])
        rec["reason"] = str(obj.get("reason", ""))[:200]
        rec.update({"id": pkt["id"], "step": pkt["step"], "score": pkt["score"], "ratio": pkt["ratio"]})
        scores[pkt["id"]] = rec
        scores_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2))
        print(f"{pkt['id']} retention={rec['retention']}")
    cmd_report(args)


def cmd_report(args):
    scores_path = Path(args.out_dir) / "scores.json"
    if not scores_path.exists():
        sys.exit("还没有 scores.json")
    scores = json.loads(scores_path.read_text())
    by_step: dict[int, list] = {}
    for v in scores.values():
        by_step.setdefault(v["step"], []).append(v)
    lines = ["# 压缩轨迹可学习信息保留率", "", "| step | 样本数 | 平均保留率 | 满分样本 | 零分样本 |", "|---|---|---|---|---|"]
    for step in sorted(by_step):
        vals = by_step[step]
        pos = [v["retention"] for v in vals if v["score"] >= 1]
        neg = [v["retention"] for v in vals if v["score"] < 1]
        mean = sum(v["retention"] for v in vals) / len(vals)
        lines.append(
            f"| {step} | {len(vals)} | {mean:.1f}% | "
            f"{(sum(pos)/len(pos) if pos else float('nan')):.1f}% | "
            f"{(sum(neg)/len(neg) if neg else float('nan')):.1f}% |"
        )
    detail = ["", "## 逐条明细", "", "| id | step | 原分 | 压缩比 | task | actions | obs | branch | final | 保留率 | 理由 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sid in sorted(scores):
        v = scores[sid]
        detail.append(
            f"| {sid} | {v['step']} | {v['score']} | {v['ratio']} | {v['task']:.0f} | {v['actions']:.0f} | "
            f"{v['observations']:.0f} | {v['branches']:.0f} | {v['final']:.0f} | {v['retention']:.1f}% | {v['reason']} |"
        )
    report = Path(args.out_dir) / "report.md"
    report.write_text("\n".join(lines + detail) + "\n")
    print("\n".join(lines))
    print(f"\n报告: {report}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["prepare", "codex", "file"], default="prepare")
    ap.add_argument("--rollout-dir", default="/remote-home/yichengfu/larl/Spreadsheet-RL-master/rollout_data/spreadsheet-rl/fullparam-4b-32x16-paper")
    ap.add_argument("--out-dir", default="/remote-home/yichengfu/larl/rollout_compress/out")
    ap.add_argument("--steps", default="4,12,20")
    ap.add_argument("--sample-per-step", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-orig-len", type=int, default=30000)
    ap.add_argument("--codex-cmd", default="codex exec")
    ap.add_argument("--model", default="gpt-5.6-luna")
    args = ap.parse_args()
    args.steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if args.backend == "prepare":
        cmd_prepare(args)
    elif args.backend == "codex":
        cmd_codex(args)
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
