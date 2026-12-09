#!/usr/bin/env python3
"""把 verl Hermes 格式的 rollout 转成 context_processor（ExpeL 兼容）需要的 rollouts.json。

context_processor.processor 的 steps() 只认 SWE-agent 的 `## [n] ASSISTANT / Action:` 日志，
且 signature() 面向代码动作（python/openpyxl/pandas）。为不改动其源码，这里把每个动作
压成无空格的 `tool(key=value,...)` 形式，使 signature 的 head 与调用名能区分不同工具与参数。

用法：
  python3 rollout_compress/expel_adapter.py --step 4 --out rollout_compress/out/expel/rollouts_step4.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

TURN = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>\s*(?:user\s*)?<tool_response>\s*(.*?)\s*</tool_response>",
    re.S,
)


def compact_args(obj, limit=120):
    if isinstance(obj, dict):
        return ",".join(f"{k}={compact_args(v, limit)}" for k, v in obj.items())
    if isinstance(obj, list):
        return "[" + ",".join(compact_args(v, limit) for v in obj[:5]) + ("…" if len(obj) > 5 else "") + "]"
    s = str(obj).replace("\n", " ").replace(" ", "")
    return s if len(s) <= limit else s[:limit] + "…"


def action_text(call: dict) -> str:
    name = str(call.get("name", "unknown"))
    args = call.get("arguments", {})
    body = compact_args(args) if isinstance(args, dict) else compact_args(args)
    return f"{name}({body})"


def convert(jsonl_path: Path):
    groups = defaultdict(list)
    for idx, line in enumerate(jsonl_path.open()):
        d = json.loads(line)
        steps = []
        for m in TURN.finditer(d["output"]):
            try:
                call = json.loads(m.group(1))
            except Exception:
                break
            steps.append({"action": action_text(call), "observation": m.group(2)})
        groups[str(d.get("gts", idx))].append({
            "uid": f"{jsonl_path.stem}-{idx:04d}",
            "task_id": str(d.get("gts", idx)),
            "passed": bool((d.get("score") or 0) >= 1.0),
            "score": d.get("score"),
            "steps": steps,
        })
    return {"rollouts": [r for rows in groups.values() for r in rows]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-dir", default="/remote-home/yichengfu/larl/Spreadsheet-RL-master/rollout_data/spreadsheet-rl/fullparam-4b-32x16-paper")
    ap.add_argument("--steps", default="4,12,20")
    ap.add_argument("--out-dir", default="/remote-home/yichengfu/larl/rollout_compress/out/expel")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for step in [s.strip() for s in args.steps.split(",") if s.strip()]:
        data = convert(Path(args.rollout_dir) / f"{step}.jsonl")
        p = out / f"rollouts_step{step}.json"
        p.write_text(json.dumps(data, ensure_ascii=False))
        raw = sum(len(s["action"]) + len(s["observation"]) for r in data["rollouts"] for s in r["steps"])
        print(f"step{step}: rollouts={len(data['rollouts'])} steps={sum(len(r['steps']) for r in data['rollouts'])} raw_chars={raw} -> {p}")


if __name__ == "__main__":
    main()
