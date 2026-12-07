"""ExpeL-compatible experience generation with an optional fork-aware reducer."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .processor import build_forks, load_rollouts, steps


def _full(items):
    return {
        "schema_version": 1,
        "method": "expel-full-rollout",
        "mode": "full",
        "experiences": [
            {"uid": str(item.get("uid", item.get("id", i))), "task_id": str(item.get("task_id", item.get("task", ""))), "passed": bool(item.get("passed", item.get("success", False))), "steps": steps(item)}
            for i, item in enumerate(items)
        ],
    }


def _fork_aware(items, budget, threshold):
    forks, _ = build_forks(items, threshold)
    selected = forks[:budget]
    by_task = {}
    for i, item in enumerate(items):
        task = str(item.get("task_id", item.get("task", item.get("uid", item.get("id", i)))))
        by_task.setdefault(task, []).append(item)
    evidence = []
    for fork in selected:
        task_items = by_task.get(fork["task_id"], [])
        representative = task_items[0] if task_items else {}
        trace = steps(representative)
        depth = int(fork["depth"])
        plan = trace[: min(2, len(trace))]
        local = trace[max(0, depth - 2): depth + 2]
        evidence.append({
            "task_id": fork["task_id"],
            "depth": depth,
            "score": fork["score"],
            "plan_context": plan,
            "fork_context": local,
            "preferred_branch": fork["preferred_branch"],
            "branch_a": fork["branch_a"],
            "branch_b": fork["branch_b"],
            "success_rate_a": fork["success_rate_a"],
            "success_rate_b": fork["success_rate_b"],
        })
    return {"schema_version": 1, "method": "expel-fork-aware", "mode": "fork-aware", "budget": budget, "threshold": threshold, "evidence": evidence, "forks": forks}


def main():
    parser = argparse.ArgumentParser(description="Generate ExpeL experience input from rollout groups.")
    parser.add_argument("rollouts")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fork-aware", action="store_true", default=os.getenv("EXPEL_FORK_AWARE", "0") == "1")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()
    items = load_rollouts(args.rollouts)
    output = _fork_aware(items, args.budget, args.threshold) if args.fork_aware else _full(items)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"mode": output["mode"], "count": len(output.get("evidence", output.get("experiences", [])))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
