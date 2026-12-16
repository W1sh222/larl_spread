from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ACTION_RE = re.compile(r"(?m)^Action:\s*\n\s*(?=\{)")
HEAD_RE = re.compile(r"^## \[\d+\] (SYSTEM|USER|ASSISTANT)\s*$", re.M)


def signature(action: str) -> str:
    body = action.lower()
    tools = [name for name in ("openpyxl", "pandas", "load_workbook", "read_excel", "to_excel", "save", "python") if name in body]
    calls = re.findall(r"\b([a-z_][a-z_0-9]*)\s*\(", body)
    head = body.strip().split(None, 1)[0] if body.strip() else ""
    return head + "::" + "|".join(dict.fromkeys(tools)) + "::" + "|".join(dict.fromkeys(calls[:12]))


def steps(item: dict) -> list[dict]:
    if isinstance(item.get("steps"), list):
        return [{"action": str(s.get("action", s.get("command", ""))), "observation": str(s.get("observation", s.get("result", "")))} for s in item["steps"] if isinstance(s, dict) and s.get("action", s.get("command", ""))]
    raw = str(item.get("log", item.get("trajectory", item.get("text", ""))))
    heads = list(HEAD_RE.finditer(raw))
    out = []
    for i, head in enumerate(heads):
        body = raw[head.end():heads[i + 1].start() if i + 1 < len(heads) else len(raw)]
        match = ACTION_RE.search(body)
        if not match:
            continue
        try:
            obj = json.JSONDecoder().raw_decode(body[match.end():])[0]
            action = str(obj.get("arguments", {}).get("command", ""))
        except Exception:
            action = ""
        if action:
            out.append({"action": action, "observation": ""})
    return out


def load_rollouts(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("rollouts", data.get("results", [])) if isinstance(data, dict) else data


def build_forks(items: list[dict], threshold: float = 0.85, *, include_uids: bool = False):
    groups, traces, labels = defaultdict(list), {}, {}
    for i, item in enumerate(items):
        uid = str(item.get("uid", item.get("id", i)))
        task = str(item.get("task_id", item.get("task", uid)))
        traces[uid] = steps(item)
        labels[uid] = bool(item.get("passed", item.get("success", item.get("reward", 0) > 0)))
        groups[task].append(uid)
    forks = []
    for task, uids in groups.items():
        root = {"children": [], "visits": uids[:], "depth": 0}
        for uid in uids:
            node = root
            for step in traces[uid]:
                sig = signature(step["action"])
                child = next((c for c in node["children"] if SequenceMatcher(None, c["signature"], sig).ratio() >= threshold), None)
                if child is None:
                    child = {"signature": sig, "children": [], "visits": [], "depth": node["depth"] + 1}
                    node["children"].append(child)
                child["visits"].append(uid)
                node = child

        def walk(node, prefix):
            if len(node["children"]) > 1:
                stats = []
                for child in node["children"]:
                    ys = [labels[u] for u in child["visits"]]
                    stats.append((sum(ys) / len(ys) if ys else 0.0, len(ys), child))
                for a in range(len(stats)):
                    for b in range(a + 1, len(stats)):
                        pa, na, ca = stats[a]
                        pb, nb, cb = stats[b]
                        gap = abs(pa - pb)
                        if gap < 0.2:
                            continue
                        score = gap * math.log1p(min(na, nb)) * (1 + 0.05 * node["depth"])
                        forks.append({"task_id": task, "depth": node["depth"], "score": score, "success_rate_a": pa, "success_rate_b": pb, "support_a": na, "support_b": nb, "prefix": prefix[-4:], "branch_a": ca["signature"], "branch_b": cb["signature"], "preferred_branch": "a" if pa >= pb else "b"})
                        if include_uids:
                            forks[-1].update(uids_a=list(ca["visits"]), uids_b=list(cb["visits"]))
            for child in node["children"]:
                walk(child, prefix + [child["signature"]])
        walk(root, [])
    return sorted(forks, key=lambda x: x["score"], reverse=True), traces


def select_context(items: list[dict], budget: int, threshold: float) -> dict:
    forks, traces = build_forks(items, threshold)
    selected = forks[:budget]
    total = sum(len(value) for value in traces.values())
    return {"schema_version": 1, "method": "fork-aware-context-processor", "rollouts": len(items), "raw_steps": total, "selected_forks": len(selected), "compression_ratio": len(selected) / max(1, total), "forks": forks, "evidence": selected}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rollouts")
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()
    output = select_context(load_rollouts(args.rollouts), args.budget, args.threshold)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("rollouts", "raw_steps", "selected_forks", "compression_ratio")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
