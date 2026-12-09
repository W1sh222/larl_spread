#!/usr/bin/env python3
"""Rollout 轨迹压缩：按"关键分叉 + 分叉前 3 步"保留，其余轮次抽句/截断。

输入：verl 导出的 rollout_data/<project>/<exp>/<step>.jsonl
      每行字段：input, output, gts, score, step, acc
      output 形如：
        <assistant 推理>
        <tool_call>{"name":..., "arguments":{...}}</tool_call>user
        <tool_response>{...}</tool_response>
        ...
        <最终收尾消息>

输出：
  <out>/compressed_step<N>.jsonl  每行 {id, step, score, gts, orig_len, comp_len, ratio,
                                        branches, kept_steps, compressed}
  <out>/samples_step<N>.txt       若干条人类可读样例（1 条满分 + 1 条零分）
  <out>/stats.json                每步统计与压缩比例分布

设计要点（可调）：
  1. 分叉（branch）判定，任一命中即为分叉：
     - 该轮 tool_response 失败（status!=success / 含 error / 超时 / 异常）
     - 工具族切换（读 -> 写 -> 校验 -> 再写 视为新分叉）
     - 与上一条失败调用同名同参（重试循环）
     - 推理开头出现换方案信号（instead / try another / didn't work / actually ...）
  2. 分叉轮与"分叉前 3 轮"整轮保留（工具调用与观测完整，推理只做轻压缩）。
  3. 其余轮次压缩：推理按句子打分抽句；调用参数超长截断；观测只保留状态/坐标/前若干单元格并给出省略计数。
  4. 通过强度参数二分搜索，使压缩后长度落在原长的 [50%, 60%]。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

TURN_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>\s*(?:user\s*)?<tool_response>\s*(.*?)\s*</tool_response>",
    re.S,
)

CELL_RE = re.compile(r"\b[A-Z]{1,2}\d{1,4}\b")
FUNC_RE = re.compile(r"=\s*[A-Z][A-Z0-9.]*\s*\(")
DECISION_WORDS = (
    "need to", "should", "will ", "let me", "try ", "use ", "instead", "error",
    "wrong", "correct", "because", "since", "however", "but ", "so ",
)
BRANCH_MARKERS = (
    "instead", "alternatively", "that didn't work", "didn't work", "doesn't work",
    "let me try", "try another", "try a different", "different approach",
    "i was wrong", "mistake", "actually", "wait,",
)
READ_PREFIX = ("inspect", "read", "get_", "list", "show", "view", "open_")
WRITE_PREFIX = ("formula", "write", "set", "edit", "fill", "apply", "insert", "delete", "format", "paste")
VERIFY_PREFIX = ("recalc", "verify", "check", "valid")


def tool_family(name: str) -> str:
    n = (name or "").lower()
    if n.startswith(READ_PREFIX):
        return "read"
    if n.startswith(WRITE_PREFIX):
        return "write"
    if n.startswith(VERIFY_PREFIX):
        return "verify"
    return "other"


def try_json(s: str):
    try:
        return json.loads(s)
    except Exception:
        return None


def resp_failed(raw: str) -> bool:
    obj = try_json(raw)
    if isinstance(obj, dict):
        if str(obj.get("status", "")).lower() not in ("success", "ok", ""):
            return True
        if obj.get("error"):
            return True
    low = raw.lower()
    return any(k in low for k in ('"error"', "traceback", "timed out", "exception", "failed", "com_error"))


def parse_steps(output: str):
    steps, pos = [], 0
    for m in TURN_RE.finditer(output):
        reasoning = output[pos:m.start()]
        reasoning = re.sub(r"</?think>", "", reasoning).strip()
        call_obj = try_json(m.group(1)) or {"raw": m.group(1)}
        steps.append({
            "reasoning": reasoning,
            "call": call_obj,
            "call_raw": m.group(1),
            "resp_raw": m.group(2),
            "resp_obj": try_json(m.group(2)),
        })
        pos = m.end()
    tail = re.sub(r"</?think>", "", output[pos:]).strip()
    return steps, tail


def detect_branches(steps) -> list[int]:
    branches: list[int] = []
    prev_family = None
    failed_sigs: set[str] = set()
    for i, st in enumerate(steps):
        is_branch = False
        name = str(st["call"].get("name", ""))
        fam = tool_family(name)
        failed = resp_failed(st["resp_raw"])
        sig = json.dumps([name, st["call"].get("arguments")], sort_keys=True, ensure_ascii=False)

        if i > 0:
            if failed:
                is_branch = True
            if prev_family is not None and fam != prev_family:
                is_branch = True
            if sig in failed_sigs and failed:
                is_branch = True
            head = st["reasoning"][:400].lower()
            if any(mk in head for mk in BRANCH_MARKERS):
                is_branch = True
        if failed:
            failed_sigs.add(sig)
        if is_branch:
            branches.append(i)
        prev_family = fam
    return branches


def _score_sentence(s: str) -> float:
    s_low = s.lower()
    sc = 0.0
    if CELL_RE.search(s):
        sc += 3
    if FUNC_RE.search(s) or "=" in s:
        sc += 3
    if any(w in s_low for w in DECISION_WORDS):
        sc += 2
    if len(s) < 15:
        sc -= 2
    if s_low.strip().startswith(("wait", "hmm", "okay", "ok,")):
        sc -= 0.5
    return sc


def reasoning_split(text: str, keep_ratio: float, cap: int | None = None):
    """返回 (保留文本, 丢弃文本)，供压缩与差异评估共用。"""
    if not text:
        return "", ""
    units = [u.strip() for u in re.split(r"\n+|(?<=[.!?])\s+", text) if u.strip()]
    if not units:
        return "", ""
    budget = max(80, int(len(text) * keep_ratio))
    if cap is not None:
        budget = min(budget, cap)
    picked, used = [], 0
    for idx in (0, len(units) - 1):
        if idx < len(units):
            picked.append(idx)
            used += len(units[idx])
    order = sorted(range(1, max(1, len(units) - 1)), key=lambda i: _score_sentence(units[i]), reverse=True)
    for idx in order:
        if used >= budget:
            break
        if idx in picked:
            continue
        picked.append(idx)
        used += len(units[idx])
    keep_set = set(picked)
    kept = "\n".join(units[i] for i in sorted(keep_set))
    if len(kept) > budget * 1.15:
        kept = kept[:budget] + " …"
    dropped = "\n".join(u for i, u in enumerate(units) if i not in keep_set)
    return kept, dropped


def compress_reasoning(text: str, keep_ratio: float, cap: int | None = None) -> str:
    return reasoning_split(text, keep_ratio, cap)[0]


def compress_args(obj, str_trunc: int):
    if isinstance(obj, dict):
        return {k: compress_args(v, str_trunc) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 5:
            head = [compress_args(v, str_trunc) for v in obj[:3]]
            return head + [f"…(+{len(obj) - 3} items)"]
        return [compress_args(v, str_trunc) for v in obj]
    if isinstance(obj, str) and len(obj) > str_trunc:
        return obj[:str_trunc] + f"…<{len(obj)} chars>"
    return obj


def compress_response(raw: str, obj, cell_keep: int, str_trunc: int) -> str:
    if not isinstance(obj, dict):
        if len(raw) <= 400:
            return raw
        return raw[:300] + f" …<{len(raw)} chars>"
    keep = {}
    for k in ("status", "error", "file", "sheet", "range", "shape", "truncated", "message", "applied", "ok"):
        if k in obj:
            keep[k] = obj[k]
    if isinstance(obj.get("cells"), list):
        cells = obj["cells"][:cell_keep]
        pack = []
        for c in cells:
            if isinstance(c, dict):
                pack.append({k2: compress_args(v2, str_trunc) for k2, v2 in c.items()
                             if k2 in ("address", "value", "formula")})
            else:
                pack.append(compress_args(c, str_trunc))
        keep["cells"] = pack + [f"…(+{len(obj['cells']) - len(cells)} cells)"]
    skip = {"cells", *keep.keys()}
    for k, v in obj.items():
        if k in skip:
            continue
        if isinstance(v, list) and len(v) > cell_keep:
            keep[k] = [compress_args(x, str_trunc) for x in v[:cell_keep]] + [f"…(+{len(v) - cell_keep})"]
        else:
            keep[k] = compress_args(v, str_trunc)
    return json.dumps(keep, ensure_ascii=False)


def compress_trajectory(output: str, level: float) -> dict:
    """level ∈ [0,1]，越大压得越狠。"""
    steps, tail = parse_steps(output)
    branches = detect_branches(steps)
    kept = set()
    for b in branches:
        for k in range(max(0, b - 3), b + 1):
            kept.add(k)

    r_ratio_lite = 1.0 - 0.35 * level
    r_ratio = 1.0 - 0.78 * level
    str_trunc = int(2000 - 1880 * level)
    cell_keep = max(2, int(40 - 38 * level))
    final_cap = int(3000 - 2400 * level)

    parts = []
    for i, st in enumerate(steps):
        name = str(st["call"].get("name", ""))
        if i in kept:
            reasoning = compress_reasoning(st["reasoning"], r_ratio_lite, cap=int(6000 - 4000 * level))
            call_txt = st["call_raw"]
            resp_txt = st["resp_raw"]
            tag = "[KEEP]"
        else:
            reasoning = compress_reasoning(st["reasoning"], r_ratio)
            call_txt = json.dumps(compress_args(st["call"], str_trunc), ensure_ascii=False)
            resp_txt = compress_response(st["resp_raw"], st["resp_obj"], cell_keep, str_trunc)
            tag = ""
        head = f"--- step {i + 1} {tag} tool={name}".rstrip()
        parts.append(f"{head}\n[推理] {reasoning}\n[调用] {call_txt}\n[观测] {resp_txt}")
    if tail:
        if len(tail) > final_cap:
            tail = tail[: int(final_cap * 0.65)] + " … " + tail[-int(final_cap * 0.35):]
        parts.append(f"--- final\n{tail}")
    return {
        "compressed": "\n\n".join(parts),
        "branches": branches,
        "kept_steps": sorted(kept),
        "n_steps": len(steps),
    }


def removed_digest(output: str, level: float, per_step_chars: int = 500) -> str:
    """返回「被压缩掉的内容」摘要，用于人工/模型评估信息损失，而非重读全文。"""
    steps, tail = parse_steps(output)
    branches = detect_branches(steps)
    kept = set()
    for b in branches:
        for k in range(max(0, b - 3), b + 1):
            kept.add(k)
    parts = []
    for i, st in enumerate(steps):
        if i in kept:
            ratio, cap = 1.0 - 0.35 * level, int(6000 - 4000 * level)
        else:
            ratio, cap = 1.0 - 0.78 * level, None
        _, dropped = reasoning_split(st["reasoning"], ratio, cap)
        obj = st["resp_obj"]
        extra = []
        if isinstance(obj, dict) and isinstance(obj.get("cells"), list):
            ck = max(2, int(40 - 38 * level))
            rest = obj["cells"][ck:]
            if rest:
                extra.append(f"cells 省略 {len(rest)} 条，例："
                             + json.dumps(rest[:2], ensure_ascii=False)[:300])
        elif isinstance(st["resp_raw"], str) and len(st["resp_raw"]) > 400:
            extra.append(f"观测被截断，原长 {len(st['resp_raw'])} 字")
        if not dropped and not extra:
            continue
        seg = f"[step {i + 1} 丢弃推理 {len(dropped)} 字] " + dropped[:per_step_chars].replace("\n", " ")
        if extra:
            seg += " | " + " ; ".join(extra)
        parts.append(seg)
    if tail and len(tail) > 1000:
        parts.append(f"[final 被截断] 原长 {len(tail)} 字")
    return "\n".join(parts)[:6000]


def compress_with_target(output: str, low: float, high: float, iterations: int = 8) -> dict:
    orig_len = max(1, len(output))
    best = None
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        level = (lo + hi) / 2
        res = compress_trajectory(output, level)
        ratio = len(res["compressed"]) / orig_len
        res.update({"ratio": ratio, "level": level, "orig_len": orig_len})
        if ratio > high:
            lo = level
        elif ratio < low:
            hi = level
        else:
            return res
        if best is None or abs(ratio - (low + high) / 2) < abs(best["ratio"] - (low + high) / 2):
            best = res
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-dir", default="/remote-home/yichengfu/larl/Spreadsheet-RL-master/rollout_data/spreadsheet-rl/fullparam-4b-32x16-paper")
    ap.add_argument("--steps", default="4,12,20")
    ap.add_argument("--out-dir", default="/remote-home/yichengfu/larl/rollout_compress/out")
    ap.add_argument("--target-low", type=float, default=0.50)
    ap.add_argument("--target-high", type=float, default=0.60)
    ap.add_argument("--limit", type=int, default=0, help="每步最多处理多少条（0=全部）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    for step in [s.strip() for s in args.steps.split(",") if s.strip()]:
        src = Path(args.rollout_dir) / f"{step}.jsonl"
        if not src.exists():
            print(f"[skip] 缺少 {src}")
            continue
        dst = out_dir / f"compressed_step{step}.jsonl"
        ratios, branch_counts, n = [], [], 0
        samples = {"pos": None, "neg": None}
        with src.open() as f, dst.open("w") as g:
            for idx, line in enumerate(f):
                if args.limit and n >= args.limit:
                    break
                d = json.loads(line)
                res = compress_with_target(d["output"], args.target_low, args.target_high)
                rec = {
                    "id": f"step{step}-{idx:04d}",
                    "step": int(step),
                    "score": d.get("score"),
                    "acc": d.get("acc"),
                    "gts": d.get("gts"),
                    "orig_len": res["orig_len"],
                    "comp_len": len(res["compressed"]),
                    "ratio": round(res["ratio"], 4),
                    "level": round(res["level"], 4),
                    "n_steps": res["n_steps"],
                    "branches": res["branches"],
                    "kept_steps": res["kept_steps"],
                    "compressed": res["compressed"],
                }
                g.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ratios.append(res["ratio"])
                branch_counts.append(len(res["branches"]))
                n += 1
                key = "pos" if (d.get("score") or 0) >= 1.0 else "neg"
                if samples[key] is None:
                    samples[key] = rec
        ratios_sorted = sorted(ratios)
        stats[step] = {
            "n": n,
            "ratio_mean": round(sum(ratios) / len(ratios), 4) if ratios else None,
            "ratio_p10": round(ratios_sorted[max(0, int(0.1 * len(ratios_sorted)) - 1)], 4) if ratios else None,
            "ratio_p90": round(ratios_sorted[min(len(ratios_sorted) - 1, int(0.9 * len(ratios_sorted)))], 4) if ratios else None,
            "branch_mean": round(sum(branch_counts) / len(branch_counts), 2) if branch_counts else None,
            "in_target": sum(1 for r in ratios if args.target_low - 0.02 <= r <= args.target_high + 0.02),
        }
        with (out_dir / f"samples_step{step}.txt").open("w") as sf:
            for k, rec in samples.items():
                if not rec:
                    continue
                sf.write(f"===== {k} id={rec['id']} score={rec['score']} ratio={rec['ratio']} "
                         f"branches={rec['branches']} =====\n{rec['compressed']}\n\n")
        print(f"[step {step}] n={n} mean_ratio={stats[step]['ratio_mean']} "
              f"p10={stats[step]['ratio_p10']} p90={stats[step]['ratio_p90']} "
              f"branch_mean={stats[step]['branch_mean']}")

    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
