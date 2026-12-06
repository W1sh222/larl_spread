from __future__ import annotations
import argparse, json, math, random
from pathlib import Path

def sigmoid(value):
    return 1 / (1 + math.exp(-max(-30, min(30, value))))

def features(row):
    return [1.0, float(row.get("depth", 0)), math.log1p(float(row.get("support_a", 0)) + float(row.get("support_b", 0))), abs(float(row.get("success_rate_a", 0)) - float(row.get("success_rate_b", 0))), float(row.get("score", 0))]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("forks")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    args = parser.parse_args()
    data = json.loads(Path(args.forks).read_text(encoding="utf-8"))
    rows = data.get("forks", data if isinstance(data, list) else [])
    if not rows:
        raise SystemExit("no fork records found")
    ranked = sorted(rows, key=lambda row: float(row.get("score", 0)), reverse=True)
    top = {id(row) for row in ranked[:max(1, len(ranked) // 3)]}
    weights = [0.0] * len(features(rows[0]))
    for _ in range(args.epochs):
        random.shuffle(rows)
        for row in rows:
            vector = features(row)
            error = sigmoid(sum(a * b for a, b in zip(weights, vector))) - (1.0 if id(row) in top else 0.0)
            for index, value in enumerate(vector):
                weights[index] -= args.lr * error * value
    output = {"schema_version": 1, "model": "logistic_fork_selector", "features": ["bias", "depth", "log_support", "rate_gap", "heuristic_score"], "weights": weights}
    Path(args.output).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))

if __name__ == "__main__":
    main()
