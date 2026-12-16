"""Spreadsheet tools, API and Excel scoring adapted from the existing live harness."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import random

HERE = Path(__file__).resolve().parent

DEFAULT_LADDER_ROOT = "/remote-home/yichengfu/larl/Spreadsheet-RL-master"
DEFAULT_PARQUET = f"{DEFAULT_LADDER_ROOT}/data/val_300_seed42.parquet"
DEFAULT_BENCH_ROOT = "/remote-home/yichengfu/larl/SpreadsheetBench/data/all_data_912_v0.1"
DEFAULT_TOOL_CONFIG = "configs/tool/spreadsheet_tools.yaml"
DEFAULT_API_URL = "https://models.sjtu.edu.cn/api/v1/chat/completions"
DEFAULT_REWARD_URL = "http://127.0.0.1:5001"
DEFAULT_SSH = "fyclab@172.16.6.155"
DEFAULT_REMOTE_ROOT = "E:/SpreadsheetRL/data_ours"

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
FUNCTION_RE = re.compile(r"<function=([^>\r\n]+)>(.*?)(?:</function>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\r\n]+)>(.*?)</parameter>", re.S)


# ---------------------------------------------------------------- tasks


def _sid(task_id: str) -> str:
    return task_id.replace("/", "__")


def load_val_tasks(parquet: str, bench_root: str, limit: int | None = None,
                   seed: int = 0, shuffle: bool = False) -> list[dict]:
    """读 val_300，解析出本地输入/答案工作簿路径；缺文件的样本跳过。"""
    import pandas as pd

    df = pd.read_parquet(parquet)
    rows = list(df.itertuples(index=False))
    if shuffle:
        import random

        random.Random(seed).shuffle(rows)

    tasks, missing = [], []
    for row in rows:
        info = dict(row.extra_info)
        task_id = str(info["id"])
        parts = task_id.split("/")
        if len(parts) < 3:
            missing.append((task_id, "bad id"))
            continue
        sub, fname = parts[-2], parts[-1]
        # 目录是去掉 split 前缀后的题号（2_42198 -> 42198, 2_CF_7349 -> CF_7349）
        stem = fname.split("_", 1)[1] if "_" in fname else fname
        base = Path(bench_root) / sub / stem
        inp = base / f"{fname}_input.xlsx"
        ans = base / f"{fname}_answer.xlsx"
        if not (inp.is_file() and ans.is_file()):
            missing.append((task_id, "file"))
            continue
        prompt = row.prompt
        msgs = [(m["role"], m["content"]) for m in prompt]
        system = next((c for r, c in msgs if r == "system"), "")
        user = next((c for r, c in msgs if r == "user"), "")
        tasks.append({
            "id": task_id, "sid": _sid(task_id),
            "instruction": user, "system": system,
            "answer_position": str(info.get("answer_position") or ""),
            "primary_ext": str(info.get("primary_ext") or ".xlsx"),
            "input": str(inp), "answer": str(ans),
        })
        if limit and len(tasks) >= limit:
            break
    if missing:
        print(f"[val] 跳过 {len(missing)} 条（文件缺失/格式异常），示例 {missing[:3]}")
    return tasks


# ---------------------------------------------------------------- windows mirror


def sync_val300(tasks: list[dict], staging: Path, ssh_target: str = DEFAULT_SSH,
                remote_root: str = DEFAULT_REMOTE_ROOT, force: bool = False) -> str:
    """把 instruction.json + target.xlsx 铺到 Windows 的 data_ours/val300/<sid>/。

    奖励服务按 thread_dir 找 instruction.json（含 answer_position）与 target.xlsx，
    所以这两份文件必须先落地，之后每次提交只需要上传成品工作簿。
    """
    stage = Path(staging)
    stage.mkdir(parents=True, exist_ok=True)
    written = 0
    for t in tasks:
        d = stage / t["sid"]
        ij = d / "instruction.json"
        tg = d / "target.xlsx"
        if not force and ij.is_file() and tg.is_file():
            continue
        d.mkdir(parents=True, exist_ok=True)
        ij.write_text(json.dumps({
            "id": t["id"],
            "instruction": t["instruction"],
            "answer_position": t["answer_position"],
            "primary_ext": t["primary_ext"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        import shutil

        shutil.copyfile(t["answer"], tg)
        written += 1
    print(f"[mirror] 本地暂存 {len(tasks)} 条（新写 {written}）-> {stage}")

    tar = subprocess.run(["tar", "-czf", "-", "-C", str(stage), "."],
                         check=True, stdout=subprocess.PIPE).stdout
    remote_dir = f"{remote_root}/val300"
    mk = ("powershell -NoProfile -Command "
          f"\"New-Item -ItemType Directory -Force -Path '{remote_dir}' | Out-Null; 'ok'\"")
    subprocess.run(["ssh", "-o", "BatchMode=yes",
                    "-i", os.path.expanduser("~/.ssh/id_ed25519"), ssh_target, mk],
                   check=True, stdout=subprocess.PIPE)
    # bsdtar 从 stdin 解包，避免 scp 在 Windows 路径上的引号问题
    extract = f'cmd /c "C:\\Windows\\System32\\tar.exe -xzf - -C {remote_dir}"'
    subprocess.run(["ssh", "-o", "BatchMode=yes",
                    "-i", os.path.expanduser("~/.ssh/id_ed25519"), ssh_target, extract],
                   input=tar, check=True)
    print(f"[mirror] 已解包到 {ssh_target}:{remote_dir}")
    return remote_dir


# ---------------------------------------------------------------- tools

_ENV_RE = re.compile(r"\$\{oc\.env:([A-Za-z0-9_]+)(?:,([^}]*))?\}")

# 用到 verl 的 openpyxl 工具，但又不能 `import verl`：包 __init__ 会拉 ray/torch。
# 这里只挂一个空壳命名空间，让 `verl.tools.*` 子模块按路径单独加载。
_VERL_SHIMS = (("verl", ""), ("verl.utils", "utils"),
               ("verl.tools", "tools"), ("verl.tools.utils", "tools/utils"))


def _bootstrap_verl(ladder_root: str):
    import types

    pkg = Path(ladder_root) / "verl" / "verl"
    for name, sub in _VERL_SHIMS:
        mod = types.ModuleType(name)
        mod.__path__ = [str(pkg / sub) if sub else str(pkg)]
        sys.modules[name] = mod
    # rollout_trace 只是为了打点才要 asyncio 事件循环，却经由 ray_utils 间接拉起 ray
    import asyncio

    ray_utils = types.ModuleType("verl.utils.ray_utils")
    ray_utils.get_event_loop = asyncio.get_event_loop
    sys.modules["verl.utils.ray_utils"] = ray_utils
    return pkg


class Tools:
    """verl 工具集；工作簿根目录与重算服务都由环境变量指向隔离环境。"""

    def __init__(self, ladder_root: str, tool_config: str, ws_root: Path,
                 recalc_url: str, drop: tuple[str, ...] = ("code_interpreter",)):
        import importlib

        import yaml

        os.environ["SPREADSHEET_RL_DATA_ROOT"] = str(ws_root)
        os.environ["SPREADSHEET_RL_RECALC_URL"] = recalc_url
        pkg = _bootstrap_verl(ladder_root)
        from verl.tools.schemas import OpenAIFunctionToolSchema

        path = Path(tool_config)
        if not path.is_absolute():
            path = Path(ladder_root) / tool_config
        raw = _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""),
                          path.read_text(encoding="utf-8"))
        cfg = yaml.safe_load(raw)

        self.tools, self.schemas, self.param_types = {}, [], {}
        for item in cfg["tools"]:
            module_name, cls_name = str(item["class_name"]).rsplit(".", 1)
            tool_cfg = dict(item.get("config") or {})
            if tool_cfg.get("type") != "native":
                continue
            schema = item.get("tool_schema")
            name = (schema or {}).get("function", {}).get("name")
            if name in drop:
                continue
            module = importlib.import_module(module_name)
            tool = getattr(module, cls_name)(
                config=tool_cfg,
                tool_schema=OpenAIFunctionToolSchema.model_validate(schema) if schema else None,
            )
            self.tools[tool.name] = tool
            dumped = tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True)
            self.schemas.append(dumped)
            props = (dumped["function"].get("parameters") or {}).get("properties") or {}
            self.param_types[tool.name] = {k: (v or {}).get("type") for k, v in props.items()}
        print(f"[tools] {sorted(self.tools)}")

    def describe(self) -> str:
        lines = []
        for s in self.schemas:
            fn = s["function"]
            props = (fn.get("parameters") or {}).get("properties") or {}
            args = ", ".join(f"{k}:{(v or {}).get('type', 'str')}" for k, v in props.items())
            lines.append(f"- {fn['name']}({args}): {fn.get('description', '')[:160]}")
        return "\n".join(lines)

    def coerce(self, name: str, params: dict) -> dict:
        types = self.param_types.get(name, {})
        out = {}
        for k, v in params.items():
            t = types.get(k)
            if isinstance(t, list):
                t = t[0] if t else None
            if t in ("array", "object", "integer", "number", "boolean") and isinstance(v, str):
                try:
                    v = json.loads(v)
                except Exception:
                    try:
                        import ast

                        v = ast.literal_eval(v)
                    except Exception:
                        pass
            out[k] = v
        return out

    async def call(self, wid: str, name: str, params: dict) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool {name}; available={sorted(self.tools)}"
        instance_id, _ = await tool.create()
        try:
            resp, _, _ = await tool.execute(instance_id, self.coerce(name, params),
                                            workspace_id=wid)
            return getattr(resp, "text", None) or str(resp)
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}"
        finally:
            try:
                await tool.release(instance_id)
            except Exception:
                pass


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """解析 Qwen3XML 方言：<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>"""
    calls = []
    for block in TOOL_CALL_RE.findall(text or ""):
        for fname, body in FUNCTION_RE.findall(block):
            params = {k.strip(): v.strip() for k, v in PARAM_RE.findall(body)}
            calls.append({"name": fname.strip(), "parameters": params})
    thought = TOOL_CALL_RE.sub("", text or "").strip()
    return thought, calls


# ---------------------------------------------------------------- api


class Chat:
    """学校 API 的 key 级硬限是 10 请求/分钟（x-litellm-key-rpm-limit），
    所以这里用全局令牌间隔串行化发请求，遇 429 按 Retry-After 退避。"""

    def __init__(self, url: str, key: str, model: str, sleep: float, max_tokens: int = 2048,
                 min_interval: float | None = None, temperature: float = 0.0):
        self.url, self.key, self.model = url, key, model
        self.sleep, self.max_tokens = sleep, max_tokens
        self.temperature = temperature
        self.min_interval = 8.0 if min_interval is None else min_interval
        self.calls, self.prompt_tokens, self.completion_tokens = 0, 0, 0
        import threading

        self._lock = threading.Lock()
        self._next_at = 0.0

    def _wait_turn(self):
        """分段等待，期间若有 429 把 _next_at 推后，这里会跟着一起退，避免补发风暴。"""
        while True:
            with self._lock:
                now = time.time()
                if now >= self._next_at:
                    self._next_at = now + self.min_interval
                    return
                delay = self._next_at - now
            time.sleep(min(delay, 1.0))

    def ask(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """返回 assistant message（content 与可能的原生 tool_calls 都要看）。"""
        import requests

        payload = {"model": self.model, "messages": messages, "stream": False,
                   "temperature": self.temperature, "max_tokens": self.max_tokens}
        if tools:
            payload["tools"] = tools
        for attempt in range(1, 6):
            self._wait_turn()
            if self.sleep:
                time.sleep(self.sleep)
            try:
                r = requests.post(self.url, json=payload, timeout=(30, 600),
                                  headers={"Content-Type": "application/json",
                                           "Authorization": f"Bearer {self.key}"})
            except requests.RequestException as exc:
                print(f"[api] 请求异常({attempt}): {exc}")
                time.sleep(5)
                continue
            if r.status_code == 200:
                body = r.json()
                usage = body.get("usage") or {}
                with self._lock:
                    self.calls += 1
                    self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.completion_tokens += int(usage.get("completion_tokens") or 0)
                return body["choices"][0]["message"] or {}
            if r.status_code == 429:
                wait = min(float(r.headers.get("retry-after") or 60), 45)
                print(f"[api] 429 限速，退避 {wait:.0f}s")
                with self._lock:
                    self._next_at = max(self._next_at, time.time() + wait)
                time.sleep(wait)
                continue
            if 400 <= r.status_code < 500:
                raise RuntimeError(f"API 拒绝请求 HTTP {r.status_code}: {r.text[:300]}")
            print(f"[api] HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(10)
        raise RuntimeError("api 多次重试失败")


# ---------------------------------------------------------------- reward


def ensure_reward_up(reward_url: str) -> None:
    import requests

    requests.get(reward_url.rstrip("/") + "/health", timeout=5).raise_for_status()


def submit_reward(reward_url: str, thread_dir: str, blob: bytes, timeout_s: float = 900) -> dict:
    """提交成品工作簿，返回 {status, reward, msg}。"""
    import requests

    files = {"file": ("output.xlsx", blob,
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    deadline = time.time() + 120
    job_id = None
    while time.time() < deadline:
        r = requests.post(f"{reward_url}/reward/submit",
                          data={"thread_dir": thread_dir}, files=files, timeout=120)
        if r.status_code != 200:
            return {"status": "submit_error", "reward": None,
                    "msg": f"HTTP {r.status_code}: {r.text[:200]}"}
        body = r.json()
        if body.get("status") == "busy":
            time.sleep(5)
            continue
        job_id = body.get("job_id")
        break
    if not job_id:
        return {"status": "busy", "reward": None, "msg": "queue full"}
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = requests.get(f"{reward_url}/reward/result/{job_id}", params={"wait_s": 30},
                         timeout=120)
        if r.status_code != 200:
            time.sleep(2)
            continue
        body = r.json()
        status = str(body.get("status") or "")
        if status == "done":
            return {"status": "done", "reward": body.get("reward"), "msg": str(body.get("msg"))[:200]}
        if status in ("error", "failed", "cancelled"):
            return {"status": status, "reward": None, "msg": str(body.get("msg"))[:200]}
    return {"status": "timeout", "reward": None, "msg": f"job {job_id} 超时"}


# ---------------------------------------------------------------- runner


def build_system_prompt(base: str, tools_desc: str, skill: str) -> str:
    parts = [base.strip()]
    parts.append(
        "# 可用工具\n" + tools_desc + "\n\n"
        "# 工具调用格式\n"
        "需要调用工具时，只输出：\n"
        "<tool_call><function=工具名><parameter=参数名>参数值</parameter></function></tool_call>\n"
        "一次可以输出多个 <tool_call>。不再调用工具时直接给最终答案。")
    if skill:
        parts.append("# Skill（程序性经验）\n" + skill.strip())
    return "\n\n".join(parts)


async def run_task(task: dict, skill: str, chat: Chat, tools: Tools, ws_root: Path,
                   reward_url: str, max_steps: int) -> dict:
    import shutil

    wid = task["sid"]
    wdir = Path(ws_root) / "_workspaces" / wid
    wdir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(task["input"], wdir / "data.xlsx")

    system = build_system_prompt(task["system"], tools.describe(), skill)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": task["instruction"]}]
    steps, final_answer = [], ""
    t0 = time.time()
    for _ in range(max_steps):
        msg = chat.ask(messages, tools=tools.schemas)
        content = msg.get("content") or ""
        native = msg.get("tool_calls") or []
        if native:
            # 服务端支持原生 function calling 时，把参数还原成同一套 XML 历史再回灌
            calls = []
            for tc in native:
                fn = tc.get("function") or {}
                try:
                    params = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    params = {}
                calls.append({"name": fn.get("name", ""), "parameters": params})
            content = content + "".join(
                f"<tool_call><function={c['name']}>" + "".join(
                    f"<parameter={k}>{v}</parameter>" for k, v in c["parameters"].items()
                ) + "</function></tool_call>" for c in calls)
        else:
            _, calls = parse_tool_calls(content)
        messages.append({"role": "assistant", "content": content})
        if not calls:
            final_answer = content
            break
        for call in calls[:4]:
            obs = await tools.call(wid, call["name"], call["parameters"])
            steps.append({"action": f"{call['name']}({call['parameters']})",
                          "observation": obs[:2000]})
            messages.append({"role": "user", "content": f"<observation>{obs}</observation>"})

    out_file = wdir / "output.xlsx"
    target = out_file if out_file.is_file() else wdir / "data.xlsx"
    if not target.is_file():
        return {"id": task["id"], "status": "no_workbook", "reward": None,
                "steps": len(steps), "seconds": round(time.time() - t0, 1)}
    res = submit_reward(reward_url, f"val300/{wid}", target.read_bytes())
    return {"id": task["id"], "sid": wid, "status": res["status"], "reward": res["reward"],
            "msg": res.get("msg"), "steps": len(steps),
            "final_answer": final_answer[:500],
            "seconds": round(time.time() - t0, 1)}


def evaluate(tasks: list[dict], skill: str, chat: Chat, tools: Tools, ws_root: Path,
             reward_url: str, max_steps: int, out_jsonl: Path,
             resume: bool = True) -> dict:
    """顺序跑（5001 只有 1 个 Excel 实例），逐条落盘，可断点续跑。"""
    done = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("status") == "done" and rec.get("reward") is not None:
                done[rec["id"]] = rec
        print(f"[val] 续跑：已完成 {len(done)} 条")
    todo = [t for t in tasks if t["id"] not in done]
    t0 = time.time()
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for i, task in enumerate(todo, 1):
            try:
                rec = asyncio.run(run_task(task, skill, chat, tools, ws_root,
                                           reward_url, max_steps))
            except Exception as exc:
                rec = {"id": task["id"], "status": "crash", "reward": None,
                       "msg": f"{type(exc).__name__}: {exc}", "steps": 0}
            done[task["id"]] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            rewards = [r["reward"] for r in done.values() if r.get("reward") is not None]
            acc = (sum(rewards) / len(rewards)) if rewards else 0.0
            print(f"[val] {i}/{len(todo)} {task['sid']} reward={rec.get('reward')} "
                  f"({rec.get('status')}) steps={rec.get('steps')} "
                  f"acc={acc:.3f} (n={len(rewards)}) {rec.get('seconds', 0)}s")
    rewards = [r["reward"] for r in done.values() if r.get("reward") is not None]
    invalid = [r for r in done.values() if r.get("reward") is None]
    return {"acc": (sum(rewards) / len(rewards)) if rewards else None,
            "n": len(rewards), "invalid": len(invalid),
            "seconds": round(time.time() - t0, 1),
            "chat_calls": chat.calls, "prompt_tokens": chat.prompt_tokens,
            "completion_tokens": chat.completion_tokens}



DATA_ROOT = f"{DEFAULT_LADDER_ROOT}/data"
TRAIN_PARQUET = f"{DATA_ROOT}/train_qwen3_coder.parquet"


def load_train_tasks(parquet: str = TRAIN_PARQUET, data_root: str = DATA_ROOT,
                     limit: int = 0, seed: int = 42, shuffle: bool = True) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(parquet)
    rows = list(df.itertuples(index=False))
    if shuffle:
        random.Random(seed).shuffle(rows)
    out, missing = [], 0
    for row in rows:
        info = dict(row.extra_info)
        tid = str(info["id"])
        seed_file = Path(data_root) / tid / "output.xlsx"
        if not (seed_file.is_file() and (Path(data_root) / tid / "instruction.json").is_file()
                and (Path(data_root) / tid / "target.xlsx").is_file()):
            missing += 1
            continue
        msgs = [(m["role"], m["content"]) for m in row.prompt]
        out.append({
            "id": tid, "sid": tid.replace("/", "__"),
            "thread_dir": tid,       # 5001 的 thread_dir 就是相对 data 根的路径
            "system": next((c for r, c in msgs if r == "system"), ""),
            "instruction": next((c for r, c in msgs if r == "user"), ""),
            "seed_file": str(seed_file),
            "answer_position": str(info.get("answer_position") or ""),
        })
        if limit and len(out) >= limit:
            break
    print(f"[train] 载入 {len(out)} 条（缺文件跳过 {missing}）")
    return out


def sync_train_batch(tasks: list[dict], data_root: str, ssh: str, remote_root: str) -> None:
    """把本批的 instruction.json + target.xlsx 铺到 Windows data_ours，奖励服务才认得。"""
    with TemporaryDirectory(prefix="skillopt-mirror-") as directory:
        _sync_train_batch(tasks, data_root, ssh, remote_root, Path(directory))


def _sync_train_batch(tasks, data_root, ssh, remote_root, stage):
    for t in tasks:
        d = stage / t["thread_dir"]
        d.mkdir(parents=True, exist_ok=True)
        src = Path(data_root) / t["thread_dir"]
        for name in ("instruction.json", "target.xlsx"):
            (d / name).write_bytes((src / name).read_bytes())
    tar = subprocess.run(["tar", "-czf", "-", "-C", str(stage), "."],
                         check=True, stdout=subprocess.PIPE).stdout
    ssh_base = ["ssh", "-o", "BatchMode=yes",
                "-i", os.path.expanduser("~/.ssh/id_ed25519"), ssh]
    subprocess.run(ssh_base + [f'cmd /c "C:\\Windows\\System32\\tar.exe -xzf - -C {remote_root}"'],
                   input=tar, check=True)
    print(f"[mirror] 本批 {len(tasks)} 条已同步到 {ssh}:{remote_root}", flush=True)


# ---------------------------------------------------------------- rollout


async def _rollout_async(task: dict, skill: str, chat, tools, ws_root: Path,
                         reward_url: str, max_steps: int, idx: int) -> dict:
    import shutil

    wid = f"{task['sid']}__r{idx}"
    wdir = Path(ws_root) / "_workspaces" / wid
    wdir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(task["seed_file"], wdir / "data.xlsx")

    system = build_system_prompt(task["system"], tools.describe(), skill)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": task["instruction"]}]
    steps, final_answer, plan, t0 = [], "", "", time.time()
    try:
        for turn in range(max_steps):
            msg = chat.ask(messages, tools=tools.schemas)
            content = msg.get("content") or ""
            native = msg.get("tool_calls") or []
            calls = []
            if native:
                for tc in native:
                    fn = tc.get("function") or {}
                    try:
                        params = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        params = {}
                    calls.append({"name": fn.get("name", ""), "parameters": params})
            else:
                _, calls = parse_tool_calls(content)
            if turn == 0 and calls:
                plan = TOOL_CALL_RE.sub("", content).strip() or (msg.get("reasoning_content") or "")
            if native:
                content = content + "".join(
                    f"<tool_call><function={c['name']}>" + "".join(
                        f"<parameter={k}>{v}</parameter>" for k, v in c["parameters"].items()
                    ) + "</function></tool_call>" for c in calls)

            messages.append({"role": "assistant", "content": content})
            if not calls:
                final_answer = content
                break
            for call in calls[:4]:
                obs = await tools.call(wid, call["name"], call["parameters"])
                steps.append({"action": f"{call['name']}({call['parameters']})",
                              "observation": obs or ""})
                messages.append({"role": "user", "content": f"<observation>{obs}</observation>"})
    except Exception as exc:
        return {"uid": wid, "task_id": task["id"], "instruction": task["instruction"],
                "steps": steps, "plan": plan, "final_answer": final_answer, "score": 0.0,
                "status": "crash", "msg": f"{type(exc).__name__}: {exc}",
                "seconds": round(time.time() - t0, 1)}

    out_file = wdir / "output.xlsx"
    target = out_file if out_file.is_file() else wdir / "data.xlsx"
    if not target.is_file():
        return {"uid": wid, "task_id": task["id"], "instruction": task["instruction"],
                "steps": steps, "plan": plan, "final_answer": final_answer, "score": 0.0,
                "status": "no_workbook", "seconds": round(time.time() - t0, 1)}
    res = submit_reward(reward_url, task["thread_dir"], target.read_bytes())
    return {"uid": wid, "task_id": task["id"], "instruction": task["instruction"],
            "steps": steps, "plan": plan, "final_answer": final_answer,
            "score": res.get("reward"), "status": res["status"],
            "msg": res.get("msg"), "seconds": round(time.time() - t0, 1)}


def run_batch(batch: list[dict], skill: str, chat, tools, ws_root: Path, reward_url: str,
              max_steps: int, k: int, workers: int, out_path: Path) -> list[dict]:
    """本批任务 × k 条 rollout：每条 rollout 一个线程一个事件循环，线程池限并发。

    每完成一条就追加落盘，进程被杀也只会丢正在跑的那几条。
    """
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            done[rec["uid"]] = rec
        print(f"[fwd] 续跑：已有 {len(done)} 条", flush=True)

    jobs = [(t, i) for t in batch for i in range(k)
            if f"{t['sid']}__r{i}" not in done]
    results, t0 = list(done.values()), time.time()
    if not jobs:
        return results

    import threading

    write_lock = threading.Lock()

    def one(pair):
        t, i = pair
        return asyncio.run(_rollout_async(t, skill, chat, tools, ws_root,
                                          reward_url, max_steps, i))

    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        for n, rec in enumerate(ex.map(one, jobs), 1):
            with write_lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            results.append(rec)
            if n % 8 == 0 or n == len(jobs):
                ok = sum(1 for r in results if r["score"] == 1)
                print(f"  [fwd] {len(results)}/{len(batch) * k} pass={ok}/{len(results)} "
                      f"{time.time() - t0:.0f}s", flush=True)
    return results
