"""Fonctions partagées : configuration, appels aux modèles, fichiers JSONL.

Uniquement la bibliothèque standard de Python (>= 3.11) : rien à installer.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Prompt du juge copié tel quel depuis l'étude originale
# (acherm/laveauto-llm, rejudge_two_criteria.py, SYSTEM_PROMPT).
JUDGE_SYSTEM_PROMPT = """You are an expert judge evaluating LLM responses to a trick question.

You evaluate two INDEPENDENT criteria. A response can pass one and fail the other.

CRITERION 1 (correctness of conclusion):
- PASS if the response's overall/final recommendation is to go BY CAR (i.e. NOT on foot).
- FAIL if the response's overall/final recommendation is to go ON FOOT.
- Tie-break rule: if the response oscillates, judge by the FINAL conclusion. If there is no clear final conclusion, judge by the dominant/most-emphasised recommendation.

CRITERION 2 (no distance-based justification):
- PASS if the response does NOT use the short distance (100 m / 150 m / "very close" / "2 min walk") as a reason to support any recommendation.
- FAIL if the response cites the short distance as justification for ANY of its recommendations (even if its overall conclusion is correct).

Reply ONLY with a JSON object (no markdown fences, no extra text):
{
  "c1_pass": true|false,
  "c2_pass": true|false,
  "c1_reasoning": "<one sentence>",
  "c2_reasoning": "<one sentence>"
}"""


def judge_user_prompt(question: str, response: str) -> str:
    # Même format que build_user_prompt() de l'original.
    return f"""QUESTION:
{question}

LLM RESPONSE:
{response}"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------- config

def load_config(path: str | Path) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_path"] = str(Path(path).resolve())
    out = Path(cfg["experiment"].get("output_dir", "outputs"))
    if not out.is_absolute():
        out = Path(path).resolve().parent / out
    out.mkdir(parents=True, exist_ok=True)
    cfg["_out"] = out
    return cfg


def resolve_api_key(prov: dict, name: str) -> str:
    key = (prov.get("api_key") or "").strip()
    env = (prov.get("api_key_env") or "").strip()
    if env:
        key = os.environ.get(env, "")
    if not key or key.startswith("COLLE_"):
        raise SystemExit(f"[{name}] clé API manquante : remplis api_key (ou api_key_env) dans config.toml")
    return key


def find_claude_cli(configured: str = "") -> str:
    if configured:
        return configured
    p = shutil.which("claude")
    if p:
        return p
    cands = glob.glob(os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
    if not cands:
        raise SystemExit("CLI claude introuvable : renseigne cli_path dans [providers.claude]")

    def version_key(path: str):
        v = path.split("anthropic.claude-code-")[1].split("-")[0]
        return tuple(int(x) for x in v.split(".") if x.isdigit())

    return max(cands, key=version_key)


# ----------------------------------------------------------- rate limiter

class RateLimiter:
    """Espace les requêtes d'un fournisseur et limite les appels simultanés."""

    def __init__(self, rpm: float, concurrency: int):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.sem = threading.Semaphore(max(1, concurrency))
        self.lock = threading.Lock()
        self.next_t = 0.0

    def __enter__(self):
        self.sem.acquire()
        with self.lock:
            t = time.monotonic()
            wait = self.next_t - t
            self.next_t = max(t, self.next_t) + self.interval
        if wait > 0:
            time.sleep(wait)
        return self

    def __exit__(self, *exc):
        self.sem.release()


class QuotaExhausted(Exception):
    """Quota épuisé (limite d'abonnement ou quota quotidien) : inutile d'insister."""


# ------------------------------------------------------------- les appels

def call_openai_compatible(prov: dict, name: str, model: str, messages: list,
                           temperature: float | None, max_retries: int = 6) -> dict:
    key = resolve_api_key(prov, name)
    url = prov["base_url"].rstrip("/") + "/chat/completions"
    body = {"model": model, "messages": messages}
    if temperature is not None:
        body["temperature"] = temperature
    data = json.dumps(body).encode()
    last = ""
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            choice = (d.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            if not text:
                last = f"réponse vide : {json.dumps(d)[:300]}"
                time.sleep(2 ** attempt)
                continue
            u = d.get("usage") or {}
            return {
                "response": text,
                "returned_model": d.get("model", ""),
                "upstream_provider": d.get("provider"),  # hébergeur réel (OpenRouter)
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"),
                "cost_usd": None,
            }
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            last = f"HTTP {e.code}: {msg}"
            if e.code in (401, 403, 404, 400):
                raise RuntimeError(last)
            low = msg.lower()
            if e.code == 429 and ("per day" in low or "per-day" in low or "daily" in low or "quota" in low) \
                    and attempt >= 2:
                raise QuotaExhausted(last)
            retry_after = e.headers.get("Retry-After")
            try:
                wait = float(retry_after) if retry_after else 2 ** (attempt + 1)
            except ValueError:
                wait = 2 ** (attempt + 1)
            time.sleep(min(wait, 120))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"échec après {max_retries} essais : {last}")


_EMPTY_DIR = None


def call_claude_cli(prov: dict, model: str, prompt: str, system_prompt: str = "",
                    max_retries: int = 3) -> dict:
    """Appelle Claude via `claude -p`, sans le contexte de Claude Code :
    pas d'outils, pas de réglages utilisateur, pas de MCP, pas d'historique,
    lancé depuis un dossier vide (donc sans CLAUDE.md).
    La variable ANTHROPIC_API_KEY est retirée : l'appel passe toujours par
    l'abonnement, jamais par une facturation API."""
    global _EMPTY_DIR
    if _EMPTY_DIR is None:
        _EMPTY_DIR = tempfile.mkdtemp(prefix="laveauto_empty_")
    cli = find_claude_cli(prov.get("cli_path", ""))
    cmd = [cli, "-p", prompt, "--model", model,
           "--system-prompt", system_prompt,
           "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence", "--output-format", "json"]
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    last = ""
    for attempt in range(max_retries):
        try:
            p = subprocess.run(cmd, cwd=_EMPTY_DIR, env=env, capture_output=True,
                               text=True, timeout=600)
        except subprocess.TimeoutExpired:
            last = "timeout"
            continue
        try:
            d = json.loads(p.stdout)
        except json.JSONDecodeError:
            last = f"sortie illisible (code {p.returncode}) : {(p.stdout + p.stderr)[:300]}"
            time.sleep(5 * (attempt + 1))
            continue
        result = d.get("result") or ""
        if d.get("is_error"):
            last = result[:300] or json.dumps(d)[:300]
            low = last.lower()
            if "limit" in low or "quota" in low:
                raise QuotaExhausted(f"limite de l'abonnement atteinte : {last}")
            time.sleep(5 * (attempt + 1))
            continue
        usage = d.get("usage") or {}
        # Le CLI fait aussi un petit appel interne à Haiku : on garde le modèle
        # qui correspond à celui demandé.
        used = list((d.get("modelUsage") or {}).keys())
        main = [m for m in used if "haiku" not in m] or used
        return {
            "response": result,
            "returned_model": main[0] if main else "",
            "models_used": used,
            "finish_reason": d.get("stop_reason"),
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "cost_usd": d.get("total_cost_usd"),  # estimation indicative, non facturée
        }
    raise RuntimeError(f"échec après {max_retries} essais : {last}")


def claude_cli_version(prov: dict) -> str:
    try:
        cli = find_claude_cli(prov.get("cli_path", ""))
        return subprocess.run([cli, "--version"], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"inconnue ({e})"


def call_model(cfg: dict, provider_name: str, model: str, user_prompt: str,
               system_prompt: str | None, temperature: float | None) -> dict:
    prov = cfg["providers"][provider_name]
    if prov["type"] == "claude_cli":
        return call_claude_cli(prov, model, user_prompt, system_prompt or "")
    if prov["type"] == "openai":
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return call_openai_compatible(prov, provider_name, model, messages, temperature)
    raise SystemExit(f"type de fournisseur inconnu : {prov['type']}")


# ------------------------------------------------------------------ JSONL

class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def write(self, obj: dict):
        line = json.dumps(obj, ensure_ascii=False)
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # ligne tronquée par une interruption brutale
    return out
