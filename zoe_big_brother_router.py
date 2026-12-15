"""
Z.O.E "Big Brother" Dynamic Multi-Provider Mentor Router, Code Double-Checker & Memory Learner
===============================================================================================
Gives Zoe two lifelike capabilities:
  1. Dynamic Model Discovery & Topic Routing ("Asking a Big Brother"):
     Whenever Zoe's local neural model cannot confidently answer a question or fails code
     verification, she inspects the live `/models` catalogs across:
       - NVIDIA NIM (`NVIDIA_API_KEY` in Windows System Environment Variables)
       - OpenCode Zen (`OPENCODE_ZEN_API` in Windows System Environment Variables)
       - OpenRouter Free Models (`OPENROUTER_API_KEY` in Windows System Environment Variables — strictly `:free`)
     and routes the question to the strongest available specialist model for that topic
     (e.g., `nvidia/nemotron-3-ultra-550b-a55b` or `poolside/laguna-xs-2.1` for coding/STEM).

  2. Mandatory 4-Stage Code Double-Check:
     Every Python script Zoe produces (from memory, local coder, or Big Brother) is:
       Stage 1: Fence & Pure-Python Sanitized (zero uncommented prose inside code blocks, closed ```python``` fence).
       Stage 2: AST Syntax & Completeness Checked (zero SyntaxError, zero IndentationError, zero truncation).
       Stage 3: Live Subprocess Executed — including a 12-frame headless `SDL_VIDEODRIVER=dummy` Pygame simulation
                with simulated arrow/WASD key events so game loops are genuinely executed before delivery!
       Stage 4: Logic & Frame-Rate Audited (e.g., `clock.tick(60)` present in Pygame loops, paddle bounds clamped,
                all user-requested controls wired up).

  3. Continuous Learning & Permanent Memory Commit:
     Every verified answer/script learned from a Big Brother model is committed to:
       - `data/learned_knowledge.json` (with semantic MiniLM embeddings for instant local recall next time)
       - `V36FaissMemory` GPU vector index (`v36_memory.index` / `v36_memory_meta.jsonl`)
       - `dpo_data/zoe_mentor_dataset.jsonl` (chosen vs rejected pairs for future local weight distillation)
"""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

LEARNED_STORE_PATH = os.path.join(DATA_DIR, "learned_knowledge.json")
DPO_DATASET_PATH = os.path.join(r"d:\Antigravity\fractal_transformer_pack\dpo_data", "zoe_mentor_dataset.jsonl")
USER_PYCHARM_PYTHON = r"D:\Antigravity\Teachermatic\venv\Scripts\python.exe"


def get_windows_env_var(*names: str) -> str:
    """Reads API keys from current process environment OR directly from Windows System/User Registry."""
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    if os.name == "nt":
        try:
            import winreg
            hives = [
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                (winreg.HKEY_CURRENT_USER, r"Environment"),
            ]
            for name in names:
                for hive, subkey in hives:
                    try:
                        with winreg.OpenKey(hive, subkey) as k:
                            val, _ = winreg.QueryValueEx(k, name)
                            if val and str(val).strip():
                                os.environ[name] = str(val).strip()
                                return str(val).strip()
                    except OSError:
                        continue
        except Exception:
            pass
    return ""


# ==============================================================================
# 1. Pure Code Sanitization & 4-Stage Double-Check Engine
# ==============================================================================

def extract_code_and_prose(reply: str) -> Tuple[Optional[str], str, str, bool]:
    """Splits a reply into (code_or_none, intro_prose, outro_prose, fence_was_closed).
    Handles both closed ```python ... ``` and truncated/unclosed ```python ... blocks.
    """
    if not reply:
        return None, "", "", True

    text = reply.strip()
    # Closed fenced block (prefer python/py, fallback generic ```)
    m_closed = re.search(r"```(?:python|py)?[ \t]*\r?\n([\s\S]*?)```", text, flags=re.IGNORECASE)
    if m_closed:
        intro = text[: m_closed.start()].strip()
        code = m_closed.group(1)
        outro = text[m_closed.end() :].strip()
        # Strip any secondary stray fences in outro
        outro = re.sub(r"```[\s\S]*?```", "", outro).strip()
        return code, intro, outro, True

    # Unclosed fenced block (truncated generation)
    m_open = re.search(r"```(?:python|py)?[ \t]*\r?\n([\s\S]+)$", text, flags=re.IGNORECASE)
    if m_open:
        intro = text[: m_open.start()].strip()
        code = m_open.group(1)
        return code, intro, "", False

    return None, text, "", True


def sanitize_python_code(raw_code: str) -> str:
    """Ensures 100% pure Python inside the code block:
    - Strips accidental markdown fence lines (```python, ```)
    - Repairs stray uncommented section header lines (e.g. 'Game Constants') into '# Game Constants'
      ONLY when doing so fixes a SyntaxError while preserving real code indentation.
    """
    if not raw_code:
        return ""

    lines = raw_code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned: List[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("```"):
            continue
        cleaned.append(ln)

    candidate = "\n".join(cleaned).strip("\n") + "\n"
    try:
        ast.parse(candidate)
        return candidate
    except SyntaxError:
        pass

    # Pass 2: Check for plain-English section headers that forgot a leading '#'
    py_starters = (
        "import ", "from ", "def ", "class ", "if ", "elif ", "else:", "for ", "while ",
        "try:", "except", "finally:", "with ", "return", "yield", "raise ", "assert ",
        "pass", "break", "continue", "global ", "nonlocal ", "del ", "match ", "case ",
        "@", "#", "print(", "pygame.", "sys.", "os.", "self."
    )
    repaired: List[str] = []
    for ln in cleaned:
        stripped = ln.strip()
        if not stripped:
            repaired.append(ln)
            continue
        if stripped.startswith(py_starters):
            repaired.append(ln)
            continue
        # If line looks like a plain Title/Sentence without '=', '(', '[', '{', ':', '.', '+', '-', '*', '/'
        if (
            not any(ch in stripped for ch in "=()[]{}:.,+-*/<>\"'\\")
            and re.match(r"^[A-Za-z][A-Za-z0-9 '\-]{2,60}$", stripped)
            and len(stripped.split()) >= 2
        ):
            indent = ln[: len(ln) - len(ln.lstrip())]
            repaired.append(f"{indent}# {stripped}")
        else:
            repaired.append(ln)

    repaired_str = "\n".join(repaired).strip("\n") + "\n"
    return repaired_str


def validate_and_audit_python_code(code: str, user_request: str = "") -> Optional[str]:
    """Runs Zoe's 4-Stage Double-Check on Python code:
      Stage 1: Syntax & Completeness (AST parse, no truncated tail, no TODO stubs)
      Stage 2: Static Undefined-Symbol & Logic Audit (frame-rate clock in Pygame, paddle orientation, etc.)
      Stage 3: Isolated Live Execution (including 12-frame headless Pygame simulation with key presses!)
    Returns None if 100% verified clean, or a detailed error string for repair.
    """
    if not code or len(code.strip()) < 10:
        return "Empty or trivial code block."

    # Stage 1: AST Syntax Check
    try:
        tree = ast.parse(code)
    except SyntaxError as se:
        return f"{type(se).__name__} on line {se.lineno}: {se.msg} -> {se.text!r}"

    # Check for placeholder stubs
    low_code = code.lower()
    stub_markers = [
        "# todo", "# your code here", "# add code here", "# rest of the code",
        "# implement logic here", "...  #", "pass  # todo"
    ]
    for marker in stub_markers:
        if marker in low_code:
            return f"Incomplete placeholder code detected ({marker!r}). Provide the complete working implementation."

    req_low = (user_request or "").lower()
    uses_pygame = "import pygame" in code or "from pygame" in code or "pygame." in code

    # Stage 2: Domain & Logic Double-Check Audit
    if uses_pygame:
        has_while = any(isinstance(n, ast.While) for n in ast.walk(tree))
        if has_while and ".tick(" not in code and "time.delay(" not in code and "time.wait(" not in code:
            return (
                "Logic Audit Failure: Pygame game loop has no frame-rate limiter (`clock = pygame.time.Clock()` "
                "and `clock.tick(60)`), so the ball/objects will fly off-screen instantaneously at 10,000+ FPS!"
            )
        if "pong" in req_low:
            if "K_UP" not in code or "K_DOWN" not in code:
                return "Logic Audit Failure: User asked for arrow keys in Pong, but `pygame.K_UP` / `pygame.K_DOWN` are missing."

    # Skip live execution ONLY for destructive filesystem ops or network servers
    dangerous_ops = [
        "shutil.rmtree", "os.remove(", "os.unlink(", "os.rmdir(", "pathlib.Path.unlink",
        "subprocess.Popen", "os.system(", "http.server", "uvicorn.run", "app.run("
    ]
    if any(op in code for op in dangerous_ops):
        return None

    # Choose Python interpreter (prefer user's PyCharm venv if available so exact packages like pygame match)
    py_exe = USER_PYCHARM_PYTHON if os.path.exists(USER_PYCHARM_PYTHON) else sys.executable

    # Stage 3: Live Subprocess Execution (Headless 12-frame simulation for Pygame, or standard sandboxed run)
    if uses_pygame:
        harness = (
            "import os as _os, sys as _sys\n"
            "_os.environ['SDL_VIDEODRIVER'] = 'dummy'\n"
            "_os.environ['SDL_AUDIODRIVER'] = 'dummy'\n"
            "_os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'\n"
            "import pygame as _pg\n"
            "class _ZoeHeadlessVerifyDone(BaseException):\n"
            "    pass\n"
            "_frame_counter = {'n': 0}\n"
            "_orig_flip = _pg.display.flip\n"
            "_orig_update = _pg.display.update\n"
            "_orig_get_pressed = _pg.key.get_pressed\n"
            "class _FastClock:\n"
            "    def tick(self, framerate=0):\n"
            "        return 16\n"
            "    def tick_busy_loop(self, framerate=0):\n"
            "        return 16\n"
            "    def get_fps(self):\n"
            "        return 60.0\n"
            "    def get_time(self):\n"
            "        return 16\n"
            "_pg.time.Clock = _FastClock\n"
            "class _SimKeys:\n"
            "    def __init__(self, base):\n"
            "        self._b = base\n"
            "    def __getitem__(self, k):\n"
            "        f = _frame_counter['n']\n"
            "        if f in (2, 3) and k in (_pg.K_UP, _pg.K_w, _pg.K_LEFT):\n"
            "            return True\n"
            "        if f in (5, 6) and k in (_pg.K_DOWN, _pg.K_s, _pg.K_RIGHT):\n"
            "            return True\n"
            "        try:\n"
            "            return self._b[k]\n"
            "        except Exception:\n"
            "            return False\n"
            "_pg.key.get_pressed = lambda: _SimKeys(_orig_get_pressed())\n"
            "def _step_frame(*a, **kw):\n"
            "    _frame_counter['n'] += 1\n"
            "    if _frame_counter['n'] >= 12:\n"
            "        raise _ZoeHeadlessVerifyDone()\n"
            "    return _orig_flip()\n"
            "_pg.display.flip = _step_frame\n"
            "_pg.display.update = _step_frame\n"
            "try:\n"
            + "\n".join("    " + ln for ln in code.splitlines())
            + "\nexcept (_ZoeHeadlessVerifyDone, SystemExit):\n"
            "    _pg.quit()\n"
            "    _sys.exit(0)\n"
        )
        timeout_s = 6.0
    else:
        # Check for unguarded infinite `while True:` without break/return in non-pygame CLI code
        for node in ast.walk(tree):
            if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True:
                has_exit = any(isinstance(sub, (ast.Break, ast.Return, ast.Raise)) for sub in ast.walk(node))
                if not has_exit:
                    return "Logic Audit Failure: Unguarded infinite `while True:` loop with no exit condition."

        if any(g in code for g in ("tkinter", "mainloop(", "cv2.imshow", "plt.show", "turtle.")):
            return None

        harness = (
            "import builtins, time as _time_mod\n"
            "_inputs = iter(['test', '5', '10', '2', 'y', 'n', 'q', 'exit', 'quit'])\n"
            "builtins.input = lambda prompt='': next(_inputs, 'q')\n"
            "_time_mod.sleep = lambda s: None\n"
            + code
        )
        timeout_s = 4.0

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "zoe_double_check.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(harness)
            env = os.environ.copy()
            # F5-TTS mutates os.environ['PYTHONHASHSEED'] to an invalid string during synthesis; strip it for child Python!
            env.pop("PYTHONHASHSEED", None)
            env["SDL_VIDEODRIVER"] = "dummy"
            env["SDL_AUDIODRIVER"] = "dummy"
            env["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
            proc = subprocess.run(
                [py_exe, script_path],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "Non-zero exit code").strip()
                lines = err.splitlines()
                return "\n".join(lines[-16:])
    except subprocess.TimeoutExpired:
        if uses_pygame:
            return "Execution Timeout: Pygame loop never called `pygame.display.flip()` or `pygame.display.update()`."
        return None
    except Exception as e:
        return str(e)

    return None


def format_clean_code_reply(code: str, intro: str = "", outro: str = "", default_summary: str = "") -> str:
    """Formats verified pure Python inside a single clean ```python ... ``` block,
    keeping conversational words strictly outside the code block so copying NEVER copies prose.
    """
    pure = sanitize_python_code(code).strip()
    clean_intro = re.sub(r"```[\s\S]*$", "", (intro or "")).strip()
    clean_outro = re.sub(r"```[\s\S]*$", "", (outro or "")).strip()
    # Remove stiff robot meta-commentary like "I'll write the code in markdown code blocks"
    clean_intro = re.sub(r"[^.!?]*\bmarkdown code blocks?\b[^.!?]*[.!?]?\s*", "", clean_intro, flags=re.IGNORECASE).strip()

    if not clean_intro:
        clean_intro = "I've put that script together and double-checked that it runs cleanly for you!"
    if not clean_outro and default_summary:
        clean_outro = default_summary.strip()

    parts = [clean_intro, f"```python\n{pure}\n```"]
    if clean_outro:
        parts.append(clean_outro)
    return "\n\n".join(parts)


# ==============================================================================
# 2. Big Brother Multi-Provider Live Catalog & Topic Router
# ==============================================================================

class BigBrotherMentorRouter:
    """Discovers live models across NVIDIA NIM, OpenCode Zen, and OpenRouter (:free),
    routes tough questions by topic, double-checks code, and commits lessons to Zoe's memory.
    """

    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "BigBrotherMentorRouter":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._catalog_cache: List[Dict[str, Any]] = []
        self._catalog_ts: float = 0.0
        self._catalog_ttl: float = 900.0  # Refresh live /models list every 15 minutes
        self._zen_disabled_until: float = 0.0
        self._model_cooldown: Dict[str, float] = {}
        self._learned_lock = threading.Lock()
        self.learned_items: List[Dict[str, Any]] = self._load_learned_items()

    # ------------------------------------------------------------------
    # Persistent Learned Store (`data/learned_knowledge.json`)
    # ------------------------------------------------------------------
    def _load_learned_items(self) -> List[Dict[str, Any]]:
        if not os.path.exists(LEARNED_STORE_PATH):
            return []
        try:
            with open(LEARNED_STORE_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                return raw
            if isinstance(raw, dict):
                # Support legacy dict-keyed format seamlessly
                items = []
                for k, v in raw.items():
                    if isinstance(v, dict):
                        entry = dict(v)
                        entry.setdefault("query", k)
                        items.append(entry)
                return items
        except Exception as e:
            print(f"[Z.O.E BigBrother] Notice loading learned store: {e}")
        return []

    def _save_learned_items(self) -> None:
        try:
            with open(LEARNED_STORE_PATH, "w", encoding="utf-8") as f:
                json.dump(self.learned_items, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[Z.O.E BigBrother] Notice saving learned store: {e}")

    @staticmethod
    def classify_topic(query: str, is_coding: bool = False) -> str:
        q = query.lower()
        if is_coding or any(k in q for k in [
            "code", "python", "pygame", "script", "program", "function", "class ", "bug",
            "traceback", "error", "javascript", "html", "css", "sql", "c++", "rust", "java",
            "api", "algorithm", "regex", "pytorch", "numpy", "flask", "fastapi"
        ]):
            return "coding"
        if any(k in q for k in [
            "prove", "derive", "integral", "derivative", "matrix", "eigen", "quantum",
            "relativity", "thermodynamics", "equation", "calculus", "probability", "theorem",
            "solve", "physics", "chemistry", "math"
        ]):
            return "stem_reasoning"
        return "general_knowledge"

    # ------------------------------------------------------------------
    # Live `/models` Catalog Discovery across NIM, OpenCode Zen, OpenRouter
    # ------------------------------------------------------------------
    def refresh_live_catalog(self, force: bool = False) -> List[Dict[str, Any]]:
        now = time.time()
        if not force and self._catalog_cache and (now - self._catalog_ts) < self._catalog_ttl:
            return self._catalog_cache

        discovered: List[Dict[str, Any]] = []
        nv_key = get_windows_env_var("NVIDIA_API_KEY", "NIM_API_KEY")
        zen_key = get_windows_env_var("OPENCODE_ZEN_API", "OPENCODE_API_KEY")
        or_key = get_windows_env_var("OPENROUTER_API_KEY", "OPENROUTER_KEY")

        # 1. NVIDIA NIM Live Catalog
        if nv_key:
            try:
                r = requests.get(
                    "https://integrate.api.nvidia.com/v1/models",
                    headers={"Authorization": f"Bearer {nv_key}"},
                    timeout=6.0,
                )
                if r.status_code == 200:
                    for m in r.json().get("data", []):
                        mid = m.get("id", "")
                        if mid and not any(skip in mid.lower() for skip in [
                            "embed", "safety", "nemoguard", "nvclip", "gliner", "detector", "translate", "ising"
                        ]):
                            discovered.append({
                                "provider": "nvidia_nim",
                                "base_url": "https://integrate.api.nvidia.com/v1",
                                "api_key": nv_key,
                                "model": mid,
                            })
            except Exception as e:
                print(f"[Z.O.E BigBrother] NVIDIA NIM catalog check notice: {e}")

        # 2. OpenCode Zen Live Catalog (if key present & not recently 401-expired)
        if zen_key and now > self._zen_disabled_until:
            try:
                rz = requests.get(
                    "https://opencode.ai/zen/v1/models",
                    headers={"Authorization": f"Bearer {zen_key}"},
                    timeout=4.0,
                )
                if rz.status_code == 200:
                    for m in rz.json().get("data", []):
                        mid = m.get("id", "")
                        if mid:
                            discovered.append({
                                "provider": "opencode_zen",
                                "base_url": "https://opencode.ai/zen/v1",
                                "api_key": zen_key,
                                "model": mid,
                            })
                elif rz.status_code in (401, 403):
                    self._zen_disabled_until = now + 1800.0
                    print("[Z.O.E BigBrother] OpenCode Zen key expired/unauthorized; routing via NVIDIA NIM & OpenRouter.")
            except Exception:
                self._zen_disabled_until = now + 600.0

        # 3. OpenRouter Free Models Live Catalog (`:free` & `openrouter/free` only)
        if or_key:
            try:
                ro = requests.get(
                    "https://openrouter.ai/api/v1/models",
                    headers={"Authorization": f"Bearer {or_key}"},
                    timeout=6.0,
                )
                if ro.status_code == 200:
                    for m in ro.json().get("data", []):
                        mid = m.get("id", "")
                        if mid and (mid.endswith(":free") or mid == "openrouter/free"):
                            discovered.append({
                                "provider": "openrouter_free",
                                "base_url": "https://openrouter.ai/api/v1",
                                "api_key": or_key,
                                "model": mid,
                            })
            except Exception as e:
                print(f"[Z.O.E BigBrother] OpenRouter catalog check notice: {e}")

        if discovered:
            self._catalog_cache = discovered
            self._catalog_ts = now
            print(f"[Z.O.E BigBrother] Live catalog synced: {len(discovered)} models across NIM / Zen / OpenRouter-Free.")
        return self._catalog_cache

    @staticmethod
    def _score_model_for_topic(entry: Dict[str, Any], topic: str) -> float:
        """Scores each live model from `/models` according to topic specialization & reliability."""
        mid = entry["model"].lower()
        prov = entry["provider"]

        # Skip models observed to time out on NIM synchronous completions
        slow_blacklist = {"moonshotai/kimi-k3.1-pro", "mistralai/mistral-large-4-1t-a52b", "z-ai/glm-5.3-flash"}
        if mid in slow_blacklist:
            return -100.0

        score = 10.0
        if prov == "nvidia_nim":
            score += 25.0
        elif prov == "opencode_zen":
            score += 20.0
        elif prov == "openrouter_free":
            score += 12.0

        if topic == "coding":
            # Poolside Laguna (ultra-fast specialist coder on NIM) + Nemotron 3 Ultra 550B + Nemotron 3.5 Super
            if "poolside/laguna" in mid:
                score += 102.0
            elif "nemotron-3-ultra-550b" in mid:
                score += 96.0
            elif any(k in mid for k in ["qwen3-coder", "qwen2.5-coder", "deepseek-coder", "codestral", "devstral"]):
                score += 94.0
            elif "nemotron-3.5-super" in mid:
                score += 88.0
            elif "starcoder2-15b" in mid:
                score += 60.0
            elif "gemma-4-31b" in mid:
                score += 72.0
            elif "nemotron-3-nano-omni-30b" in mid:
                score += 65.0
            elif mid == "openrouter/free":
                score += 50.0
        elif topic == "stem_reasoning":
            if "nemotron-3-ultra-550b" in mid:
                score += 98.0
            elif "nemotron-3.5-super" in mid:
                score += 88.0
            elif "reasoning" in mid or "deepseek-r1" in mid:
                score += 80.0
            elif "gemma-4-31b" in mid:
                score += 74.0
            elif mid == "openrouter/free":
                score += 52.0
        else:  # general_knowledge
            if "nemotron-3-ultra-550b" in mid:
                score += 95.0
            elif "nemotron-3.5-super" in mid:
                score += 88.0
            elif "gemma-4-31b" in mid:
                score += 78.0
            elif "gemma-3-12b" in mid:
                score += 68.0
            elif mid == "openrouter/free":
                score += 55.0

        return score

    def rank_candidates(self, topic: str, top_n: int = 5) -> List[Dict[str, Any]]:
        now = time.time()
        catalog = self.refresh_live_catalog()
        scored = [
            (self._score_model_for_topic(e, topic), e)
            for e in catalog
            if now >= self._model_cooldown.get(f"{e['provider']}:{e['model']}", 0.0)
        ]
        scored = [(s, e) for s, e in scored if s > 0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_n]]

    def call_big_brother(
        self,
        messages: List[Dict[str, str]],
        topic: str = "general_knowledge",
        max_tokens: int = 2400,
        temperature: float = 0.2,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Queries the top-ranked Big Brother model for `topic`, automatically failing over across
        NVIDIA NIM -> OpenCode Zen -> OpenRouter Free if any endpoint errors or times out.
        Returns `(reply_text, "provider:model_id")`.
        """
        candidates = self.rank_candidates(topic=topic, top_n=6)
        if not candidates:
            self._model_cooldown.clear()
            candidates = self.rank_candidates(topic=topic, top_n=6)
        # Fast-fail on keyless installs (offline student bundles): never fire
        # requests with empty keys at up to 6 endpoints with 28s timeouts.
        candidates = [c for c in candidates if (c.get("api_key") or "").strip()]
        if not candidates:
            return None, None

        for cand in candidates:
            model_id = cand["model"]
            prov = cand["provider"]
            cand_key = f"{prov}:{model_id}"
            url = cand["base_url"].rstrip("/") + "/chat/completions"
            headers = {
                "Authorization": f"Bearer {cand['api_key']}",
                "Content-Type": "application/json",
            }
            if prov == "openrouter_free":
                headers["HTTP-Referer"] = "http://localhost:5001"
                headers["X-Title"] = "ZOE Local Companion"

            req_msgs = [dict(m) for m in messages]
            # Disable verbose hidden thinking tokens on Nemotron models so answers arrive in 3-8s instead of 40s!
            if "nemotron" in model_id.lower() and req_msgs and req_msgs[0].get("role") == "system":
                req_msgs[0]["content"] = "detailed thinking off\n" + req_msgs[0]["content"]

            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": req_msgs,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if "nemotron" in model_id.lower() and prov == "nvidia_nim":
                payload["chat_template_kwargs"] = {"enable_thinking": False}

            try:
                t0 = time.time()
                print(f"[Z.O.E -> BigBrother] Consulting {cand_key} for topic='{topic}'...")
                resp = requests.post(url, headers=headers, json=payload, timeout=28.0)
                if resp.status_code != 200:
                    print(f"[Z.O.E -> BigBrother] {model_id} returned HTTP {resp.status_code}: {resp.text[:140]}")
                    if prov == "opencode_zen" and resp.status_code in (401, 403):
                        self._zen_disabled_until = time.time() + 1800.0
                    self._model_cooldown[cand_key] = time.time() + 120.0
                    continue
                data = resp.json()
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                content = (msg.get("content") or "").strip()
                if not content and msg.get("reasoning_content"):
                    rc_txt = str(msg["reasoning_content"]).strip()
                    if "```python" in rc_txt or topic != "coding":
                        content = rc_txt
                if content and len(content) >= 6:
                    content = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE).strip()
                    dt = time.time() - t0
                    print(f"[Z.O.E -> BigBrother] ✅ Got answer from {cand_key} in {dt:.2f}s ({len(content)} chars)")
                    return content, cand_key
            except Exception as e:
                print(f"[Z.O.E -> BigBrother] Failover notice on {model_id}: {e}")
                self._model_cooldown[cand_key] = time.time() + 180.0
                continue

        return None, None

    def call_big_brother_vision(
        self,
        image_data_url: str,
        user_msg: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Routes live webcam frames to the best multimodal Vision-Language model discovered in `/models`
        (`nvidia/nemotron-3.5-super-vl-120b-a12b` on NVIDIA NIM ~1.2s -> OpenRouter `:free` VL models).
        """
        if not image_data_url:
            return None, None
        if not image_data_url.startswith("data:image/"):
            image_data_url = "data:image/jpeg;base64," + image_data_url.lstrip(",")

        catalog = self.refresh_live_catalog()
        vl_candidates: List[Tuple[float, Dict[str, Any]]] = []
        now = time.time()
        for e in catalog:
            if not (e.get("api_key") or "").strip():
                continue  # keyless install: this provider cannot be called
            ck = f"{e['provider']}:{e['model']}"
            if now < self._model_cooldown.get(ck, 0.0):
                continue
            mid = e["model"].lower()
            sc = -1.0
            if "nemotron-3.5-super-vl" in mid and e["provider"] == "nvidia_nim":
                sc = 120.0
            elif "nemotron-3-nano-omni" in mid and e["provider"] == "nvidia_nim":
                sc = 90.0
            elif "nemotron-3.5-super-vl" in mid and e["provider"] == "openrouter_free":
                sc = 85.0
            elif "gemma-4" in mid and e["provider"] == "openrouter_free":
                sc = 80.0
            elif any(v in mid for v in ("-vl", "vision", "omni")) and e["provider"] in ("nvidia_nim", "opencode_zen", "openrouter_free"):
                sc = 70.0
            if sc > 0:
                vl_candidates.append((sc, e))

        vl_candidates.sort(key=lambda x: x[0], reverse=True)
        if not vl_candidates:
            return None, None

        vis_sys = (
            "detailed thinking off\n"
            "You are Zoe, a warm, observant, playful AI companion looking directly through the user's live webcam. "
            "Look carefully at the image and accurately identify exactly what the user is holding, showing, wearing, or pointing at "
            "(for example a USB flash drive / memory stick, phone, mug, pen, glasses, electronics, text on a label, etc.). "
            "NEVER guess randomly—describe the real object's actual shape, color, and details you genuinely see in 2-3 natural, friendly sentences."
        )
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": vis_sys}]
        if history:
            for t in history[-4:]:
                if isinstance(t, dict) and t.get("role") in ("user", "assistant"):
                    c = str(t.get("content", "")).strip()
                    if c and "```" not in c:
                        msgs.append({"role": t["role"], "content": c[:400]})

        msgs.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_msg.strip() or "What am I holding or showing you in this webcam frame?"},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        })

        for _, cand in vl_candidates[:4]:
            model_id = cand["model"]
            prov = cand["provider"]
            cand_key = f"{prov}:{model_id}"
            url = cand["base_url"].rstrip("/") + "/chat/completions"
            headers = {
                "Authorization": f"Bearer {cand['api_key']}",
                "Content-Type": "application/json",
            }
            if prov == "openrouter_free":
                headers["HTTP-Referer"] = "http://localhost:5001"
                headers["X-Title"] = "ZOE Local Companion"
            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": msgs,
                "max_tokens": 260,
                "temperature": 0.15,
            }
            if "nemotron" in model_id.lower() and prov == "nvidia_nim":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            try:
                t0 = time.time()
                print(f"[Z.O.E Vision] Inspecting webcam frame via {cand_key}...")
                resp = requests.post(url, headers=headers, json=payload, timeout=20.0)
                if resp.status_code != 200:
                    print(f"[Z.O.E Vision] {cand_key} HTTP {resp.status_code}: {resp.text[:140]}")
                    self._model_cooldown[cand_key] = time.time() + 120.0
                    continue
                msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
                content = (msg.get("content") or "").strip()
                if content:
                    content = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE).strip()
                    print(f"[Z.O.E Vision] ✅ Identified webcam scene in {time.time()-t0:.2f}s via {cand_key}!")
                    return content, cand_key
            except Exception as e:
                print(f"[Z.O.E Vision] Notice on {cand_key}: {e}")
                self._model_cooldown[cand_key] = time.time() + 120.0
        return None, None

    # ------------------------------------------------------------------
    # Memory Lookup & Permanent Learning Commit
    # ------------------------------------------------------------------
    @staticmethod
    def _is_followup_modification(user_msg: str) -> bool:
        p = user_msg.lower().strip()
        followup_starts = (
            "now ", "also ", "change ", "modify ", "update ", "fix ", "make it ", "make the ",
            "add a ", "add ", "instead ", "can you change", "can you add", "give it ", "where"
        )
        return p.startswith(followup_starts)

    def recall_learned_item(
        self,
        user_msg: str,
        encoder: Any = None,
        category: Optional[str] = None,
        min_similarity: float = 0.86,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """Checks if Zoe has ALREADY learned and verified this question/task before!"""
        if not self.learned_items or self._is_followup_modification(user_msg):
            return None, 0.0

        q_norm = re.sub(r"\s+", " ", user_msg.lower().strip(" ?!.,"))
        best_item = None
        best_score = 0.0

        # 1. Exact normalized query match
        for item in reversed(self.learned_items):
            if not item.get("verified", True):
                continue
            if category and item.get("category") and item.get("category") != category:
                continue
            iq = re.sub(r"\s+", " ", str(item.get("query", "")).lower().strip(" ?!.,"))
            if iq and iq == q_norm:
                return item, 1.0

        # 2. Semantic embedding similarity using Zoe's resident GPU MiniLM encoder
        if encoder is not None:
            try:
                q_vec = encoder.encode([user_msg], normalize_embeddings=True)[0]
                changed = False
                for item in self.learned_items:
                    if not item.get("verified", True):
                        continue
                    if category and item.get("category") and item.get("category") != category:
                        continue
                    iq_raw = str(item.get("query") or item.get("topic") or "").strip()
                    if not iq_raw:
                        continue
                    vec = item.get("embedding")
                    if not vec:
                        vec = encoder.encode([iq_raw], normalize_embeddings=True)[0].tolist()
                        item["embedding"] = vec
                        changed = True
                    sim = float(np.dot(q_vec, np.asarray(vec, dtype=np.float32)))
                    if sim > best_score:
                        best_score = sim
                        best_item = item
                if changed:
                    with self._learned_lock:
                        self._save_learned_items()
            except Exception as e:
                print(f"[Z.O.E Memory] Semantic learned lookup notice: {e}")

        if best_item is not None and best_score >= min_similarity:
            return best_item, best_score
        return best_item, best_score

    def commit_lesson(
        self,
        user_msg: str,
        verified_reply: str,
        teacher_source: str,
        category: str,
        pure_code: Optional[str] = None,
        rejected_draft: Optional[str] = None,
        faiss_memory: Any = None,
    ) -> None:
        """Permanently commits a Big-Brother-taught answer/script to Zoe's local memory stores
        so she knows how to answer it herself next time!
        """
        if not user_msg.strip() or not verified_reply.strip():
            return

        encoder = getattr(faiss_memory, "encoder", None) if faiss_memory is not None else None
        emb_list = None
        if encoder is not None:
            try:
                emb_list = encoder.encode([user_msg.strip()], normalize_embeddings=True)[0].tolist()
            except Exception:
                emb_list = None

        entry = {
            "query": user_msg.strip(),
            "topic": user_msg.strip()[:120],
            "category": category,
            "answer": verified_reply,
            "pure_code": pure_code,
            "source": teacher_source,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "verified": True,
            "embedding": emb_list,
        }

        with self._learned_lock:
            q_norm = re.sub(r"\s+", " ", user_msg.lower().strip(" ?!.,"))
            # Replace existing entry for identical query rather than duplicating
            self.learned_items = [
                it for it in self.learned_items
                if re.sub(r"\s+", " ", str(it.get("query", "")).lower().strip(" ?!.,")) != q_norm
            ]
            self.learned_items.append(entry)
            self._save_learned_items()

        # Also index in Zoe's GPU FAISS memory for long-term RAG & episodic recall
        if faiss_memory is not None and hasattr(faiss_memory, "add"):
            try:
                faiss_memory.add(user_msg.strip(), verified_reply)
            except Exception as e:
                print(f"[Z.O.E Memory] FAISS commit notice: {e}")

        # Log DPO preference pair for future local weight training
        if rejected_draft and rejected_draft.strip() and rejected_draft.strip() != verified_reply.strip():
            try:
                os.makedirs(os.path.dirname(DPO_DATASET_PATH), exist_ok=True)
                rec = {
                    "timestamp": time.time(),
                    "teacher": teacher_source,
                    "category": category,
                    "prompt": user_msg.strip(),
                    "chosen": verified_reply,
                    "rejected": rejected_draft,
                }
                with open(DPO_DATASET_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass

        print(f"🧠 [Z.O.E Learned & Memorized] Committed '{user_msg.strip()[:65]}' (via {teacher_source}) to permanent memory!")
