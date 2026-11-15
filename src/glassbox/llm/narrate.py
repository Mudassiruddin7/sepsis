"""Ask an LLM to write the clinician-facing explanation from the tool's structured facts, and verify the narrator really works at run time.

Two interchangeable backends:

* ``local_hf`` (default, FREE): an open-weight chat model run on this machine with Hugging Face ``transformers``.  No key, no account,
  no usage fee, and no patient-level value ever leaves the computer.  Greedy decoding, so the same prompt gives the same text.
* ``anthropic`` (optional, paid API): kept for anyone who has a key.  Credentials are resolved by the SDK, never read from disk here.

Common rules for both:
* Nothing is assumed to work: ``probe`` makes a real request (local: loads the model and generates a word) and records the outcome.  If it
  fails, the live check is reported as NOT RUN with the reason; no text is ever simulated.
* Only de-identified evidence values are given to the narrator (see ``facts.py``).
* Every raw output is appended to an audit cache (JSONL: model, prompt, text, usage, time) so results can be re-checked without
  re-running the model, and so the order "frozen config -> first LLM output" can be verified.
* Refusals/truncations are recorded as their own outcomes.  No silent model fallback: it would change which narrator the results describe.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from ..config import LLMCfg

SYSTEM = (
    "You write one short note, shown to ICU clinicians next to a sepsis alert, explaining why the alert fired. "
    "You are given facts produced by a risk model. Use ONLY those facts.\n"
    "Rules: (1) mention every listed item, in the order given, copying its value and unit exactly as written; "
    "(2) say that these items raised the risk (the model lists only items that raised it); "
    "(3) state the risk and the alert threshold exactly as given; "
    "(4) do not mention any other finding, value, diagnosis or cause, and do not give advice or recommendations; "
    "(5) write 2 to 3 plain sentences, no lists, no markdown.")


def user_prompt(facts: dict) -> str:
    lines = [f"Sepsis risk: {facts['risk_pct']}% (alert threshold: {facts['threshold_pct']}%)",
             "Items the model says raised the risk, most important first:"]
    for i, it in enumerate(facts["items"], 1):
        if it["name"] == "Gender":
            lines.append(f"{i}. {it['phrase']} = {it['sex']}")
        elif it["value"] is None:
            lines.append(f"{i}. {it['phrase']}: not measured in the last 24 hours")
        else:
            lines.append(f"{i}. {it['phrase']} = {it['value']} {it['unit']}".rstrip())
    return "\n".join(lines)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize(msg: str) -> str:
    """Error text safe to store: mask anything that looks like a key, truncate."""
    return re.sub(r"sk-ant-[A-Za-z0-9_\-]+", "sk-ant-***", str(msg))[:240]


def classify_error(exc: Exception) -> str:
    code = getattr(exc, "status_code", None)
    name = type(exc).__name__
    msg = str(exc).lower()
    if code == 401 or "authenticationerror" in name.lower():
        return "credentials_invalid"
    if code == 403:
        return "permission_denied"
    if code == 404:
        return "model_not_available"
    if code == 429:
        return "rate_limited"
    if isinstance(code, int) and code >= 500:
        return f"api_error_{code}"
    if "out of memory" in msg or isinstance(exc, MemoryError):
        return "out_of_memory"
    if isinstance(exc, ImportError):
        return "not_installed"
    if "connection" in name.lower() or "timeout" in name.lower():
        return "network_error"
    if isinstance(exc, TypeError) and ("authentication" in msg or "api_key" in msg or "auth_token" in msg):
        return "credentials_missing"
    if "api_key" in msg or "auth_token" in msg or "could not resolve authentication" in msg:
        return "credentials_missing"
    if isinstance(exc, OSError):
        return "model_unavailable"
    return f"error_{name}"


# ----------------------------------------------------------------------------------------------- local (free)
class LocalHFBackend:
    """Open-weight chat model on this machine (Hugging Face transformers).  Free, offline after the first download."""

    name = "local_hf"

    def __init__(self, cfg: LLMCfg):
        self.cfg = cfg
        self._tok = self._model = self._id = None
        self.info: dict = {}

    def _load(self, model_id: str) -> None:
        if self._id == model_id:
            return
        import torch
        import transformers

        t0 = time.time()
        rev = self.cfg.revisions.get(model_id)          # None -> latest (then the commit actually used is recorded below)
        tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=rev)      # trust_remote_code stays False: weights + data only
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dev = self.cfg.device if self.cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if dev == "cuda" else torch.float32
        model = transformers.AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=dtype)
        model.to(dev).eval()
        eos = model.generation_config.eos_token_id
        self._eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
        self._tok, self._model, self._id, self._dev = tok, model, model_id, dev
        self.info = {"device": dev, "dtype": str(dtype).replace("torch.", ""), "torch": torch.__version__, "transformers": transformers.__version__,
                     "revision": getattr(model.config, "_commit_hash", None), "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6),
                     "load_s": round(time.time() - t0, 1)}

    def generate_batch(self, model_id: str, system: str, users: list[str]) -> list[dict]:
        import torch

        self._load(model_id)
        gc = copy.deepcopy(self._model.generation_config)
        gc.do_sample, gc.temperature, gc.top_p, gc.top_k, gc.repetition_penalty = False, None, None, None, 1.0   # greedy; no penalty on repeated numbers
        gc.max_new_tokens = self.cfg.max_new_tokens
        gc.pad_token_id = self._tok.pad_token_id
        prompts = [self._tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": u}], tokenize=False,
                                                 add_generation_prompt=True) for u in users]
        out, bs, t0 = [], max(1, self.cfg.batch_size), time.time()
        bos = self._tok.bos_token
        add_special = not (bos and prompts[0].startswith(bos))      # some chat templates already write the BOS token
        for b in range(0, len(prompts), bs):
            enc = self._tok(prompts[b:b + bs], return_tensors="pt", padding=True, add_special_tokens=add_special).to(self._dev)
            with torch.inference_mode():
                gen = self._model.generate(**enc, generation_config=gc)
            new = gen[:, enc["input_ids"].shape[1]:]
            for row, n_in in zip(new, enc["attention_mask"].sum(1)):
                ids = row.tolist()
                cut = next((i for i, t in enumerate(ids) if t in self._eos), None)
                body = ids if cut is None else ids[:cut]
                out.append({"text": self._tok.decode(body, skip_special_tokens=True).strip(), "stop_reason": "max_tokens" if cut is None else "end_turn",
                            "usage": {"input_tokens": int(n_in), "output_tokens": len(body)}, "request_id": None, "model_returned": model_id})
            print(f"[local_hf] {model_id}: {min(b + bs, len(prompts))}/{len(prompts)} notes generated ({time.time() - t0:.0f}s)", flush=True)
        return out

    def probe(self, model_id: str) -> dict:
        t0 = time.time()
        out = {"backend": self.name, "model": model_id, "checked_at": now_utc()}
        try:
            r = self.generate_batch(model_id, "Reply with exactly one word.", ["Say OK."])[0]
            out.update(status="ok", reply=r["text"][:20], **self.info, latency_s=round(time.time() - t0, 1))
        except Exception as e:                  # noqa: BLE001 - classification is the point
            out.update(status=classify_error(e), detail=sanitize(e), latency_s=round(time.time() - t0, 1))
        return out


# --------------------------------------------------------------------------------------- Anthropic (optional, paid)
def _default_client(cfg: LLMCfg, max_retries: int, timeout: float):
    import anthropic

    return anthropic.Anthropic(max_retries=max_retries, timeout=timeout)    # resolves credentials the SDK's own way


def _request_kwargs(model: str, cfg: LLMCfg, system: str, user: str, max_tokens: int) -> dict:
    kw = dict(model=model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}])
    if "haiku" in model:                       # older tier: sampling is settable, `effort` is not supported
        kw["temperature"] = 0
    else:                                      # Opus/Sonnet 5.x: sampling parameters are rejected; effort is the control
        kw["output_config"] = {"effort": cfg.effort}
    return kw


def _text(resp) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


def _rid(resp):
    return getattr(resp, "_request_id", None) or getattr(resp, "id", None)


def probe(model: str, cfg: LLMCfg, client_factory: Callable | None = None) -> dict:
    """Anthropic: real minimal request.  Returns {"status": "ok" | <reason>, ...}; never raises, never includes credentials."""
    t0 = time.time()
    out = {"backend": "anthropic", "model": model, "checked_at": now_utc()}
    try:
        client = (client_factory or (lambda: _default_client(cfg, 0, cfg.probe_timeout_s)))()
        resp = client.messages.create(**_request_kwargs(model, cfg, "Reply with exactly one word.", "Say OK.", 400))
        out.update(status="ok", model_returned=getattr(resp, "model", None), request_id=_rid(resp), stop_reason=resp.stop_reason,
                   reply=_text(resp)[:20], latency_s=round(time.time() - t0, 2),
                   usage={"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens})
    except Exception as e:                      # noqa: BLE001
        out.update(status=classify_error(e), detail=sanitize(e), latency_s=round(time.time() - t0, 2))
    return out


# --------------------------------------------------------------------------------------------------- narrator
class Narrator:
    def __init__(self, cfg: LLMCfg, cache_path: Path, client_factory: Callable | None = None, backend: LocalHFBackend | None = None):
        self.cfg, self.path, self.backend = cfg, Path(cache_path), backend
        self.backend_name = backend.name if backend is not None else "anthropic"
        self._factory = client_factory or (lambda: _default_client(cfg, 2, cfg.request_timeout_s))
        self._client = None
        self._lock = threading.Lock()
        self.cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec

    def key(self, model: str, user: str) -> str:
        """Everything that can change the text goes into the key, so a changed setting can never be served stale output."""
        if self.backend is not None:
            gen = f"rev={self.cfg.revisions.get(model)};max_new={self.cfg.max_new_tokens};greedy"
        else:
            gen = f"effort={self.cfg.effort};max={self.cfg.max_tokens}"
        return hashlib.sha256(f"{self.backend_name}\n{model}\n{gen}\n{SYSTEM}\n{user}".encode()).hexdigest()

    def first_call_ts(self) -> str | None:
        ts = [r["ts"] for r in self.cache.values() if r.get("outcome") != "error"]
        return min(ts) if ts else None

    def _store(self, rec: dict) -> None:
        with self._lock:
            self.cache[rec["key"]] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def narrate_one(self, model: str, facts: dict) -> dict:
        if self.backend is not None:
            return self.narrate_many(model, [facts])[0]
        user = user_prompt(facts)
        k = self.key(model, user)
        if k in self.cache:
            return {**self.cache[k], "from_cache": True}
        rec = {"key": k, "model": model, "backend": "anthropic", "ts": now_utc(), "prompt": user}
        try:
            if self._client is None:
                self._client = self._factory()
            resp = self._client.messages.create(**_request_kwargs(model, self.cfg, SYSTEM, user, self.cfg.max_tokens))
            text = _text(resp)
            outcome = ("refused" if resp.stop_reason == "refusal" else "truncated" if resp.stop_reason == "max_tokens"
                       else "empty" if not text else "ok")
            rec.update(text=text, outcome=outcome, stop_reason=resp.stop_reason, request_id=_rid(resp),
                       model_returned=getattr(resp, "model", None),
                       usage={"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens})
        except Exception as e:                  # noqa: BLE001
            rec.update(text="", outcome="error", error=classify_error(e), detail=sanitize(e))
        if rec["outcome"] != "error":           # errors are not cached, so a rerun retries them
            self._store(rec)
        return {**rec, "from_cache": False}

    def narrate_many(self, model: str, facts_list: list[dict]) -> list[dict]:
        if self.backend is None:
            with ThreadPoolExecutor(max(1, self.cfg.workers)) as ex:
                return list(ex.map(lambda f: self.narrate_one(model, f), facts_list))
        users = [user_prompt(f) for f in facts_list]
        keys = [self.key(model, u) for u in users]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        fresh: dict[int, dict] = {}
        if todo:
            try:
                gens = self.backend.generate_batch(model, SYSTEM, [users[i] for i in todo])
            except Exception as e:              # noqa: BLE001
                gens = [{"error": classify_error(e), "detail": sanitize(e)}] * len(todo)
            for i, g in zip(todo, gens):
                rec = {"key": keys[i], "model": model, "backend": self.backend_name, "ts": now_utc(), "prompt": users[i]}
                if "error" in g:
                    rec.update(text="", outcome="error", error=g["error"], detail=g["detail"])
                else:
                    rec.update(text=g["text"], outcome=("truncated" if g["stop_reason"] == "max_tokens" else "empty" if not g["text"] else "ok"),
                               stop_reason=g["stop_reason"], request_id=None, model_returned=g["model_returned"], usage=g["usage"])
                    self._store(rec)
                fresh[i] = {**rec, "from_cache": False}
        return [fresh[i] if i in fresh else {**self.cache[k], "from_cache": True} for i, k in enumerate(keys)]
