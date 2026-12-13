"""Provider-neutral chat client: a chain of model endpoints, disk cache, token ledger.

Several providers can be configured at once (for example Gemini, then Groq). A
call goes to the first endpoint that is ready; when an endpoint is rate limited
it cools down and the call moves to the next one; when an endpoint refuses the
key, the model name, or the request size, it is retired for the run. This keeps a
long run moving on free tiers without ever sending the same request to two
providers at once.

Only the standard library is used for HTTP, so the solution installs with no
SDKs. Answers are cached on disk by a hash of the prompt and images (not of the
endpoint), so an interrupted run resumes where it stopped and a finished run
replays byte for byte at zero cost. The ledger records each endpoint's own token
counts for the usage report.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# USD per million tokens (input, output) at list price, for the usage report only.
DEFAULT_PRICES = {
    "anthropic": (1.0, 5.0),
    "openai": (0.25, 2.0),
    "gemini": (0.30, 2.50),
    "groq": (0.11, 0.34),
}
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-5-mini",
    "gemini": "gemini-2.5-flash",
    "groq": "qwen/qwen3.8-27b",
}
KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}
DAILY = re.compile(r"per ?day|PerDay|RPD|TPD|daily", re.I)


class LLMError(RuntimeError):
    """Raised when no endpoint could answer; callers fall back to their deterministic path."""


class AccessDenied(LLMError):
    """401/403: the key or client is refused. The endpoint is retired for the run."""


class Unusable(LLMError):
    """400/404 or a request larger than the account's per-minute ceiling. Retired for the run."""


class RateLimited(Exception):
    def __init__(self, msg: str, wait_s: float, daily: bool) -> None:
        super().__init__(msg)
        self.wait_s = wait_s
        self.daily = daily


@dataclass
class Image:
    """One JPEG or PNG frame sent to a vision model, with a caption the model can cite."""

    data: bytes
    media_type: str
    caption: str


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failures: int = 0
    by_purpose: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class Endpoint:
    """One provider + model + key, with its own cooldown and ledger."""

    provider: str
    model: str
    key: str
    cooldown_until: float = 0.0
    retired: Optional[str] = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rate_limited: int = 0
    errors: int = 0
    too_large_at: Optional[int] = None  # smallest max_tokens the account rejected as over its per-minute ceiling

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"

    @property
    def supports_vision(self) -> bool:
        if self.provider == "groq":
            return any(k in self.model for k in ("qwen3.8", "muse-spark", "vision", "scout", "maverick"))
        if self.provider == "gemini" and self.model.startswith("gemma"):
            return "-1b" not in self.model
        return self.provider in ("anthropic", "openai", "gemini")

    @property
    def max_images(self) -> int:
        if self.provider == "gemini" and self.model.startswith("gemma"):
            return 4
        if self.provider == "groq":
            return 3 if "qwen" in self.model else 5
        return 8

    @property
    def reasoning_model(self) -> bool:
        return self.provider == "groq" and any(k in self.model for k in ("qwen", "muse-spark", "gpt-oss"))

    def prices(self) -> tuple[float, float]:
        pin, pout = DEFAULT_PRICES.get(self.provider, (0.0, 0.0))
        up = self.provider.upper()
        return (float(os.environ.get(f"{up}_PRICE_IN", os.environ.get("LLM_PRICE_IN", pin))),
                float(os.environ.get(f"{up}_PRICE_OUT", os.environ.get("LLM_PRICE_OUT", pout))))


def build_chain(provider: Optional[str] = None, model: Optional[str] = None) -> list[Endpoint]:
    """Endpoints from LLM_CHAIN ("gemini:gemini-2.5-flash,groq:qwen/qwen3.8-27b"), else every provider with a key."""
    spec = os.environ.get("LLM_CHAIN", "").strip()
    items: list[tuple[str, Optional[str]]] = []
    if provider:
        items = [(provider, model)]
    elif spec:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            p, _, m = part.partition(":")
            items.append((p.strip().lower(), m.strip() or None))
    elif os.environ.get("LLM_PROVIDER"):
        items = [(os.environ["LLM_PROVIDER"].lower(), os.environ.get("LLM_MODEL"))]
    else:
        items = [(p, None) for p in ("anthropic", "openai", "gemini", "groq") if os.environ.get(KEY_ENV[p])]
    chain: list[Endpoint] = []
    for p, m in items:
        key = os.environ.get(KEY_ENV.get(p, ""), "")
        if not key:
            continue
        m = m or os.environ.get(f"{p.upper()}_MODEL") or (os.environ.get("LLM_MODEL") if len(items) == 1 else None) or DEFAULT_MODELS.get(p)
        if m:
            chain.append(Endpoint(p, m, key))
    return chain


class LLM:
    """JSON-in, JSON-out client over a chain of endpoints."""

    def __init__(self, cache_dir: Path, provider: Optional[str] = None, model: Optional[str] = None,
                 offline: bool = False) -> None:
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.chain: list[Endpoint] = [] if offline else build_chain(provider, model)
        self.offline = offline or not self.chain
        self.usage = Usage()
        self.disabled_reason: Optional[str] = None
        self._lock = threading.Lock()
        self.max_wait_s = float(os.environ.get("LLM_MAX_WAIT_S", "900"))
        self.cache_only = False  # replay cached answers only; a miss falls back at once
        self.cached_tokens: dict[str, list[int]] = {}  # endpoint -> [calls, input, output] behind cache hits
        self.timeout = float(os.environ.get("LLM_TIMEOUT_S", "120"))

    # ------------------------------------------------------------ descriptors
    @property
    def available(self) -> bool:
        return self.cache_only or (not self.offline and any(e.retired is None for e in self.chain))

    @property
    def provider(self) -> Optional[str]:
        live = [e for e in self.chain if e.retired is None] or self.chain
        return live[0].provider if live else None

    @property
    def model(self) -> Optional[str]:
        live = [e for e in self.chain if e.retired is None] or self.chain
        return live[0].model if live else None

    def describe(self) -> str:
        return " -> ".join(e.name for e in self.chain) if self.chain else "none"

    @property
    def supports_vision(self) -> bool:
        return any(e.supports_vision and e.retired is None for e in self.chain)

    @property
    def max_images(self) -> int:
        caps = [e.max_images for e in self.chain if e.supports_vision and e.retired is None]
        return max(caps) if caps else 0

    def prices(self) -> tuple[float, float]:
        return self.chain[0].prices() if self.chain else (0.0, 0.0)

    def cost(self) -> float:
        total = 0.0
        for e in self.chain:
            pin, pout = e.prices()
            total += e.input_tokens / 1e6 * pin + e.output_tokens / 1e6 * pout
        return total

    # ----------------------------------------------------------------- public
    def ping_all(self) -> list[tuple[str, bool, str]]:
        """One tiny call per endpoint so bad keys or model names are retired in seconds."""
        out = []
        for e in self.chain:
            try:
                # Generous output room: thinking models spend tokens before answering, and a cut-off
                # ping answer is not a reason to drop a working model. Any successful HTTP reply passes.
                text, tin, tout = self._send(e, "Reply with JSON only.", 'Return {"ok": true}.', [], 300)
                self._record(e, "ping", tin, tout)
                out.append((e.name, True, "ok"))
            except RateLimited as r:
                e.cooldown_until = time.time() + r.wait_s
                out.append((e.name, True, f"rate limited now, cooling down {r.wait_s:.0f}s"))
            except Exception as ex:  # any other failure retires the endpoint
                e.retired = str(ex)[:300]
                out.append((e.name, False, e.retired))
        if not any(e.retired is None for e in self.chain):
            self.disabled_reason = "; ".join(f"{e.name}: {e.retired}" for e in self.chain)[:600]
        return out

    def json_call(self, system: str, user: str, purpose: str, images: Optional[list[Image]] = None,
                  max_tokens: int = 1500) -> dict[str, Any]:
        """Ask for one JSON object. Raises LLMError when no endpoint can answer."""
        if (self.offline or not self.chain) and not self.cache_only:
            raise LLMError("no LLM provider configured")
        images = images or []
        key = self._cache_key(system, user, images, max_tokens)
        cached = self._cache_get(key)
        if cached is None:
            # Earlier runs listed in-force limits in set order, which differs between processes.
            # Try the other orders of those small maps so answers already paid for are reused.
            for variant in order_variants(user):
                cached = self._cache_get(self._cache_key(system, variant, images, max_tokens))
                if cached is not None:
                    break
        if cached is not None:
            with self._lock:
                self.usage.cache_hits += 1
                self._bump(purpose, "cache_hits", 1)
                name = f"{cached.get('provider')}/{cached.get('model')}"
                t = self.cached_tokens.setdefault(name, [0, 0, 0])
                t[0] += 1
                t[1] += int(cached.get("input_tokens", 0))
                t[2] += int(cached.get("output_tokens", 0))
            return cached["parsed"]
        if self.cache_only:
            self._fail(purpose)
            raise LLMError(f"{purpose}: not in cache (cache-only run)")
        deadline = time.time() + self.max_wait_s
        errors: dict[str, int] = {}
        last = "no endpoint tried"
        while True:
            pool = [e for e in self.chain if e.retired is None and (not images or e.supports_vision)
                    and (e.too_large_at is None or max_tokens < e.too_large_at)]
            if not pool:
                self._fail(purpose)
                raise LLMError(f"{purpose}: no usable endpoint ({last})")
            now = time.time()
            ready = [e for e in pool if e.cooldown_until <= now and errors.get(e.name, 0) < 2]
            if not ready:
                waits = [e.cooldown_until for e in pool if errors.get(e.name, 0) < 2]
                if not waits:
                    self._fail(purpose)
                    raise LLMError(f"{purpose}: every endpoint failed ({last})")
                nxt = min(waits)
                if nxt > deadline:
                    self._fail(purpose)
                    raise LLMError(f"{purpose}: all endpoints cooling down past the wait limit ({last})")
                time.sleep(max(0.5, nxt - now))
                continue
            e = ready[0]
            imgs = subsample(images, e.max_images) if images else []
            try:
                text, tin, tout = self._send(e, system, user, imgs, max_tokens)
                parsed = parse_json_object(text)
            except AccessDenied as ex:
                e.retired = f"access denied: {str(ex)[:240]}"
                last = f"{e.name} {e.retired}"
                continue
            except Unusable as ex:
                if "per-minute ceiling" in str(ex):
                    # Smaller requests may still fit, so only skip this endpoint for requests this large.
                    e.too_large_at = min(e.too_large_at or max_tokens, max_tokens)
                    last = f"{e.name} request too large for its per-minute ceiling"
                    continue
                e.retired = f"unusable: {str(ex)[:240]}"
                last = f"{e.name} {e.retired}"
                continue
            except RateLimited as r:
                with self._lock:
                    e.rate_limited += 1
                if r.daily:
                    e.retired = f"daily quota exhausted: {str(r)[:200]}"
                else:
                    e.cooldown_until = time.time() + r.wait_s
                last = f"{e.name} rate limited"
                continue
            except (LLMError, ValueError, KeyError, IndexError, urllib.error.URLError, TimeoutError, OSError) as ex:
                with self._lock:
                    e.errors += 1
                errors[e.name] = errors.get(e.name, 0) + 1
                e.cooldown_until = time.time() + 3.0
                last = f"{e.name} {type(ex).__name__}: {str(ex)[:160]}"
                continue
            self._record(e, purpose, tin, tout)
            self._cache_put(key, {"parsed": parsed, "raw": text, "provider": e.provider, "model": e.model,
                                  "purpose": purpose, "input_tokens": tin, "output_tokens": tout})
            return parsed

    # -------------------------------------------------------------- internals
    def _record(self, e: Endpoint, purpose: str, tin: int, tout: int) -> None:
        with self._lock:
            e.calls += 1
            e.input_tokens += tin
            e.output_tokens += tout
            self.usage.calls += 1
            self.usage.input_tokens += tin
            self.usage.output_tokens += tout
            self._bump(purpose, "calls", 1)
            self._bump(purpose, "input_tokens", tin)
            self._bump(purpose, "output_tokens", tout)

    def _fail(self, purpose: str) -> None:
        with self._lock:
            self.usage.failures += 1
            self._bump(purpose, "failures", 1)
        if not any(e.retired is None for e in self.chain):
            self.disabled_reason = "; ".join(f"{e.name}: {e.retired}" for e in self.chain)[:600]

    def _bump(self, purpose: str, name: str, n: int) -> None:
        d = self.usage.by_purpose.setdefault(purpose, {})
        d[name] = d.get(name, 0) + n

    @staticmethod
    def _cache_key(system: str, user: str, images: list[Image], max_tokens: int) -> str:
        h = hashlib.sha256()
        for part in (system, user, str(max_tokens)):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        for im in images:
            h.update(hashlib.sha256(im.data).digest())
            h.update(im.caption.encode("utf-8"))
        return h.hexdigest()

    def _cache_get(self, key: str) -> Optional[dict]:
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def _cache_put(self, key: str, value: dict) -> None:
        p = self.cache_dir / f"{key}.json"
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def _post(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"content-type": "application/json", "accept": "application/json",
                     # Some provider edges (Cloudflare) reject the default Python-urllib agent with 403/1010.
                     "user-agent": "orchestrate-campaign-agent/1.0 (+python)", **headers})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:600]
            if e.code == 429:
                if "Request too large" in body:
                    raise Unusable(f"HTTP 429 request larger than the per-minute ceiling: {body}") from e
                try:
                    wait = float(e.headers.get("retry-after") or 0)
                except (TypeError, ValueError):
                    wait = 0.0
                m = re.search(r"retry in ([\d.]+)s|try again in ([\d.]+)s", body, re.I)
                if m and not wait:
                    wait = float(m.group(1) or m.group(2))
                raise RateLimited(f"HTTP 429: {body}", min(600.0, max(wait, 10.0)), bool(DAILY.search(body))) from e
            if e.code in (401, 403):
                raise AccessDenied(f"HTTP {e.code}: {body}") from e
            if e.code == 400 and re.search(r"failed_generation|tool_use_failed|Failed to validate JSON|json_validate_failed", body):
                # The model produced a bad answer for this request; the endpoint itself is fine.
                raise LLMError(f"HTTP 400 bad generation: {body[:200]}") from e
            if e.code in (400, 404):
                raise Unusable(f"HTTP {e.code}: {body}") from e
            raise urllib.error.URLError(f"HTTP {e.code}: {body}") from e

    def _send(self, e: Endpoint, system: str, user: str, images: list[Image], max_tokens: int) -> tuple[str, int, int]:
        if e.provider == "anthropic":
            content: list[dict] = []
            for im in images:
                content.append({"type": "text", "text": im.caption})
                content.append({"type": "image", "source": {"type": "base64", "media_type": im.media_type,
                                                            "data": base64.b64encode(im.data).decode()}})
            content.append({"type": "text", "text": user})
            data = self._post(os.environ.get("ANTHROPIC_API_URL", "https://api.anthropic.com/v1/messages"),
                              {"model": e.model, "max_tokens": max_tokens, "temperature": 0, "system": system,
                               "messages": [{"role": "user", "content": content}]},
                              {"x-api-key": e.key, "anthropic-version": "2023-06-01"})
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            u = data.get("usage", {})
            return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
        if e.provider in ("openai", "groq"):
            parts: list[dict] = []
            for im in images:
                parts.append({"type": "text", "text": im.caption})
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:{im.media_type};base64,{base64.b64encode(im.data).decode()}"}})
            parts.append({"type": "text", "text": user})
            url = ("https://api.openai.com/v1/chat/completions" if e.provider == "openai"
                   else "https://api.groq.com/openai/v1/chat/completions")
            payload: dict[str, Any] = {"model": e.model, "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": parts if images else user}],
                "response_format": {"type": "json_object"}}
            if e.provider == "openai":
                payload["max_completion_tokens"] = max_tokens * 4  # reasoning models spend hidden tokens
            else:
                payload["temperature"] = 0
                cap = int(os.environ.get("GROQ_MAX_OUTPUT_TOKENS", "100000"))
                if e.reasoning_model:
                    effort = os.environ.get("LLM_REASONING_EFFORT", "none")
                    if ("muse-spark" in e.model or "gpt-oss" in e.model) and effort == "none":
                        effort = "low"  # these models have no "none" setting
                    payload["reasoning_effort"] = effort
                    if "gpt-oss" not in e.model:
                        payload["reasoning_format"] = "hidden"
                    payload["max_completion_tokens"] = min(cap, max_tokens if effort == "none" else max_tokens * 4)
                else:
                    payload["max_tokens"] = min(cap, max_tokens)
            data = self._post(url, payload, {"authorization": f"Bearer {e.key}"})
            text = data["choices"][0]["message"].get("content") or ""
            u = data.get("usage", {})
            return text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        if e.provider == "gemini":
            parts = []
            for im in images:
                parts.append({"text": im.caption})
                parts.append({"inline_data": {"mime_type": im.media_type, "data": base64.b64encode(im.data).decode()}})
            parts.append({"text": user})
            gemma = e.model.startswith("gemma")
            gen: dict[str, Any] = {"temperature": 0, "maxOutputTokens": max_tokens * (2 if gemma else 4)}
            body: dict[str, Any] = {"generationConfig": gen}
            if gemma:
                # Gemma on the Gemini API takes neither a system instruction nor JSON mode, so the
                # instructions go first in the user turn and the JSON is parsed from plain text.
                parts.insert(0, {"text": f"INSTRUCTIONS\n{system}\n\nAnswer with one JSON object only.\n"})
            else:
                gen["responseMimeType"] = "application/json"
                body["systemInstruction"] = {"parts": [{"text": system}]}
                if os.environ.get("GEMINI_THINKING_BUDGET"):
                    gen["thinkingConfig"] = {"thinkingBudget": int(os.environ["GEMINI_THINKING_BUDGET"])}
            body["contents"] = [{"role": "user", "parts": parts}]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{e.model}:generateContent"
            data = self._post(url, body, {"x-goog-api-key": e.key})
            cands = data.get("candidates") or []
            if not cands:
                raise LLMError(f"gemini returned no candidates: {str(data)[:300]}")
            text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
            u = data.get("usageMetadata", {})
            return text, int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0))
        raise Unusable(f"unknown provider {e.provider}")


_IN_FORCE = re.compile(r'"in_force_by_ad": \{([^{}]*)\}')


def order_variants(user: str, limit: int = 128) -> list[str]:
    """Same prompt with each in_force_by_ad map's entries in every other order (bounded)."""
    from itertools import permutations, product
    spans = [(m.start(1), m.end(1), m.group(1)) for m in _IN_FORCE.finditer(user)]
    options = []
    for _, _, body in spans:
        items = [x for x in body.split(", ") if x]
        perms = list(permutations(items)) if 1 < len(items) <= 4 else [tuple(items)]
        options.append([", ".join(p) for p in perms])
    if not spans or all(len(o) == 1 for o in options):
        return []
    out = []
    for combo in product(*options):
        parts, last = [], 0
        for (a, b, _), text in zip(spans, combo):
            parts.append(user[last:a])
            parts.append(text)
            last = b
        parts.append(user[last:])
        v = "".join(parts)
        if v != user:
            out.append(v)
        if len(out) >= limit:
            break
    return out


def subsample(images: list[Image], k: int) -> list[Image]:
    """Keep k images spread across the list, so a 3-image cap still covers the start and end of a window."""
    if len(images) <= k:
        return images
    if k <= 1:
        return images[:1]
    idx = sorted({round(i * (len(images) - 1) / (k - 1)) for i in range(k)})
    return [images[i] for i in idx]


def detect_provider() -> Optional[str]:
    chain = build_chain()
    return chain[0].provider if chain else None


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a model answer, tolerating code fences and stray thinking text."""
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        v = json.loads(t)
        if isinstance(v, dict):
            return v
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(t[start:i + 1])
                        if isinstance(v, dict):
                            return v
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    raise ValueError(f"no JSON object in model answer: {text[:200]!r}")


def load_dotenv(path: Path) -> None:
    """Minimal .env reader so no extra package is needed. Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
