"""OpenRouter API client for LLM interactions and model capability detection."""

import json
import time
import os
import requests
from typing import Optional, Dict, Any, NamedTuple

# Cache for models API
_MODELS_CACHE = {"ts": 0.0, "by_slug": {}}


def get_models(api_key: str):
    """Fetch models list from OpenRouter. Returns JSON dict or None on error."""
    url = "https://openrouter.ai/api/v1/models"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.get(url, headers=headers, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching models: {e}")
        return None


def _load_models_index(api_key: str, ttl: float = 600.0):
    """Return mapping slug->set(supported_parameters), cached for ttl seconds."""
    now = time.time()
    if _MODELS_CACHE["by_slug"] and (now - _MODELS_CACHE["ts"] < ttl):
        return _MODELS_CACHE["by_slug"]
    data = get_models(api_key)
    by_slug = {}
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        for item in data["data"]:
            try:
                params = set(item.get("supported_parameters") or [])
                for key in (item.get("id"), item.get("canonical_slug")):
                    if key:
                        by_slug[str(key).lower()] = params
            except Exception:
                continue
    _MODELS_CACHE["by_slug"] = by_slug
    _MODELS_CACHE["ts"] = now
    return by_slug


def model_supports_reasoning(model_slug: str, api_key: str) -> bool:
    """Return True if the model advertises 'reasoning' (or legacy 'include_reasoning')."""
    idx = _load_models_index(api_key)
    params = idx.get(model_slug.lower())
    return bool(params and ("reasoning" in params or "include_reasoning" in params))


class CallMetadata(NamedTuple):
    """Metadata captured from an API call."""
    latency_ms: float
    retry_count: int
    http_status: int
    provider: Optional[str]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    total_cost_usd: Optional[float]
    request_units: Optional[float]
    currency: Optional[str]
    stop_reason: Optional[str]
    request_id: Optional[str]
    response_id: Optional[str]
    reasoning_applied: bool
    structured_output_applied: bool
    provider_forced: bool


def chat_one(
    *,
    model_slug: str,
    user_text: str,
    api_key: str,
    max_tokens: Optional[int] = None,
    temperature: float = 0.2,
    system: Optional[str] = None,
    retries: int = 3,
    retry_delay: float = 1.2,
    reasoning_effort: Optional[str] = None,
    provider: Optional[Dict[str, Any]] = None,
    per_request_timeout: float = 45.0,
    total_timeout: float = 90.0,
    return_metadata: bool = False,
) -> str:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_text})
    data: Dict[str, Any] = {
        "model": model_slug,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        data["max_tokens"] = max_tokens
    data["usage"] = {"include": True}
    if reasoning_effort:
        data["reasoning"] = {"effort": reasoning_effort.lower()}
    if provider:
        data["provider"] = provider

    provider_forced = False
    if isinstance(provider, dict):
        only_list = provider.get("only") or []
        allow_fb = provider.get("allow_fallbacks")
        env_force = str(os.environ.get("LLM_JUDGE_FORCE_PROVIDER", "")).lower() in ("1", "true", "yes")
        provider_forced = bool(only_list) or (allow_fb is False) or env_force

    debug = str(os.environ.get("TEXTNET_DEBUG", "")).lower() in ("1", "true", "yes")
    start = time.monotonic()

    for attempt in range(retries + 1):
        elapsed = time.monotonic() - start
        if elapsed >= total_timeout:
            raise RuntimeError(f"OpenRouter total timeout exceeded after {elapsed:.2f}s")
        if debug:
            print(
                f"[chat_one] attempt={attempt+1}/{retries+1} model={model_slug} "
                f"temp={temperature} max_tokens={max_tokens} elapsed={elapsed:.2f}s"
            )
        try:
            r = requests.post(
                url, headers=headers, data=json.dumps(data), timeout=float(per_request_timeout)
            )
        except requests.exceptions.Timeout as e:
            if attempt == retries:
                raise RuntimeError(f"OpenRouter request timeout after {per_request_timeout:.1f}s: {e}")
            sleep_s = retry_delay * (1.5 ** attempt)
            remaining = total_timeout - (time.monotonic() - start)
            if remaining <= 0:
                raise RuntimeError("OpenRouter total timeout after request timeout")
            time.sleep(max(0.0, min(sleep_s, remaining)))
            continue
        except requests.exceptions.RequestException as e:
            if attempt == retries:
                raise RuntimeError(f"OpenRouter request exception: {e}")
            sleep_s = retry_delay * (1.5 ** attempt)
            remaining = total_timeout - (time.monotonic() - start)
            time.sleep(max(0.0, min(sleep_s, remaining)))
            continue

        if r.status_code == 200:
            try:
                response_json = r.json()
                content = response_json["choices"][0]["message"]["content"]

                if return_metadata:
                    usage = response_json.get("usage", {})
                    choice = response_json["choices"][0]

                    def _as_float(x):
                        try:
                            return float(x)
                        except Exception:
                            return None

                    total_cost = None
                    for k in ("total_cost", "cost", "total_cost_usd", "usd_total"):
                        v = usage.get(k)
                        fv = _as_float(v)
                        if fv is not None:
                            total_cost = fv
                            break

                    provider_used = (
                        r.headers.get("x-openrouter-provider")
                        or r.headers.get("openrouter-provider")
                        or r.headers.get("x-provider")
                        or r.headers.get("provider")
                    )

                    metadata = CallMetadata(
                        latency_ms=round((time.monotonic() - start) * 1000, 2),
                        retry_count=attempt,
                        http_status=r.status_code,
                        provider=provider_used,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        total_tokens=usage.get("total_tokens"),
                        total_cost_usd=total_cost,
                        request_units=_as_float(usage.get("request_units")),
                        currency=usage.get("currency"),
                        stop_reason=choice.get("finish_reason"),
                        request_id=r.headers.get("x-request-id"),
                        response_id=response_json.get("id"),
                        reasoning_applied="reasoning" in data,
                        structured_output_applied=False,
                        provider_forced=provider_forced,
                    )
                    return content, metadata

                return content
            except Exception as e:
                if attempt == retries:
                    raise RuntimeError(f"OpenRouter OK but invalid JSON shape: {e}")
                continue

        # Fallback: remove reasoning on 400/422
        if r.status_code in (400, 422) and "reasoning" in data:
            data.pop("reasoning", None)
            continue

        # Fallback: handle provider errors
        if r.status_code in (400, 409, 422, 429, 500, 502, 503, 504) and "provider" in data:
            if provider_forced:
                if "reasoning" in data:
                    data.pop("reasoning", None)
                    continue
            else:
                data.pop("provider", None)
                continue

        if attempt == retries:
            raise RuntimeError(f"OpenRouter error {r.status_code}: {r.text}")

        sleep_s = retry_delay * (1.5 ** attempt)
        remaining = total_timeout - (time.monotonic() - start)
        if remaining <= 0:
            raise RuntimeError(f"OpenRouter total timeout exceeded while backing off after status {r.status_code}")
        time.sleep(max(0.0, min(sleep_s, remaining)))
