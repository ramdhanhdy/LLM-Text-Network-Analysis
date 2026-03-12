"""Collect responses from OpenRouter models using the prompt battery."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from .api import chat_one, model_supports_reasoning, CallMetadata


PROMPT_BATTERY_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "prompt_battery.json")


def load_prompts(battery_path: Optional[str] = None) -> pd.DataFrame:
    """Load prompt battery from JSON file into a DataFrame."""
    path = Path(battery_path or PROMPT_BATTERY_PATH).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Prompt battery not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        items = data.get("prompts") or data.get("data") or data.get("items") or []
    else:
        items = data
    return pd.DataFrame(items)


def collect_responses(
    model_slug: str,
    model_name: str,
    api_key: str,
    *,
    prompts_df: Optional[pd.DataFrame] = None,
    battery_path: Optional[str] = None,
    temperature: float = 0.2,
    system_prompt: Optional[str] = None,
    save_prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Collect responses from a single model for all prompts in the battery.

    Args:
        model_slug: OpenRouter model identifier (e.g. "openrouter/hunter-alpha").
        model_name: Human-readable name (e.g. "Hunter Alpha").
        api_key: OpenRouter API key.
        prompts_df: Pre-loaded prompts DataFrame. If None, loads from battery_path.
        battery_path: Path to prompt_battery.json (default: dataset/prompt_battery.json).
        temperature: Sampling temperature.
        system_prompt: Optional system prompt.
        save_prefix: If set, save responses to <prefix>/responses/run_<timestamp>/.

    Returns:
        DataFrame with columns: model, prompt_id, response, + metadata.
    """
    if prompts_df is None:
        prompts_df = load_prompts(battery_path)

    # Detect reasoning support
    try:
        supports = model_supports_reasoning(model_slug, api_key)
    except Exception:
        supports = False
    if supports:
        max_toks = None
        reasoning_effort = "low"
        print(f"[collect] {model_name} -> reasoning model (effort=low)")
    else:
        max_toks = 300
        reasoning_effort = None
        print(f"[collect] {model_name} -> standard model (max_tokens=300)")

    rows: List[Dict] = []
    with tqdm(total=len(prompts_df), desc=f"Collecting {model_name}", unit="prompt") as pbar:
        for pr in prompts_df.itertuples(index=False):
            prompt_text = pr.text if hasattr(pr, "text") else str(pr.prompt_text if hasattr(pr, "prompt_text") else "")
            prompt_id = str(pr.prompt_id) if hasattr(pr, "prompt_id") else str(pr.Index)
            try:
                result = chat_one(
                    model_slug=model_slug,
                    user_text=prompt_text,
                    api_key=api_key,
                    max_tokens=max_toks,
                    temperature=temperature,
                    system=system_prompt,
                    reasoning_effort=reasoning_effort,
                    return_metadata=True,
                )
                if isinstance(result, tuple):
                    resp, metadata = result
                    row = {
                        "model": model_name,
                        "prompt_id": prompt_id,
                        "response": resp,
                        "latency_ms": metadata.latency_ms,
                        "retry_count": metadata.retry_count,
                        "http_status": metadata.http_status,
                        "provider": metadata.provider,
                        "prompt_tokens": metadata.prompt_tokens,
                        "completion_tokens": metadata.completion_tokens,
                        "total_tokens": metadata.total_tokens,
                        "stop_reason": metadata.stop_reason,
                        "request_id": metadata.request_id,
                        "response_id": metadata.response_id,
                        "reasoning_applied": metadata.reasoning_applied,
                        "temperature": temperature,
                        "max_tokens": max_toks,
                        "model_slug": model_slug,
                    }
                else:
                    row = {"model": model_name, "prompt_id": prompt_id, "response": result, "model_slug": model_slug}
            except Exception as e:
                tqdm.write(f"Error {model_name}/{prompt_id}: {e}")
                row = {
                    "model": model_name,
                    "prompt_id": prompt_id,
                    "response": "",
                    "stop_reason": "error",
                    "model_slug": model_slug,
                }
            rows.append(row)
            pbar.update(1)

    df = pd.DataFrame(rows)

    if save_prefix:
        _save_responses(save_prefix, df)

    return df


def _save_responses(prefix: str, df: pd.DataFrame) -> None:
    """Save responses to a timestamped run directory."""
    responses_dir = os.path.join(prefix, "responses")
    os.makedirs(responses_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"run_{timestamp}"
    run_dir = os.path.join(responses_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    df_save = df.copy()
    if "run_id" not in df_save.columns:
        df_save["run_id"] = run_id

    # Save as JSON
    json_path = os.path.join(run_dir, "responses.json")
    records = df_save.replace({np.nan: None}).to_dict(orient="records")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"[collect] saved {len(df)} responses to {json_path}")

    # Also save CSV
    csv_path = os.path.join(run_dir, "responses.csv")
    df_save.to_csv(csv_path, index=False)
