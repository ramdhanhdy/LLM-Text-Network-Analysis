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


CANONICAL_RESPONSES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "responses.json")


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
    canonical_path: Optional[str] = CANONICAL_RESPONSES_PATH,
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
        save_prefix: If set, save raw responses to <prefix>/responses/run_<timestamp>/.
        canonical_path: Path to canonical responses.json to auto-merge into.
            Set to None to skip auto-merge.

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

    if canonical_path:
        _merge_into_canonical(df, canonical_path)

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


def _merge_into_canonical(new_df: pd.DataFrame, canonical_path: str) -> None:
    """Merge new responses into the canonical responses.json, deduplicating by (model, prompt_id)."""
    canonical = Path(canonical_path).resolve()
    canonical.parent.mkdir(parents=True, exist_ok=True)

    # Load existing
    if canonical.exists():
        try:
            with canonical.open("r", encoding="utf-8") as f:
                existing = json.load(f)
            df_existing = pd.DataFrame(existing)
        except Exception:
            df_existing = pd.DataFrame()
    else:
        df_existing = pd.DataFrame()

    # Filter out error rows from new data
    valid = new_df.copy()
    if "response" in valid.columns:
        empty = valid["response"].isna() | (valid["response"].astype(str).str.strip() == "")
        valid = valid[~empty]
    if "stop_reason" in valid.columns:
        valid = valid[valid["stop_reason"].astype(str).str.lower() != "error"]

    if valid.empty:
        print("[collect] no valid responses to merge into canonical file")
        return

    # Concat and dedup: keep new over old for same (model, prompt_id)
    merged = pd.concat([df_existing, valid], ignore_index=True)
    if "run_id" in merged.columns:
        ts = merged["run_id"].astype(str).str.replace("run_", "", regex=False)
        merged["_sort_ts"] = pd.to_datetime(ts, errors="coerce", format="%Y%m%d_%H%M%S")
        merged = merged.sort_values(["model", "prompt_id", "_sort_ts"], ascending=[True, True, True], kind="mergesort")
        merged = merged.drop(columns=["_sort_ts"], errors="ignore")
    merged = merged.drop_duplicates(subset=["model", "prompt_id"], keep="last")

    # Write atomically
    records = merged.replace({np.nan: None}).to_dict(orient="records")
    tmp_path = str(canonical) + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, str(canonical))
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    models = merged["model"].nunique()
    print(f"[collect] merged into {canonical}: {len(merged)} rows, {models} models")


def merge_run_into_canonical(
    run_paths: List[str],
    canonical_path: str = CANONICAL_RESPONSES_PATH,
) -> None:
    """Merge one or more existing run files into the canonical responses.json.

    Use this to add runs that were collected before auto-merge was available.
    """
    from .combine import _read_table as read_table

    frames = []
    for p in run_paths:
        path = Path(p)
        if not path.exists():
            print(f"[add] WARN: missing {p}")
            continue
        frames.append(read_table(path))
    if not frames:
        raise FileNotFoundError("No valid input files found.")

    combined = pd.concat(frames, ignore_index=True)
    _merge_into_canonical(combined, canonical_path)
