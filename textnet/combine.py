"""Combine scattered response files into a single normalized dataset.

Features:
- Reads CSV, JSON, JSONL with schema unionization
- Adds source metadata (source_file, run_id)
- Optional deduplication by (model, prompt_id), keeping latest run
- Filters out error/empty responses
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    """Read a tabular file (CSV, JSON, JSONL) into a DataFrame."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, dtype={"prompt_id": str}, keep_default_na=False)
        elif suffix == ".json":
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            df = pd.DataFrame(data)
            if "prompt_id" in df.columns:
                df["prompt_id"] = df["prompt_id"].astype(str)
        elif suffix == ".jsonl":
            records: List[dict] = []
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass
            df = pd.DataFrame(records)
            if "prompt_id" in df.columns:
                df["prompt_id"] = df["prompt_id"].astype(str)
        else:
            df = pd.read_csv(path)
            if "prompt_id" in df.columns:
                df["prompt_id"] = df["prompt_id"].astype(str)
    except Exception:
        df = pd.read_csv(path)
        if "prompt_id" in df.columns:
            df["prompt_id"] = df["prompt_id"].astype(str)
    return df


def _parse_run_id(path: Path) -> str:
    """Try to extract run_id from path like .../responses/run_YYYYMMDD_HHMMSS/responses.json."""
    parts = list(path.parts)
    try:
        if "responses" in parts:
            idx = parts.index("responses")
            if idx + 1 < len(parts):
                candidate = parts[idx + 1]
                if candidate.startswith("run_"):
                    return candidate
    except Exception:
        pass
    return "unknown"


def _normalize(df: pd.DataFrame, src_path: Path) -> pd.DataFrame:
    """Ensure required columns and attach source metadata."""
    for col in ("model", "prompt_id", "response"):
        if col not in df.columns:
            df[col] = pd.NA
    df["model"] = df["model"].astype(str)
    df["prompt_id"] = df["prompt_id"].astype(str)
    df["response"] = df["response"].astype(str)
    if "run_id" not in df.columns:
        df["run_id"] = _parse_run_id(src_path)
    df["source_file"] = str(src_path)
    return df


def _filter_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with empty responses, stop_reason=error, or non-200 status."""
    if df.empty:
        return df
    dd = df.copy()
    resp_empty = dd["response"].isna() | (dd["response"].astype(str).str.strip() == "")
    is_error = (dd.get("stop_reason", pd.Series(dtype=str)).astype(str).str.lower() == "error") if "stop_reason" in dd.columns else False
    if "http_status" in dd.columns:
        try:
            hs = pd.to_numeric(dd["http_status"], errors="coerce")
            bad_status = hs.notna() & (hs.astype(float) != 200.0)
        except Exception:
            bad_status = False
    else:
        bad_status = False
    return dd[~resp_empty & ~is_error & ~bad_status]


def _unionize_columns(frames: List[pd.DataFrame]) -> List[pd.DataFrame]:
    """Add missing columns across frames as NA for consistent schema."""
    all_cols: List[str] = []
    seen = set()
    for df in frames:
        for c in df.columns:
            if c not in seen:
                seen.add(c)
                all_cols.append(c)
    out = []
    for df in frames:
        for c in all_cols:
            if c not in df.columns:
                df[c] = pd.NA
        out.append(df[all_cols])
    return out


def combine_responses(
    inputs: Iterable[str | os.PathLike],
    *,
    output: str | os.PathLike,
    dedup: bool = True,
    filter_errors: bool = True,
    pretty: bool = True,
) -> pd.DataFrame:
    """Combine multiple response files into one normalized JSON.

    Args:
        inputs: Paths to response files (CSV/JSON/JSONL).
        output: Path for combined output file (.json or .csv).
        dedup: Deduplicate by (model, prompt_id), keeping latest run_id.
        filter_errors: Drop error/empty rows.
        pretty: Pretty-print JSON output.

    Returns:
        Combined DataFrame.
    """
    frames: List[pd.DataFrame] = []
    for p in inputs:
        path = Path(p)
        if not path.exists():
            print(f"[combine] WARN: missing input {path}")
            continue
        df = _read_table(path)
        df = _normalize(df, path)
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No valid input files found.")

    frames = _unionize_columns(frames)
    df_all = pd.concat(frames, ignore_index=True)

    if filter_errors:
        before = len(df_all)
        df_all = _filter_errors(df_all)
        dropped = before - len(df_all)
        if dropped:
            print(f"[combine] filtered {dropped} error rows")

    removed = 0
    if dedup and len(df_all) > 0:
        ts = df_all["run_id"].astype(str).str.replace("run_", "", regex=False)
        df_all["run_datetime"] = pd.to_datetime(ts, errors="coerce", format="%Y%m%d_%H%M%S")
        df_all = df_all.sort_values(["model", "prompt_id", "run_datetime"], ascending=[True, True, True], kind="mergesort")
        before = len(df_all)
        df_all = df_all.drop_duplicates(subset=["model", "prompt_id"], keep="last")
        removed = before - len(df_all)
        df_all = df_all.drop(columns=["run_datetime"], errors="ignore")

    # Write output
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    if suffix == ".csv":
        df_all.to_csv(out_path, index=False)
    else:
        records = df_all.replace({np.nan: None}).to_dict(orient="records")
        with out_path.open("w", encoding="utf-8") as f:
            if pretty:
                json.dump(records, f, ensure_ascii=False, indent=2)
            else:
                json.dump(records, f, ensure_ascii=False, separators=(",", ":"))

    # Summary
    models = df_all["model"].nunique()
    print(f"[combine] wrote {out_path}: {len(df_all)} rows, {models} models (removed {removed} duplicates)")
    return df_all
