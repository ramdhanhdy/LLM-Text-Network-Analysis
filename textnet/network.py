"""Build a model-level text similarity network from raw LLM responses.

Pipeline:
1. Load response tables (CSV/JSON/JSONL)
2. Deduplicate to latest per (model, prompt_id)
3. Concatenate all responses per model into a single document
4. Compute TF-IDF features and cosine similarity
5. Layout (UMAP), graph construction (MST + k-NN), community detection (Leiden)
6. Generate network chart and heatmap
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .visualization import plot_network, altair_heatmap
from .visualization.plot import (
    umap_layout,
    mst_backbone,
    knn_graph_from_similarity,
    detect_communities,
    weighted_modularity,
    conductance_per_community,
    participation_coefficient,
)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return pd.DataFrame(data)
    if suffix == ".jsonl":
        recs: List[dict] = []
        with path.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except Exception as e:
                    print(f"[textnet] WARN jsonl parse error at {path}:{lineno}: {e}")
        return pd.DataFrame(recs)
    return pd.read_csv(path)


def _latest_per_model_prompt(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    dd = df.copy()
    for c in ("model", "prompt_id", "response"):
        if c not in dd.columns:
            dd[c] = pd.NA
    dd["model"] = dd["model"].astype(str)
    dd["prompt_id"] = dd["prompt_id"].astype(str)
    dd["response"] = dd["response"].astype(str)

    if "run_id" not in dd.columns:
        return dd.sort_index().groupby(["model", "prompt_id"], as_index=False).tail(1).reset_index(drop=True)

    ts = dd["run_id"].astype(str).str.replace("run_", "", regex=False)
    dd["run_datetime"] = pd.to_datetime(ts, errors="coerce", format="%Y%m%d_%H%M%S")
    dd = dd.sort_values(["model", "prompt_id", "run_datetime", "run_id"], na_position="first")
    latest = dd.groupby(["model", "prompt_id"], as_index=False).tail(1)
    return latest.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def _build_docs_per_model(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return (names, docs) where each doc is the concatenation of all responses for that model."""
    if df.empty:
        return [], []
    grouped = df.groupby("model")["response"].apply(
        lambda s: "\n\n".join([str(x) for x in s if isinstance(x, str) and x.strip() != ""])
    )
    names = list(grouped.index)
    docs = list(grouped.values)
    return names, docs


def _tfidf_cosine(docs: List[str], *, stop_words: str | None = "english", ngram_range=(1, 2), min_df=1) -> np.ndarray:
    vec = TfidfVectorizer(stop_words=stop_words, ngram_range=ngram_range, min_df=min_df)
    X = vec.fit_transform(docs)
    S = cosine_similarity(X)
    S = np.clip(S, 0.0, 1.0)
    return S


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_text_network(
    inputs: Iterable[str],
    *,
    output_dir: str,
    knn_k: int = 3,
    leiden_resolution: float = 1.0,
    bridge_threshold: float = 0.5,
    stop_words: str | None = "english",
    ngram_range=(1, 5),
    min_df: int = 4,
    fig_width: float = 20.0,
    fig_height: float = 22.0,
) -> dict:
    """Build text similarity network from response files.

    Args:
        inputs: Paths to response files (CSV/JSON/JSONL).
        output_dir: Directory for output artifacts.
        knn_k: Number of neighbors for k-NN graph.
        leiden_resolution: Resolution parameter for Leiden community detection.
        bridge_threshold: Participation coefficient threshold for bridge nodes.
        stop_words: Stop words for TF-IDF (None to disable).
        ngram_range: N-gram range for TF-IDF.
        min_df: Minimum document frequency for TF-IDF terms.
        fig_width: Figure width in inches.
        fig_height: Figure height in inches.

    Returns:
        Dict with names, similarity matrix, positions, communities, etc.
    """
    # 1) Load inputs
    frames: List[pd.DataFrame] = []
    for p in inputs:
        path = Path(p)
        if not path.exists():
            print(f"[textnet] WARN missing input: {p}")
            continue
        df = _read_table(path)
        frames.append(df)
    if not frames:
        raise SystemExit("No valid input files provided.")

    all_df = pd.concat(frames, ignore_index=True)

    # 2) Reduce to latest per (model, prompt_id)
    latest = _latest_per_model_prompt(all_df)
    print(f"[textnet] latest per (model,prompt): {len(latest)} rows, "
          f"models={latest['model'].nunique()} prompts={latest['prompt_id'].nunique()}")

    # 3) Build docs per model
    names, docs = _build_docs_per_model(latest)
    print(f"[textnet] corpus: {len(names)} model documents")

    # 4) TF-IDF cosine similarity
    S = _tfidf_cosine(docs, stop_words=stop_words, ngram_range=ngram_range, min_df=min_df)
    D = 1.0 - S

    # 5) Layout and graphs
    pos = umap_layout(names, D)
    G_backbone = mst_backbone(names, D)
    G_comm = knn_graph_from_similarity(names, S, k=knn_k, sym_mode="max")
    node_to_comm, _ = detect_communities(G_comm, method="leiden", resolution=leiden_resolution, seed=42)
    Q = weighted_modularity(G_comm, node_to_comm)
    cond = conductance_per_community(G_comm, node_to_comm)
    part = participation_coefficient(G_comm, node_to_comm)

    # 6) Ensure output directory
    os.makedirs(output_dir, exist_ok=True)

    # 7) Plot
    fig = plot_network(
        names, S, pos, G_backbone, node_to_comm,
        Q=Q, conductance=cond, participation=part,
        title="Response Text Similarity \u2022 Model Network",
        bridge_threshold=bridge_threshold,
        figsize=(float(fig_width), float(fig_height)),
    )
    out_img = os.path.join(output_dir, "text_network.png")
    try:
        fig.savefig(out_img, dpi=180, bbox_inches="tight")
        print(f"[textnet] saved network image: {out_img}")
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)

    # 8) Heatmap
    try:
        chart = altair_heatmap(names, S, order="spectral")
        out_heat = os.path.join(output_dir, "text_heatmap.html")
        chart.save(out_heat)
        print(f"[textnet] saved heatmap: {out_heat}")
    except Exception as e:
        print(f"[textnet] heatmap not saved: {e}")

    # 9) Save matrices + metadata
    np.save(os.path.join(output_dir, "similarity_matrix.npy"), S)
    np.save(os.path.join(output_dir, "distance_matrix.npy"), D)
    with open(os.path.join(output_dir, "model_names.json"), "w") as f:
        json.dump(names, f)
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({
            "method": "tfidf_cosine_from_responses",
            "inputs": list(inputs),
            "knn_k": knn_k,
            "leiden_resolution": leiden_resolution,
            "bridge_threshold": bridge_threshold,
            "vectorizer": {
                "stop_words": stop_words,
                "ngram_range": list(ngram_range),
                "min_df": min_df,
            },
        }, f, indent=2, ensure_ascii=False)
    print(f"[textnet] saved matrices and metadata under '{output_dir}'")

    return {
        "names": names,
        "S": S,
        "D": D,
        "pos": pos,
        "backbone_edges": list(G_backbone.edges()),
        "node_to_comm": node_to_comm,
        "modularity_Q": Q,
        "conductance": cond,
        "participation": part,
    }
