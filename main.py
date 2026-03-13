#!/usr/bin/env python3
"""LLM Text Network Analysis — identify stealth models by writing style.

Usage:
    python main.py collect --slug openrouter/hunter-alpha --name "Hunter Alpha"
    python main.py add results/run_hunter/responses/run_*/responses.json
    python main.py network
"""
from __future__ import annotations

import os
import glob as globmod
from typing import List, Optional

import typer
from dotenv import load_dotenv

load_dotenv()

CANONICAL_RESPONSES = "data/responses.json"

app = typer.Typer(help="LLM Text Network Analysis — stylometry for stealth model identification.")


@app.command()
def collect(
    slug: str = typer.Option(..., help="OpenRouter model slug (e.g. openrouter/hunter-alpha)"),
    name: str = typer.Option(..., help="Human-readable model name (e.g. 'Hunter Alpha')"),
    save_prefix: str = typer.Option("results/run_new", help="Directory prefix to save raw responses"),
    api_key: Optional[str] = typer.Option(None, envvar="OPENROUTER_API_KEY", help="OpenRouter API key"),
    battery_path: Optional[str] = typer.Option(None, help="Path to prompt_battery.json"),
    temperature: float = typer.Option(0.2, help="Sampling temperature"),
    no_merge: bool = typer.Option(False, help="Skip auto-merge into data/responses.json"),
):
    """Collect responses from a model and merge into the canonical dataset."""
    if not api_key:
        typer.echo("Error: OPENROUTER_API_KEY not set. Pass --api-key or set the env var.", err=True)
        raise typer.Exit(1)

    from textnet.collect import collect_responses
    df = collect_responses(
        model_slug=slug,
        model_name=name,
        api_key=api_key,
        battery_path=battery_path,
        temperature=temperature,
        save_prefix=save_prefix,
        canonical_path=None if no_merge else CANONICAL_RESPONSES,
    )
    typer.echo(f"Collected {len(df)} responses for {name}")


@app.command()
def add(
    inputs: List[str] = typer.Argument(..., help="Response files to merge (supports glob patterns)"),
):
    """Merge existing response files into data/responses.json.

    Use this to add runs that were collected separately, e.g.:
        python main.py add results/run_hunter/responses/run_*/responses.json
    """
    expanded: List[str] = []
    for pattern in inputs:
        matches = globmod.glob(pattern, recursive=True)
        if matches:
            expanded.extend(sorted(matches))
        else:
            expanded.append(pattern)

    from textnet.collect import merge_run_into_canonical
    merge_run_into_canonical(expanded, CANONICAL_RESPONSES)
    typer.echo(f"Merged {len(expanded)} file(s) into {CANONICAL_RESPONSES}")


@app.command()
def network(
    inputs: Optional[List[str]] = typer.Argument(None, help="Input response files (default: data/responses.json)"),
    output: str = typer.Option("results/latest", "--output", "-o", help="Output directory for artifacts"),
    knn_k: int = typer.Option(3, help="k for k-NN graph"),
    leiden_resolution: float = typer.Option(0.8, help="Leiden community detection resolution"),
    bridge_threshold: float = typer.Option(0.5, help="Bridge node participation threshold"),
    stop_words: str = typer.Option("english", help="Stop words for TF-IDF ('none' to disable)"),
    min_df: int = typer.Option(4, help="Minimum document frequency for TF-IDF terms"),
    ngram_max: int = typer.Option(4, help="Max n-gram size for TF-IDF (range: 1..ngram_max)"),
    fig_width: float = typer.Option(20.0, help="Figure width in inches"),
    fig_height: float = typer.Option(22.0, help="Figure height in inches"),
):
    """Build text similarity network chart from response data.

    Defaults to data/responses.json if no inputs specified.
    """
    if not inputs:
        inputs = [CANONICAL_RESPONSES]

    # Expand glob patterns
    expanded: List[str] = []
    for pattern in inputs:
        matches = globmod.glob(pattern, recursive=True)
        if matches:
            expanded.extend(sorted(matches))
        else:
            expanded.append(pattern)

    sw = None if stop_words.lower() == "none" else stop_words

    from textnet.network import build_text_network
    build_text_network(
        expanded,
        output_dir=output,
        knn_k=knn_k,
        leiden_resolution=leiden_resolution,
        bridge_threshold=bridge_threshold,
        stop_words=sw,
        ngram_range=(1, max(1, ngram_max)),
        min_df=min_df,
        fig_width=fig_width,
        fig_height=fig_height,
    )
    typer.echo(f"Network artifacts saved to {output}/")


if __name__ == "__main__":
    app()
