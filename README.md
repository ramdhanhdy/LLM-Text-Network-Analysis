# LLM Text Network Analysis

Identify stealth/anonymous LLM models by comparing their writing style against known models. Uses TF-IDF cosine similarity to build a network chart where models cluster by linguistic fingerprint.

![Example network chart](results/texnet_latest2/text_network.png)

## How it works

1. **Collect** — Send 96 standardized prompts to a model via OpenRouter, auto-merge into the canonical dataset
2. **Network** — Compute TF-IDF vectors per model, cosine similarity between them, then visualize as a UMAP-laid-out network with Leiden community detection

Models that write similarly cluster together, revealing what family a stealth model likely belongs to.

## Data

- `data/responses_baseline.json` — immutable snapshot of 49 known models (~4600 responses)
- `data/responses.json` — canonical dataset that accumulates over time. Starts as a copy of baseline; every `collect` run auto-merges new responses into it

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate  # Windows
# source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

Create a `.env` file with your OpenRouter API key:

```
OPENROUTER_API_KEY=your-key-here
```

## Usage

### Collect and analyze a new stealth model

```bash
# Collect responses (auto-merges into data/responses.json)
python main.py collect --slug openrouter/hunter-alpha --name "Hunter Alpha"

# Build network chart
python main.py network
```

That's it. The network chart at `results/latest/text_network.png` will show where Hunter Alpha clusters relative to all known models.

### Add multiple models

```bash
python main.py collect --slug openrouter/hunter-alpha --name "Hunter Alpha"
python main.py collect --slug openrouter/healer-alpha --name "Healer Alpha"
python main.py network
```

### Merge existing response files (collected separately)

If you have response files from a previous run that weren't auto-merged:

```bash
python main.py add results/run_hunter/responses/run_*/responses.json
```

### Rebuild network from baseline only (no API calls)

```bash
python main.py network data/responses_baseline.json
```

## Output artifacts

Generated in `results/latest/` (or wherever `--output` points):

- `text_network.png` — network chart showing model clusters
- `text_heatmap.html` — interactive similarity heatmap
- `similarity_matrix.npy` / `distance_matrix.npy` — raw matrices
- `model_names.json` / `metadata.json`

## CLI reference

```
python main.py collect   --slug <model-slug> --name <display-name>
python main.py add       <response files...>
python main.py network   [input files...] [-o results/latest]
```

### Network parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--knn-k` | 3 | Neighbors for k-NN graph |
| `--leiden-resolution` | 1.0 | Community detection resolution |
| `--bridge-threshold` | 0.5 | Participation coefficient for bridge nodes |
| `--stop-words` | english | TF-IDF stop words (`none` to disable) |
| `--min-df` | 4 | Minimum document frequency |
| `--ngram-max` | 5 | Max n-gram size (range: 1..n) |
| `--fig-width` | 20 | Chart width in inches |
| `--fig-height` | 22 | Chart height in inches |

## Project structure

```
├── main.py                        # CLI entry point
├── data/
│   ├── responses_baseline.json    # 49-model immutable baseline
│   └── responses.json             # Canonical dataset (grows over time)
├── dataset/
│   └── prompt_battery.json        # 96 stimulus prompts
├── textnet/
│   ├── api.py                     # OpenRouter client
│   ├── collect.py                 # Response collection + auto-merge
│   ├── combine.py                 # Response merging utilities
│   ├── network.py                 # TF-IDF similarity + graph builder
│   └── visualization/
│       ├── plot.py                # Network chart renderer
│       ├── heatmap.py             # Altair heatmap
│       └── palette.py             # Color palette
└── results/                       # Generated output (gitignored)
```
