# Spatial Epistemic Collapse: Quantifying Spatial Bias in Generative GeoAI Using Street View Imagery

An end-to-end pipeline for collecting Google Street View images across a city grid and evaluating the spatial biases in VLM-based geographic location prediction using the Central Collapse Index (CCI).

---

## Reproduce results by running the Notebooks

All paper figures and tables can be reproduced directly from the provided sample data — no API keys or additional setup required.

| Notebook | Reproduces | Output |
|----------|-----------|--------|
| [`figures.ipynb`](figures.ipynb) | Figures 5–12 | `results/figure*.png` |
| [`tables.ipynb`](tables.ipynb) | Tables 2–6 · Supplementary Tables 1–2 | `results/table*.csv` |

Data is pre-loaded in `sample_datasets/`, `grid_boxes/`, and `ACS_5-Year_Economic_Characteristics_DC_Census_Tract/`.

---

## Repository Structure

```
Folder/
├── config.py                       # Put your API keys here
├── 1_bboxFinder.py                 # Extract bounding box from a state boundary
├── 2_rectangleGenerator.py         # Generate 1 km x 1 km grid over a city
├── 3_GoogleMapAPI.py               # Download Street View images per grid cell
├── 4_requestLLMs.py                # Query OpenAI/Google vision models in batch
├── 5_local_ollama_vlm.py           # Query local Ollama vision models
├── 6_calculate_CCI.py              # Compute CCI scores from prediction CSVs
├── states/                         # State boundary GeoJSON files
├── shapefiles/                     # Pre-generated city grid GeoJSON files
└── utils/
    ├── vector_analyzer.py          # OpenAI / Google Gemini image analyzers
    ├── vector_analyzer_few_shots.py # Few-shot variant of the analyzers
    ├── batch_analyze_all.py        # Multi-threaded batch image analysis
    └── ollama_vlm_analyzer.py      # Local Ollama vision model analyzer
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install geopandas shapely pyproj numpy pandas requests tqdm geopy openai google-genai
```

For local Ollama inference (`5_local_ollama_vlm.py`):
```bash
# Install Ollama from https://ollama.ai/download, then:
ollama serve
ollama pull qwen2.5-vl:7b
```

### 2. Set your API keys

Open **`config.py`** and fill in your credentials:

```python
GOOGLE_MAPS_API_KEY   = ""   # Google Cloud Console -> Street View Static API
GOOGLE_GEMINI_API_KEY = ""   # Google AI Studio -> aistudio.google.com/app/apikey
OPENAI_API_KEY        = ""    # platform.openai.com/api-keys
```

| Key | Used by |
|-----|---------|
| `GOOGLE_MAPS_API_KEY` | `3_GoogleMapAPI.py` |
| `GOOGLE_GEMINI_API_KEY` | `4_requestLLMs.py` (google), `utils/batch_analyze_all.py`, `utils/vector_analyzer.py` |
| `OPENAI_API_KEY` | `4_requestLLMs.py` (openai), `utils/batch_analyze_all.py`, `utils/vector_analyzer.py` |
| None | `5_local_ollama_vlm.py` — no API key required |

---

## Pipeline Steps

### Step 1 — Find a bounding box (`1_bboxFinder.py`)

Extracts the bounding box from a state or region boundary GeoJSON and saves it for step 2.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `--city` | Yes | Name used for the output file |
| `--shapefile` | Yes | Path to the boundary GeoJSON |

```bash
python 1_bboxFinder.py --city Seattle --shapefile states/WA_State_Boundary.geojson
```

**Output:** `results/{city}_bbox.txt`

---

### Step 2 — Generate the city grid (`2_rectangleGenerator.py`)

Reads the bbox from step 1 and generates a 1 km x 1 km grid clipped to the city boundary.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `--city` | Yes | Must match the name used in step 1 |
| `--shapefile` | Yes | Path to the city boundary GeoJSON |

```bash
python 2_rectangleGenerator.py --city Seattle --shapefile shapefilesOfCities/Seattle_Boundary.geojson
```

**Output:** `shapefiles/{city}_boxes_intersecting.geojson`

---

### Step 3 — Download Street View images (`3_GoogleMapAPI.py`)

Downloads Google Street View images for each grid cell centroid. Requires `GOOGLE_MAPS_API_KEY` in `config.py`.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `--city` | Yes | Must match the name used in step 2 |
| `--images-per-box` | No | Images per grid cell, default: `4` |

```bash
python 3_GoogleMapAPI.py --city Seattle --images-per-box 4
```

**Output:** `gsv_{city}_bbox/` — Street View `.jpg` images and `gsv_metadata.csv`

---

### Step 4 — Query cloud LLMs (`4_requestLLMs.py`)

Batch-analyzes Street View images using OpenAI GPT-4o or Google Gemini.
Requires `OPENAI_API_KEY` or `GOOGLE_GEMINI_API_KEY` in `config.py`.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `--city` | Yes | Must match the name used in step 3 |
| `--analyzer` | Yes | `openai` or `google` |
| `--threads` | No | Parallel workers, default: `4` |

```bash
python 4_requestLLMs.py --city Seattle --analyzer openai --threads 10
```

**Output:** `gsv_{city}_bbox/gsv_{analyzer}_results.csv`

---

### Step 5 — Query local Ollama VLMs (`5_local_ollama_vlm.py`)

Analyzes Street View images using a locally hosted Ollama vision model. No API key required.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `--city` | Yes | Must match the name used in step 3 |
| `--model` | No | Ollama model name, default: `qwen2.5-vl:7b` |
| `--limit` | No | Max images to process, default: all |

```bash
python 5_local_ollama_vlm.py --city Seattle --model qwen2.5-vl:7b --limit 500
```

**Output:** `results/{city}_ollama_{model}_results.csv`

---

### Step 6 — Compute CCI scores (`6_calculate_CCI.py`)

Reads all prediction CSVs, matches them to city grid shapefiles, and computes the Central Collapse Index.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `--results-dir` | No | Directory containing prediction CSVs, default: `results` |
| `--k` | No | Comma-separated top-k values, default: `1,3,5,7` |

```bash
python 6_calculate_CCI.py --results-dir results --k 1,3,5,7
```

**Output:**
```
results/cci_guess1_results.csv
results/cci_guess2_results.csv
results/cci_guess3_results.csv
results/cci_best_guess_results.csv
```

Each row contains `city_name`, `k`, `cci`, `D_true_km`, `D_pull_km`, prediction counts, and distance error statistics.

---

## Notes

- City boundary GeoJSON files (used in step 2) are not included; source them from local government open-data portals or OpenStreetMap.
- The `shapefiles/` folder contains some pre-generated grid outputs ready for use in step 3.
- sample_datasets folder include all generated results from Gemini-2.5-Flash, GPT-4o, and Qwen3-VL-8B, can be used for running `6_calculate_CCI.py`.
