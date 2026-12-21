# VLM inference runner

Runs the geolocation experiment with an OpenAI or Gemini vision model (`--provider openai|gemini`).
It produced the controlled Gemini-2.5-Flash run (`data/sample_datasets/gemini/`) and the GPT-5-nano and
GPT-5.6-luna runs (`data/sample_datasets/gpt5nano/`, `data/sample_datasets/gpt56luna/`) used in the paper.

The prompts are byte-identical to `utils/vector_analyzer.py`, and the output CSVs use the same
columns as `data/sample_datasets/openai/*.csv`, so `6_calculate_CCI.py` consumes them directly.

## Files

| file | what it does |
|---|---|
| `run_city.py` | one city, one model, one process — resumable. The single-city entry point. |
| `run_all.py`  | launcher: spawns one `run_city.py` process per city, N cities at a time |
| `analyzer.py` | OpenAI backend: prompts, image encoding, per-model parameter negotiation |
| `gemini_analyzer.py` | Gemini backend: same prompt, explicit temperature and thinking budget |
| `cities.py`   | city ↔ image folder ↔ prompt-city-string table |

## Setup

Python needs `openai` (>= 1.x) and `pandas`; Gemini runs also need `google-genai`.

API key — an environment variable wins over `experiment/config.py`. OpenAI reads
`OPENAI_API_KEY`; Gemini reads `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `GOOGLE_GEMINI_API_KEY`.

Street View images are read from `gsv_{city}_bbox/` in the repository root; pass `--images-root` if they are elsewhere.

## Workflow

Run everything from the repository root.

```bash
# 1. which model ids can this key use? (no inference)
python experiment/utils/vlm_eval/run_city.py --list-models --grep gpt

# 2. plan and rough cost, no API calls
python experiment/utils/vlm_eval/run_city.py --city Seattle --model <model-id> --dry-run --price-in 1.25 --price-out 10

# 3. smoke test: 20 images, confirms the model returns parseable JSON in the right shape
python experiment/utils/vlm_eval/run_city.py --city Seattle --model <model-id> --limit 20 --threads 4

# 4. one full city (Ctrl-C safe — rerun the same command to resume)
python experiment/utils/vlm_eval/run_city.py --city Seattle --model <model-id> --threads 8

# 5. all cities, one process each, 2 at a time, cheapest city first
python experiment/utils/vlm_eval/run_all.py --model <model-id> --parallel 2 --threads 8

# 6. progress check any time (also works while a run is going)
python experiment/utils/vlm_eval/run_all.py --model <model-id> --status

# 7. CCI on the new predictions
python analysis/6_calculate_CCI.py --results-dir results/runs/<tag>
```

The runs in the paper used:

```bash
# Gemini-2.5-Flash, controlled run
python experiment/utils/vlm_eval/run_all.py --provider gemini --model gemini-2.5-flash \
    --temperature 0.1 --thinking-budget 0 --tag gemini25flash_t01_think0
# GPT-5 models
python experiment/utils/vlm_eval/run_all.py --model gpt-5-nano --tag gpt5nano
python experiment/utils/vlm_eval/run_all.py --model gpt-5.6-luna --tag gpt56luna
```

## Output layout

```
results/runs/{tag}/                          # ignored by git (~2.6 MB of CSV per city)
  {provider}/gsv_{City}_{tag}_results.csv    # CCI-ready, published column schema
  _run/{City}_{tag}.jsonl                    # per-image checkpoint — resume reads this
  _run/{City}_{tag}.run.json                 # model, prompt, effective parameters, timing, tokens
  _run/logs/{City}.log                       # per-city output when launched via run_all.py
  cci_*.csv                                  # written here later by 6_calculate_CCI.py
```

`{tag}` defaults to a squashed version of the model id (`gpt-5-nano` → `gpt5nano`); override with
`--tag`. One directory per model keeps the `cci_*.csv` aggregates from overwriting each other.
Filenames are built so that `6_calculate_CCI.py` parses the city name — keep the
`gsv_{City}_{tag}_results.csv` pattern if you rename anything. To add a run to the paper's data,
copy `{provider}/*.csv` into `data/sample_datasets/{tag}/` and rerun the notebooks, whose Step 1 recomputes the CCI with `6_calculate_CCI.py`.

Move the output with `--results-root`, or split it with `--out-dir` (CSVs) and `--run-dir`
(checkpoints and logs).

## Resuming and failures

Every completed image is appended to the JSONL checkpoint immediately. On restart the runner loads
it, skips images that already succeeded, and retries only the failures. `--no-resume` starts a city
over from scratch.

Per-image failures are retried `--max-retries` times (default 3, exponential backoff with jitter)
and then written as a row with `analysis_success=False` and an `error` message. Rerunning the same
command retries exactly those rows.

## Rate limits

Concurrent in-flight requests = `--parallel` × `--threads`. The default is 2 × 4 = 8. Raise
`--threads` first, `--parallel` second, and watch for 429s in the logs.

## Model compatibility

Reasoning-tier models (including GPT-5-nano and GPT-5.6-luna) reject `temperature` and require
`max_completion_tokens` instead of `max_tokens`. The first call probes this, prints e.g.
`[caps] gpt-5-nano: dropping temperature (model only supports its default)`, and caches the answer
for the rest of the process. The GPT-5 runs in the paper therefore ran at the provider's default
decoding. Token budget defaults to 1000 (the GPT-4o setting) for classic models and 4000 for
reasoning-tier ones; override with `--max-tokens`.
`--reasoning-effort` is sent only if you ask for it and dropped automatically if unsupported.

## Gemini generation config

The Gemini backend always sends an explicit `GenerateContentConfig` (temperature and thinking
budget), as does `utils/vector_analyzer.py`.

`--thinking-budget` follows the API's semantics: `0` = thinking off (the paper's setting), `-1` =
dynamic, `n>0` = fixed budget. If a model cannot disable thinking, the run stops with an error.

- Images are sent as inline bytes by default; `--files-api` uploads each image via the Files API
  instead.
- The prompt uses the same city string for both providers (the GPT-4o spelling, e.g. `Atlanta`).
  Use `--prompt-city` to override it.

## Prompt variant

- `--prompt zero` (default) — the zero-shot prompt used for all main results.
- `--prompt one` — the one-shot Seattle prompt used in the shot-settings comparison (Table 6).

`prompt_variant` is recorded in every output row and in `.run.json`.

## Cost control

`--limit N` runs a subsample. `--sample` picks how:

- `random` (default) — N images at random, seeded, reproducible
- `boxes` — whole grid cells (all 4 headings of each sampled box), so a pilot can still be pushed
  through `6_calculate_CCI.py`
- `head` — first N by filename

Corpus size: 21,464 images across 16 cities (Miami 460 … Los Angeles 4,276). Run `--dry-run` with
`--price-in` / `--price-out` before a full sweep. Token totals are printed at the end of every run
and stored in `.run.json`.

## Useful flags

| flag | run_city | run_all | notes |
|---|---|---|---|
| `--provider` | ✓ | ✓ | `openai` or `gemini`; picks the backend and output subfolder |
| `--city` / `--cities` | ✓ | ✓ | `Seattle`, `dc`, `la`, `sf` … or `all` |
| `--temperature` | ✓ | ✓ | 0.1; auto-dropped for OpenAI reasoning tiers, always sent for Gemini |
| `--thinking-budget` | ✓ | ✓ | gemini only: `0` off, `-1` dynamic, `n` fixed |
| `--files-api` | ✓ | ✓ | gemini only: upload images via the Files API |
| `--prompt-city` | ✓ | | override the city string put in the prompt |
| `--limit` / `--sample` / `--seed` | ✓ | ✓ | pilot subsampling |
| `--threads` | ✓ | ✓ | requests in flight per city |
| `--parallel` | | ✓ | cities running at once |
| `--order asc\|desc\|name` | | ✓ | `asc` = cheapest city first |
| `--prompt zero\|one` | ✓ | ✓ | prompt variant |
| `--detail high\|low\|auto` | ✓ | ✓ | image detail; `low` is much cheaper |
| `--json-mode` | ✓ | ✓ | forces JSON output — deviates from the published protocol |
| `--images-root` | ✓ | ✓ | where the `gsv_*_bbox` folders live (default: repository root) |
| `--results-root` | ✓ | ✓ | default `results/runs` |
| `--out-dir` / `--run-dir` | ✓ | ✓ | default `{results-root}/{tag}/{provider}` and `.../_run` |
| `--force` | | ✓ | rerun cities that already look complete |
| `--status` | | ✓ | progress table, no runs |
