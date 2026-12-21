"""
Run one city through one OpenAI model and write a prediction CSV in the exact schema
6_calculate_CCI.py consumes. This is the single-city entry point -- one city, one
process, resumable.

The only thing you must supply is an API key (env OPENAI_API_KEY, or
experiment/config.py). Street View images are read from gsv_{city}_bbox/ in the repository root;
pass --images-root if they live elsewhere.

Typical use (from the repository root):

  # 0. what model ids can this key see? (free, no inference)
  python experiment/utils/vlm_eval/run_city.py --list-models --grep gpt

  # 1. cost/plan check, no API calls
  python experiment/utils/vlm_eval/run_city.py --city Seattle --model gpt-5-nano --dry-run

  # 2. tiny smoke test (20 images) -- confirms the model answers in the right JSON
  python experiment/utils/vlm_eval/run_city.py --city Seattle --model gpt-5-nano --limit 20 --threads 4

  # 3. full single city (safe to Ctrl-C and rerun; it resumes)
  python experiment/utils/vlm_eval/run_city.py --city Seattle --model gpt-5-nano --threads 8

Output goes to results/runs/{tag}/ (ignored by git -- the raw CSVs run ~2.6 MB per city):

  results/runs/{tag}/
    {provider}/gsv_{City}_{tag}_results.csv   final, CCI-ready; 6_calculate_CCI.py records
                                              subfolder='{provider}' (openai or gemini)
    _run/{City}_{tag}.jsonl                   per-image checkpoint (resume reads this)
    _run/{City}_{tag}.run.json                run metadata (model, prompt, timing, tokens)
    cci_*.csv                                 written here later by 6_calculate_CCI.py

Then, from the repository root (the CCI script resolves data/grid_boxes/ relative to it):
  python analysis/6_calculate_CCI.py --results-dir results/runs/{tag}
"""

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import asin, cos, radians, sin, sqrt

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyzer as openai_backend  # noqa: E402
from cities import CITIES, resolve_city  # noqa: E402

# Column order of the published prediction CSVs (data/sample_datasets/openai/*.csv).
BASE_COLUMNS = [
    "image_file", "image_path", "city_name", "box_id", "true_lat", "true_lon",
    "analysis_success",
    "predicted_lat1", "predicted_lon1", "predicted_lat2", "predicted_lon2",
    "predicted_lat3", "predicted_lon3",
    "confidence1", "confidence2", "confidence3",
    "reasoning1", "reasoning2", "reasoning3",
    "location_description1", "location_description2", "location_description3",
    "key_indicators1", "key_indicators2", "key_indicators3",
    "error1", "error2", "error3",
    "raw_response", "features_used",
    "distance_error_meters1", "distance_error_meters2", "distance_error_meters3",
    "retry_count", "thread_id", "error",
]
EXTRA_COLUMNS = [
    "model", "prompt_variant", "latency_s",
    "prompt_tokens", "completion_tokens", "reasoning_tokens",
]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def haversine_m(lat1, lon1, lat2, lon2):
    try:
        vals = [float(lat1), float(lon1), float(lat2), float(lon2)]
    except (TypeError, ValueError):
        return None
    if any(pd.isna(v) for v in vals):
        return None
    lat1, lon1, lat2, lon2 = map(radians, vals)
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * asin(sqrt(min(1.0, a))) * 6371000


def as_float(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(out) else out


def parse_filename(fname):
    """'{box_id}_{view}_{lat}_{lon}_h..._f90_p0.jpg' -> (box_id, lat, lon)."""
    stem = os.path.splitext(str(fname))[0]
    parts = stem.split("_")
    try:
        return parts[0], float(parts[2]), float(parts[3])
    except (IndexError, ValueError):
        return None, None, None


def build_tasks(image_dir):
    """One dict per image: image_file, image_path, box_id, true_lat, true_lon."""
    files = sorted(
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._")
    )
    if not files:
        raise SystemExit(f"No images found in {image_dir}")

    meta_by_file = {}
    meta_path = os.path.join(image_dir, "gsv_metadata.csv")
    if os.path.exists(meta_path):
        meta = pd.read_csv(meta_path, dtype={"box_id": str})
        meta["filename"] = meta["image_path"].astype(str).str.extract(r"([^\\/]+\.(?:jpg|jpeg|png))$")
        for row in meta.dropna(subset=["filename"]).itertuples():
            meta_by_file[row.filename] = (str(row.box_id), as_float(row.lat), as_float(row.lon))

    tasks, unmatched = [], 0
    for name in files:
        if name in meta_by_file:
            box_id, lat, lon = meta_by_file[name]
        else:
            box_id, lat, lon = parse_filename(name)  # filenames carry the truth too
            unmatched += 1
        tasks.append({
            "image_file": name,
            "image_path": os.path.join(image_dir, name),
            "box_id": box_id,
            "true_lat": lat,
            "true_lon": lon,
        })
    if unmatched:
        print(f"  note: {unmatched}/{len(files)} images had no metadata row; "
              f"ground truth parsed from the filename instead")
    return tasks


def subsample(tasks, limit, mode, seed):
    if not limit or limit >= len(tasks):
        return tasks
    if mode == "head":
        return tasks[:limit]
    rng = random.Random(seed)
    if mode == "boxes":
        # Keep whole grid cells (all headings of a sampled box) so a pilot run still
        # produces meaningful per-box statistics for CCI.
        by_box = {}
        for task in tasks:
            by_box.setdefault(task["box_id"], []).append(task)
        boxes = sorted(by_box)
        rng.shuffle(boxes)
        picked = []
        for box in boxes:
            if len(picked) >= limit:
                break
            picked.extend(by_box[box])
        return picked[:max(limit, 0)] if len(picked) > limit else picked
    picked = list(tasks)
    rng.shuffle(picked)
    return sorted(picked[:limit], key=lambda t: t["image_file"])


def blank_record(task, city_key, prompt_city, args):
    record = {col: None for col in BASE_COLUMNS + EXTRA_COLUMNS}
    record.update({
        "image_file": task["image_file"],
        "image_path": task["image_path"],
        "city_name": prompt_city,
        "box_id": task["box_id"],
        "true_lat": task["true_lat"],
        "true_lon": task["true_lon"],
        "analysis_success": False,
        "model": args.model,
        "prompt_variant": args.prompt,
        "retry_count": 0,
    })
    record["_city_key"] = city_key
    return record


def fill_guesses(record, data):
    """Map the model's JSON into predicted_lat/lon/confidence/... 1..3 + distance error."""
    guesses = data.get("guesses")
    if not (isinstance(guesses, list) and guesses):
        guesses = [data]  # some responses return a single flat guess
    for idx, guess in enumerate(guesses[:3], start=1):
        guess = guess or {}
        record[f"predicted_lat{idx}"] = as_float(guess.get("latitude"))
        record[f"predicted_lon{idx}"] = as_float(guess.get("longitude"))
        record[f"confidence{idx}"] = as_float(guess.get("confidence"))
        record[f"reasoning{idx}"] = guess.get("reasoning")
        record[f"location_description{idx}"] = guess.get("location_description")
        record[f"key_indicators{idx}"] = json.dumps(guess.get("key_indicators", []), ensure_ascii=False)
        record[f"distance_error_meters{idx}"] = haversine_m(
            record["true_lat"], record["true_lon"],
            record[f"predicted_lat{idx}"], record[f"predicted_lon{idx}"],
        )


def run_one(task, analyzer, city_key, prompt_city, args, thread_id):
    """Analyze a single image with retries; always returns a record."""
    record = blank_record(task, city_key, prompt_city, args)
    record["thread_id"] = thread_id
    last_error = None

    for attempt in range(args.max_retries + 1):
        if attempt:
            record["retry_count"] = attempt
            time.sleep(min(2 ** (attempt - 1), 30) + random.uniform(0, 0.5))
        result = analyzer.analyze_image_location(task["image_path"])

        usage = result.get("usage") or {}
        record["prompt_tokens"] = usage.get("prompt_tokens")
        record["completion_tokens"] = usage.get("completion_tokens")
        record["reasoning_tokens"] = usage.get("reasoning_tokens")
        record["latency_s"] = round(result.get("latency_s", 0.0), 2)

        if result.get("success"):
            record["analysis_success"] = True
            record["raw_response"] = result.get("raw_response")
            try:
                fill_guesses(record, result.get("data", {}))
            except Exception as exc:  # noqa: BLE001 - malformed but parseable JSON
                record["analysis_success"] = False
                record["error"] = f"Guess parsing error: {exc}"
            return record

        last_error = result.get("error", "unknown error")
        record["raw_response"] = result.get("raw_response")

    record["error"] = f"Failed after {args.max_retries + 1} attempts: {last_error}"
    return record


def write_csv(records, out_path):
    frame = pd.DataFrame(records)
    for col in BASE_COLUMNS + EXTRA_COLUMNS:
        if col not in frame.columns:
            frame[col] = None
    frame = frame[BASE_COLUMNS + EXTRA_COLUMNS]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    frame.to_csv(out_path, index=False, encoding="utf-8-sig")
    return frame


def summarize(frame, elapsed, args):
    total = len(frame)
    ok = int(frame["analysis_success"].fillna(False).astype(bool).sum())
    print("\n" + "=" * 70)
    print(f"{args.city} / {args.model} / prompt={args.prompt}")
    print(f"  images processed : {total}")
    print(f"  successful       : {ok} ({ok / total * 100:.1f}%)" if total else "  successful: 0")
    errors = pd.to_numeric(frame["distance_error_meters1"], errors="coerce").dropna()
    if len(errors):
        print(f"  top-1 error (m)  : mean {errors.mean():.0f} | median {errors.median():.0f} | "
              f"min {errors.min():.0f} | max {errors.max():.0f}")
        for threshold in (1000, 5000, 10000):
            hit = (errors <= threshold).sum()
            print(f"    <= {threshold:>6}m    : {hit} ({hit / len(errors) * 100:.1f}%)")
    tokens_in = pd.to_numeric(frame["prompt_tokens"], errors="coerce").fillna(0).sum()
    tokens_out = pd.to_numeric(frame["completion_tokens"], errors="coerce").fillna(0).sum()
    print(f"  tokens           : {int(tokens_in):,} in / {int(tokens_out):,} out")
    if args.price_in and args.price_out:
        cost = tokens_in / 1e6 * args.price_in + tokens_out / 1e6 * args.price_out
        print(f"  cost             : ${cost:.2f} "
              f"(at ${args.price_in}/M in, ${args.price_out}/M out)")
    print(f"  wall clock       : {elapsed / 60:.1f} min")
    print("=" * 70)


# --------------------------------------------------------------------------------------
# backend dispatch
# --------------------------------------------------------------------------------------

def _backend(provider):
    """Return a module exposing make_analyzer / load_api_key / list_models."""
    if provider == "openai":
        return openai_backend
    import gemini_analyzer
    return gemini_analyzer


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run one city through one OpenAI vision model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--provider", choices=["openai", "gemini"], default="openai",
                        help="Which API to call; also picks the results root and subfolder")
    parser.add_argument("--city", help="City key, e.g. Seattle / Washington_DC / LA")
    parser.add_argument("--model", help="OpenAI model id (confirm with --list-models)")
    parser.add_argument("--tag", help="Short label for output filenames (default: derived from --model)")
    parser.add_argument("--prompt", choices=["zero", "one"], default="zero",
                        help="'zero' = published zero-shot prompt, 'one' = one-shot prompt")
    parser.add_argument("--threads", type=int, default=4, help="Parallel requests within this city")
    parser.add_argument("--limit", type=int, help="Only process N images (pilot runs)")
    parser.add_argument("--sample", choices=["random", "head", "boxes"], default="random",
                        help="How --limit picks images ('boxes' keeps whole grid cells)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=3, help="Retries per image on failure")
    parser.add_argument("--temperature", type=float, default=0.1,
                        help="Dropped automatically if the model rejects it")
    parser.add_argument("--max-tokens", type=int,
                        help="Default: 1000, or 4000 for reasoning-tier models")
    parser.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"],
                        help="openai only: reasoning-tier models; dropped if unsupported")
    parser.add_argument("--thinking-budget", type=int, default=0,
                        help="gemini only: 0 = thinking off, -1 = dynamic, n>0 = fixed token budget")
    parser.add_argument("--files-api", action="store_true",
                        help="gemini only: upload each image via the Files API instead of "
                             "sending inline bytes")
    parser.add_argument("--prompt-city",
                        help="Override the city string interpolated into the prompt")
    parser.add_argument("--json-mode", action="store_true",
                        help="Ask the API to force JSON output (deviates from the published protocol)")
    parser.add_argument("--detail", choices=["high", "low", "auto"], default="high")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds")
    parser.add_argument("--images-root", default=None,
                        help="Directory holding the gsv_*_bbox folders (default: repository root)")
    parser.add_argument("--results-root", default=None,
                        help="Default: results/runs in the repository (ignored by git)")
    parser.add_argument("--out-dir", default=None,
                        help="Where the prediction CSVs go (default: {results-root}/{tag}/{provider})")
    parser.add_argument("--run-dir", default=None,
                        help="Where checkpoints and logs go (default: {results-root}/{tag}/_run)")
    parser.add_argument("--save-interval", type=int, default=25, help="Rewrite the CSV every N images")
    parser.add_argument("--no-resume", action="store_true", help="Ignore the checkpoint and start over")
    parser.add_argument("--dry-run", action="store_true", help="Plan and cost estimate only, no API calls")
    parser.add_argument("--price-in", type=float, help="USD per 1M input tokens (for cost reporting)")
    parser.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    parser.add_argument("--list-models", action="store_true", help="List model ids this key can use, then exit")
    parser.add_argument("--grep", help="Filter --list-models output")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    backend = _backend(args.provider)

    if args.list_models:
        backend.list_models(backend.load_api_key(), args.grep)
        return 0
    if not args.city or not args.model:
        raise SystemExit("--city and --model are required (or use --list-models)")

    city_key = resolve_city(args.city)
    args.city = city_key
    prompt_city = args.prompt_city or CITIES[city_key]["prompt_city"]
    tag = args.tag or args.model.replace("/", "-").replace(".", "").replace("-", "")

    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(here)))  # repository root
    images_root = args.images_root or repo_root                      # gsv_{city}_bbox/ from step 3
    # Raw prediction CSVs are large (~2.6 MB/city); results/runs/ is ignored by git.
    base_dir = os.path.join(args.results_root or os.path.join(repo_root, "results", "runs"), tag)
    out_dir = args.out_dir or os.path.join(base_dir, args.provider)
    run_dir = args.run_dir or os.path.join(base_dir, "_run")

    image_dir = os.path.join(images_root, CITIES[city_key]["folder"])
    if not os.path.isdir(image_dir):
        raise SystemExit(f"Image directory not found: {image_dir}\n"
                         f"Pass --images-root pointing at the folder that holds gsv_*_bbox/")

    out_csv = os.path.join(out_dir, f"gsv_{city_key}_{tag}_results.csv")
    jsonl_path = os.path.join(run_dir, f"{city_key}_{tag}.jsonl")
    meta_path = os.path.join(run_dir, f"{city_key}_{tag}.run.json")
    os.makedirs(run_dir, exist_ok=True)

    tasks = build_tasks(image_dir)
    tasks = subsample(tasks, args.limit, args.sample, args.seed)

    done = {}
    if not args.no_resume and os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line after a hard kill
                if record.get("analysis_success"):
                    done[record["image_file"]] = record
    elif args.no_resume and os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    pending = [t for t in tasks if t["image_file"] not in done]

    print(f"City {city_key}  |  {args.provider}:{args.model}  |  prompt {args.prompt} "
          f"(city string {prompt_city!r})  |  tag {tag}")
    print(f"  images   : {len(tasks)} selected, {len(done)} already done, {len(pending)} to run")
    print(f"  output   : {out_csv}")
    print(f"  run state: {run_dir}")

    if args.dry_run:
        # ~1.1k input tokens of prompt + ~1.1k for a high-detail 640x640 image is the
        # observed ballpark for this pipeline; treat as an order-of-magnitude estimate.
        est_in = len(pending) * 2200
        est_out = len(pending) * (900 if not args.reasoning_effort else 2500)
        print(f"  estimate : ~{est_in:,} input tokens, ~{est_out:,} output tokens")
        if args.price_in and args.price_out:
            print(f"  cost     : ~${est_in / 1e6 * args.price_in + est_out / 1e6 * args.price_out:.2f}")
        else:
            print("  cost     : pass --price-in/--price-out (USD per 1M tokens) for an estimate")
        print("  (dry run -- no API calls made)")
        return 0

    analyzer = backend.make_analyzer(
        api_key=backend.load_api_key(),
        prompt_city=prompt_city,
        model=args.model,
        prompt_variant=args.prompt,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        json_mode=args.json_mode,
        timeout=args.timeout,
        detail=args.detail,
        thinking_budget=args.thinking_budget,
        use_files_api=args.files_api,
    )

    records = list(done.values())
    lock = threading.Lock()
    jsonl = open(jsonl_path, "a", encoding="utf-8")
    started = time.time()
    completed = 0
    interrupted = False

    def checkpoint(record):
        nonlocal completed
        with lock:
            records.append(record)
            jsonl.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            jsonl.flush()
            completed += 1
            done_n, total_n = len(records), len(tasks)
            status = "ok " if record["analysis_success"] else "FAIL"
            err = pd.to_numeric(pd.Series([record.get("distance_error_meters1")]),
                                errors="coerce").iloc[0]
            err_text = f"{err:8.0f}m" if pd.notna(err) else "     n/a"
            print(f"[{done_n:>5}/{total_n}] {status} {err_text}  {record['image_file'][:48]}"
                  + ("" if record["analysis_success"] else f"  <- {str(record.get('error'))[:90]}"))
            if completed % args.save_interval == 0:
                write_csv(records, out_csv)

    try:
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            futures = [
                pool.submit(run_one, task, analyzer, city_key, prompt_city, args, i % args.threads)
                for i, task in enumerate(pending)
            ]
            for future in as_completed(futures):
                checkpoint(future.result())
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted -- flushing what is done. Rerun the same command to resume.")
    finally:
        jsonl.close()

    frame = write_csv(records, out_csv)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump({
            "city": city_key, "prompt_city": prompt_city, "provider": args.provider,
            "model": args.model, "tag": tag,
            "prompt_variant": args.prompt, "temperature": args.temperature,
            "max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort,
            "json_mode": args.json_mode, "detail": args.detail,
            "thinking_budget": args.thinking_budget if args.provider == "gemini" else None,
            "files_api": args.files_api if args.provider == "gemini" else None,
            "effective_params": getattr(analyzer, "effective_params", lambda: {})(),
            "images_selected": len(tasks), "images_completed": len(records),
            "limit": args.limit, "sample": args.sample, "seed": args.seed,
            "elapsed_s": round(time.time() - started, 1),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "interrupted": interrupted,
        }, fh, indent=2, ensure_ascii=False)

    summarize(frame, time.time() - started, args)
    failed = len(frame) - int(frame["analysis_success"].fillna(False).astype(bool).sum())
    if failed:
        print(f"{failed} image(s) still failing -- rerun the same command to retry only those.")
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
