"""
Launcher: one OS process per city, a few cities at a time.

This spawns run_city.py per city, caps how many run at once,
tees each city's output to its own log, and skips cities that are already finished.
Ctrl-C stops the pool and every child; rerunning resumes each city from its checkpoint.

Everything lands in results/runs/{tag}/ in the repository, which is ignored by git because
the raw CSVs total ~67 MB for a full sweep.

Typical use (from the repository root):

  # what will run, and in what order (no API calls)
  python experiment/utils/vlm_eval/run_all.py --model gpt-5-nano --dry-run

  # pilot: 40 images per city, 3 cities at a time
  python experiment/utils/vlm_eval/run_all.py --model gpt-5-nano --limit 40 --parallel 3 --threads 4

  # full run, cheapest cities first
  python experiment/utils/vlm_eval/run_all.py --model gpt-5-nano --parallel 2 --threads 8

  # where did it get to?
  python experiment/utils/vlm_eval/run_all.py --model gpt-5-nano --status

Concurrent in-flight requests = --parallel x --threads. Keep that under your account's
rate limit; the default is 2 x 4 = 8.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cities import CITIES, resolve_city_list  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repository root
RUN_CITY = os.path.join(HERE, "run_city.py")


def default_tag(model):
    return model.replace("/", "-").replace(".", "").replace("-", "")


def city_paths(city, tag, out_dir, run_dir):
    return {
        "csv": os.path.join(out_dir, f"gsv_{city}_{tag}_results.csv"),
        "jsonl": os.path.join(run_dir, f"{city}_{tag}.jsonl"),
        "meta": os.path.join(run_dir, f"{city}_{tag}.run.json"),
    }


def city_progress(city, tag, out_dir, run_dir, limit=None):
    """(completed, expected) for a city, read from its checkpoint."""
    expected = min(limit, CITIES[city]["n_images"]) if limit else CITIES[city]["n_images"]
    jsonl = city_paths(city, tag, out_dir, run_dir)["jsonl"]
    if not os.path.exists(jsonl):
        return 0, expected
    done = set()
    with open(jsonl, encoding="utf-8") as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("analysis_success"):
                done.add(record.get("image_file"))
    return len(done), expected


def build_command(city, args, out_dir, run_dir):
    cmd = [sys.executable, "-u", RUN_CITY,
           "--provider", args.provider,
           "--city", city,
           "--model", args.model,
           "--tag", args.tag,
           "--prompt", args.prompt,
           "--threads", str(args.threads),
           "--max-retries", str(args.max_retries),
           "--temperature", str(args.temperature),
           "--detail", args.detail,
           "--timeout", str(args.timeout),
           "--out-dir", out_dir,
           "--run-dir", run_dir,
           "--sample", args.sample,
           "--seed", str(args.seed)]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.max_tokens:
        cmd += ["--max-tokens", str(args.max_tokens)]
    if args.reasoning_effort:
        cmd += ["--reasoning-effort", args.reasoning_effort]
    if args.provider == "gemini":
        cmd += ["--thinking-budget", str(args.thinking_budget)]
    if args.files_api:
        cmd += ["--files-api"]
    if args.json_mode:
        cmd += ["--json-mode"]
    if args.images_root:
        cmd += ["--images-root", args.images_root]
    if args.price_in:
        cmd += ["--price-in", str(args.price_in)]
    if args.price_out:
        cmd += ["--price-out", str(args.price_out)]
    if args.dry_run:
        cmd += ["--dry-run"]
    return cmd


def run_city_process(city, args, out_dir, run_dir, log_dir, children):
    log_path = os.path.join(log_dir, f"{city}.log")
    cmd = build_command(city, args, out_dir, run_dir)
    started = time.time()
    print(f"  -> start {city}  (log: {log_path})")
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} "
                  f"{' '.join(cmd)} =====\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
        children[city] = proc
        code = proc.wait()
    children.pop(city, None)
    elapsed = (time.time() - started) / 60
    status = "done" if code == 0 else f"exit {code}"
    print(f"  <- {city}: {status} in {elapsed:.1f} min")
    return city, code


def print_status(cities, args, out_dir, run_dir):
    print(f"\n{'city':<16}{'done':>8}{'expected':>10}{'':>4}progress")
    total_done = total_expected = 0
    for city in cities:
        done, expected = city_progress(city, args.tag, out_dir, run_dir, args.limit)
        total_done += done
        total_expected += expected
        pct = done / expected * 100 if expected else 0
        bar = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
        csv_exists = os.path.exists(city_paths(city, args.tag, out_dir, run_dir)["csv"])
        print(f"{city:<16}{done:>8}{expected:>10}    [{bar}] {pct:5.1f}%"
              + ("" if csv_exists else "  (no CSV)"))
    pct = total_done / total_expected * 100 if total_expected else 0
    print(f"{'TOTAL':<16}{total_done:>8}{total_expected:>10}    {pct:5.1f}%")
    print(f"\noutput dir: {out_dir}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run many cities, one process each, N at a time.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--provider", choices=["openai", "gemini"], default="openai",
                        help="Which API to call; also picks the results root and subfolder")
    parser.add_argument("--model", required=True, help="Model id for that provider")
    parser.add_argument("--tag", help="Short label for filenames (default: derived from --model)")
    parser.add_argument("--cities", default="all", help="'all' or comma-separated city keys")
    parser.add_argument("--parallel", type=int, default=2, help="Cities running at the same time")
    parser.add_argument("--threads", type=int, default=4, help="Parallel requests inside each city")
    parser.add_argument("--order", choices=["asc", "desc", "name"], default="asc",
                        help="City order by image count ('asc' = cheapest first)")
    parser.add_argument("--prompt", choices=["zero", "one"], default="zero")
    parser.add_argument("--limit", type=int, help="Images per city (pilot runs)")
    parser.add_argument("--sample", choices=["random", "head", "boxes"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"],
                        help="openai only")
    parser.add_argument("--thinking-budget", type=int, default=0,
                        help="gemini only: 0 = thinking off, -1 = dynamic, n>0 = fixed budget")
    parser.add_argument("--files-api", action="store_true", help="gemini only")
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--detail", choices=["high", "low", "auto"], default="high")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--images-root")
    parser.add_argument("--results-root",
                        help="Default: results/runs in the repository (ignored by git)")
    parser.add_argument("--out-dir", help="Default: {results-root}/{tag}/{provider}")
    parser.add_argument("--run-dir", help="Default: {results-root}/{tag}/_run")
    parser.add_argument("--log-dir", help="Default: {run-dir}/logs")
    parser.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    parser.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    parser.add_argument("--force", action="store_true", help="Rerun cities that already look complete")
    parser.add_argument("--status", action="store_true", help="Print progress and exit")
    parser.add_argument("--dry-run", action="store_true", help="Plan only, no API calls")
    args = parser.parse_args(argv)
    args.tag = args.tag or default_tag(args.model)
    return args


def main(argv=None):
    args = parse_args(argv)
    base_dir = os.path.join(args.results_root or os.path.join(REPO_ROOT, "results", "runs"), args.tag)
    out_dir = args.out_dir or os.path.join(base_dir, args.provider)
    run_dir = args.run_dir or os.path.join(base_dir, "_run")
    log_dir = args.log_dir or os.path.join(run_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    cities = resolve_city_list(args.cities)
    if args.order == "asc":
        cities.sort(key=lambda c: CITIES[c]["n_images"])
    elif args.order == "desc":
        cities.sort(key=lambda c: -CITIES[c]["n_images"])
    else:
        cities.sort()

    if args.status:
        print_status(cities, args, out_dir, run_dir)
        return 0

    todo = []
    for city in cities:
        done, expected = city_progress(city, args.tag, out_dir, run_dir, args.limit)
        if done >= expected and not args.force:
            print(f"  skip {city}: already complete ({done}/{expected})")
            continue
        todo.append(city)

    if not todo:
        print("Nothing to do. Use --force to rerun completed cities.")
        print_status(cities, args, out_dir, run_dir)
        return 0

    planned = sum(min(args.limit, CITIES[c]["n_images"]) if args.limit else CITIES[c]["n_images"]
                  for c in todo)
    print(f"{args.provider}:{args.model} (tag {args.tag}) | prompt {args.prompt}"
          + (f" | thinking_budget {args.thinking_budget}" if args.provider == "gemini" else ""))
    print(f"{len(todo)} cities, ~{planned:,} images, "
          f"{args.parallel} cities x {args.threads} threads = "
          f"{args.parallel * args.threads} concurrent requests")
    print(f"output {out_dir}")
    print(f"state  {run_dir}")
    print(f"logs   {log_dir}\n")

    children = {}
    failures = []
    started = time.time()
    try:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = {pool.submit(run_city_process, c, args, out_dir, run_dir, log_dir, children): c
                       for c in todo}
            for future in as_completed(futures):
                city, code = future.result()
                if code != 0:
                    failures.append((city, code))
    except KeyboardInterrupt:
        print("\nInterrupted -- terminating running cities...")
        for city, proc in list(children.items()):
            proc.terminate()
            print(f"  terminated {city}")
        print("Rerun the same command to resume from checkpoints.")
        return 130

    print(f"\nAll launched cities finished in {(time.time() - started) / 60:.1f} min")
    if failures:
        print("Cities that exited non-zero (check their logs, then rerun to resume):")
        for city, code in failures:
            print(f"  {city}: exit {code}  ->  {os.path.join(log_dir, city + '.log')}")
    print_status(cities, args, out_dir, run_dir)
    if not args.dry_run:
        rel = os.path.relpath(base_dir, REPO_ROOT).replace("\\", "/")
        print("\nNext, from the repository root:")
        print(f"  python analysis/6_calculate_CCI.py --results-dir {rel}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
