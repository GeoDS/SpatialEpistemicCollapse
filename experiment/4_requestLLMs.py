"""
Usage:
  python experiment/4_requestLLMs.py --city Seattle --analyzer openai [--threads 10]
  python experiment/4_requestLLMs.py --city Seattle --analyzer google [--threads 4]

Output (read directly by 6_calculate_CCI.py --results-dir results/predictions):
  results/predictions/openai/gsv_{city}_openai_results.csv   (--analyzer openai)
  results/predictions/gemini/gsv_{city}_gemini_results.csv   (--analyzer google)
"""

import argparse
import os

import pandas as pd

from utils.batch_analyze_all import batch_analyze_all_images

# Sub-folder and file label per analyzer, matching data/sample_datasets/
MODEL_FOLDER = {"openai": "openai", "google": "gemini"}


def main():
    parser = argparse.ArgumentParser(description="Batch-analyze Street View images with a cloud LLM.")
    parser.add_argument("--city",     required=True, help="City name — must match the name used in step 3")
    parser.add_argument("--analyzer", required=True, choices=["openai", "google"], help="LLM backend to use")
    parser.add_argument("--threads",  type=int, default=4, help="Number of parallel worker threads (default: 4)")
    parser.add_argument("--limit",    type=int, default=None, help="Analyze only the first N images (default: all)")
    args = parser.parse_args()

    image_dir = f"gsv_{args.city}_bbox"
    results = batch_analyze_all_images(
        image_dir,
        args.city,
        max_workers=args.threads,
        save_interval=10,
        analyzer_type=args.analyzer,
        max_retries=3,
        limit=args.limit,
    )
    folder = MODEL_FOLDER[args.analyzer]
    out_dir = os.path.join("results", "predictions", folder)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"gsv_{args.city}_{folder}_results.csv")
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
