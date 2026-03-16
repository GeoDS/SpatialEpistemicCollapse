"""
Usage:
  python 4_requestLLMs.py --city Seattle --analyzer openai [--threads 10]
  python 4_requestLLMs.py --city Seattle --analyzer google [--threads 4]

Output:
  gsv_{city}_bbox/gsv_{analyzer}_results.csv
"""

import argparse

import pandas as pd

from utils.batch_analyze_all import batch_analyze_all_images


def main():
    parser = argparse.ArgumentParser(description="Batch-analyze Street View images with a cloud LLM.")
    parser.add_argument("--city",     required=True, help="City name — must match the name used in step 3")
    parser.add_argument("--analyzer", required=True, choices=["openai", "google"], help="LLM backend to use")
    parser.add_argument("--threads",  type=int, default=4, help="Number of parallel worker threads (default: 4)")
    args = parser.parse_args()

    image_dir = f"gsv_{args.city}_bbox"
    results = batch_analyze_all_images(
        image_dir,
        args.city,
        max_workers=args.threads,
        save_interval=10,
        analyzer_type=args.analyzer,
        max_retries=3,
    )
    out_path = f"{image_dir}/gsv_{args.analyzer}_results.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
