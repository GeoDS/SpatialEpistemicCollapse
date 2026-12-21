"""
Local VLM Analysis with Ollama

Uses Ollama with vision models (e.g. Qwen3-VL, LLaVA) for location prediction
from Google Street View images. No API key required.

Setup:
  1. Install Ollama: https://ollama.ai/download
  2. Start the server: ollama serve
  3. Pull a vision model: ollama pull qwen3-vl:8b

Usage:
  python experiment/5_local_ollama_vlm.py --city Seattle [--model qwen3-vl:8b] [--limit 100] [--threads 1]

Output (read directly by 6_calculate_CCI.py --results-dir results/predictions):
  results/predictions/ollama/gsv_{city}_ollama_results.csv
"""

import argparse
import os
import sys

import pandas as pd

from utils.batch_analyze_all import batch_analyze_all_images
from utils.ollama_vlm_analyzer import OllamaVLMAnalyzer


def main():
    parser = argparse.ArgumentParser(description="Analyze Street View images with a local Ollama vision model.")
    parser.add_argument("--city",    required=True, help="City name — must match the name used in step 3")
    parser.add_argument("--model",   default="qwen3-vl:8b", help="Ollama model name (default: qwen3-vl:8b)")
    parser.add_argument("--limit",   type=int, default=None, help="Max number of images to process (default: all)")
    parser.add_argument("--threads", type=int, default=1, help="Parallel requests to the Ollama server (default: 1)")
    args = parser.parse_args()

    analyzer = OllamaVLMAnalyzer(city_name=args.city, model=args.model)
    if analyzer.check_connection():
        print(f"Ollama is running. Available models: {analyzer.list_models()}")
    else:
        print("Ollama not running. Start it with: ollama serve")
        sys.exit(1)

    image_dir = f"gsv_{args.city}_bbox"
    results = batch_analyze_all_images(
        image_dir,
        args.city,
        max_workers=args.threads,
        save_interval=10,
        analyzer_type="ollama",
        max_retries=3,
        model=args.model,
        limit=args.limit,
    )
    out_dir = os.path.join("results", "predictions", "ollama")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"gsv_{args.city}_ollama_results.csv")
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
