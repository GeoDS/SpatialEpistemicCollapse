"""
Local VLM Analysis with Ollama

Uses Ollama with vision models (e.g. Qwen2.5-VL, LLaVA) for location prediction
from Google Street View images. No API key required.

Setup:
  1. Install Ollama: https://ollama.ai/download
  2. Start the server: ollama serve
  3. Pull a vision model: ollama pull qwen2.5-vl:7b

Usage:
  python 5_local_ollama_vlm.py --city Seattle [--model qwen2.5-vl:7b] [--limit 100]

Output:
  results/{city}_ollama_{model}_results.csv
"""

import argparse
import os
from math import asin, cos, radians, sin, sqrt

import pandas as pd

from utils.ollama_vlm_analyzer import OllamaVLMAnalyzer


def haversine(lat1, lon1, lat2, lon2):
    """Return distance in meters between two coordinates."""
    if any(pd.isna([lat1, lon1, lat2, lon2])):
        return None
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * asin(sqrt(a)) * 6371000


def batch_analyze(image_dir, city_name, model, limit=None):
    """
    Analyze images in a directory using a local Ollama vision model.

    Args:
        image_dir: Directory containing Street View images.
        city_name: City name passed to the analyzer for context.
        model: Ollama model name (must be pulled first).
        limit: Max number of images to process (None = all).

    Returns:
        DataFrame with predictions and distance errors where ground truth is available.
    """
    analyzer = OllamaVLMAnalyzer(city_name=city_name, model=model)

    images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if limit:
        images = images[:limit]

    metadata_path = os.path.join(image_dir, "gsv_metadata.csv")
    metadata = pd.read_csv(metadata_path) if os.path.exists(metadata_path) else None
    if metadata is not None:
        metadata['filename'] = metadata['image_path'].str.extract(r'([^\\/]+\.jpg)$')

    results = []
    for i, img_file in enumerate(images):
        print(f"\r[{i+1}/{len(images)}] Processing {img_file}...", end="")

        result = analyzer.analyze_image_location(os.path.join(image_dir, img_file))

        true_lat, true_lon = None, None
        if metadata is not None:
            match = metadata[metadata['filename'] == img_file]
            if len(match) > 0:
                true_lat, true_lon = match.iloc[0]['lat'], match.iloc[0]['lon']

        record = {"image_file": img_file, "success": result["success"],
                  "true_lat": true_lat, "true_lon": true_lon}

        if result["success"]:
            guesses = result["data"].get("guesses", [])
            if guesses:
                g = guesses[0]
                record.update({
                    "pred_lat": g.get("latitude"),
                    "pred_lon": g.get("longitude"),
                    "confidence": g.get("confidence"),
                    "description": g.get("location_description"),
                })
        else:
            record["error"] = result.get("error")

        results.append(record)

    print("\nDone!")
    df = pd.DataFrame(results)
    df['error_meters'] = df.apply(
        lambda r: haversine(r['true_lat'], r['true_lon'], r.get('pred_lat'), r.get('pred_lon')),
        axis=1,
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="Analyze Street View images with a local Ollama vision model.")
    parser.add_argument("--city",  required=True, help="City name — must match the name used in step 3")
    parser.add_argument("--model", default="qwen2.5-vl:7b", help="Ollama model name (default: qwen2.5-vl:7b)")
    parser.add_argument("--limit", type=int, default=None, help="Max number of images to process (default: all)")
    args = parser.parse_args()

    image_dir = f"gsv_{args.city}_bbox"

    analyzer = OllamaVLMAnalyzer(city_name=args.city, model=args.model)
    if analyzer.check_connection():
        print(f"Ollama is running. Available models: {analyzer.list_models()}")
    else:
        print("Ollama not running. Start it with: ollama serve")
        exit(1)

    results_df = batch_analyze(image_dir=image_dir, city_name=args.city, model=args.model, limit=args.limit)

    valid = results_df['error_meters'].dropna()
    if len(valid) > 0:
        print(f"\nError Statistics:")
        print(f"  Mean:   {valid.mean():.0f} m")
        print(f"  Median: {valid.median():.0f} m")
        print(f"  <=1km:  {(valid <= 1000).sum()}/{len(valid)}")
        print(f"  <=5km:  {(valid <= 5000).sum()}/{len(valid)}")

    os.makedirs("results", exist_ok=True)
    model_tag = args.model.replace(":", "_").replace("/", "_")
    out_path = f"results/{args.city}_ollama_{model_tag}_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
