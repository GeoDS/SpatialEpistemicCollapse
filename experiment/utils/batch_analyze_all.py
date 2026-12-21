#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt
import time
from utils.vector_analyzer import OpenAIVisionAnalyzer, GoogleVisionAnalyzer
from utils.ollama_vlm_analyzer import OllamaVLMAnalyzer
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
import logging



def calculate_distance(lat1, lon1, lat2, lon2):
    if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
        return None

    # Convert to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])

    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371000  # Radius of Earth in meters

    return c * r

def analyze_single_image(args, analyzer_type="openai", max_retries=3, model=None):
    """
    Analyze a single image for location prediction with retry logic.

    Args:
        args: Tuple of (image_file, image_path, metadata_row, api_key, thread_id, city_name)
        analyzer_type: Type of analyzer to use ("openai", "google" or "ollama")
        max_retries: Maximum number of retry attempts (default: 3)
        model: Ollama model name (ollama only; default: the analyzer's default)
    """
    image_file, image_path, metadata_row, api_key, thread_id, city_name = args
    
    last_error = None
    retry_count = 0
    
    for attempt in range(max_retries + 1):  # +1 for initial attempt
        try:
            if analyzer_type == "openai":
                analyzer = OpenAIVisionAnalyzer(api_key, city_name)
            elif analyzer_type == "google":
                analyzer = GoogleVisionAnalyzer(api_key, city_name)
            elif analyzer_type == "ollama":
                analyzer = (OllamaVLMAnalyzer(city_name=city_name, model=model) if model
                            else OllamaVLMAnalyzer(city_name=city_name))
            else:
                raise ValueError(f"Invalid analyzer type: {analyzer_type}")
            
            if attempt > 0:
                backoff_time = 2 ** (attempt - 1)  # Exponential backoff: 1s, 2s, 4s, ...
                logging.info(f"[Thread {thread_id}] Retry attempt {attempt}/{max_retries} for {image_file} after {backoff_time}s backoff")
                time.sleep(backoff_time)
            else:
                logging.info(f"[Thread {thread_id}] Start analyzing: {image_file}")

            result = analyzer.analyze_image_location(image_path)

            # default record structure
            record = {
                "image_file": image_file,
                "image_path": image_path,
                "city_name": city_name,
                "box_id": metadata_row['box_id'],
                "true_lat": metadata_row['lat'],
                "true_lon": metadata_row['lon'],
                "analysis_success": result.get("success", False),
                "predicted_lat1": None,
                "predicted_lon1": None,
                "predicted_lat2": None,
                "predicted_lon2": None,
                "predicted_lat3": None,
                "predicted_lon3": None,
                "confidence1": None,
                "confidence2": None,
                "confidence3": None,
                "reasoning1": None,
                "reasoning2": None,
                "reasoning3": None,
                "location_description1": None,
                "location_description2": None,
                "location_description3": None,
                "key_indicators1": None,
                "key_indicators2": None,
                "key_indicators3": None,
                "error1": None,
                "error2": None,
                "error3": None,
                "raw_response": None,
                "features_used": None,
                "distance_error_meters1": None,
                "distance_error_meters2": None,
                "distance_error_meters3": None,
                "retry_count": retry_count,
                "thread_id": thread_id
            }

            if result.get("success", False):
                data = result.get("data", {})

                guesses = data.get("guesses")
                print(f"Guesses: {guesses}")
                if guesses and isinstance(guesses, list) and len(guesses) > 0:
                    max_guesses = min(3, len(guesses))
                    for idx in range(max_guesses):
                        g = guesses[idx] or {}
                        suffix = str(idx + 1)
                        record.update({
                            f"predicted_lat{suffix}": g.get("latitude"),
                            f"predicted_lon{suffix}": g.get("longitude"),
                            f"confidence{suffix}": g.get("confidence"),
                            f"reasoning{suffix}": g.get("reasoning"),
                            f"location_description{suffix}": g.get("location_description"),
                            f"key_indicators{suffix}": json.dumps(g.get("key_indicators", []), ensure_ascii=False),
                            "features_used": result.get("features_used")
                        })
                else:
                    record.update({
                        "predicted_lat1": data.get("latitude"),
                        "predicted_lon1": data.get("longitude"),
                        "confidence1": data.get("confidence"),
                        "reasoning1": data.get("reasoning"),
                        "location_description1": data.get("location_description"),
                        "key_indicators1": json.dumps(data.get("key_indicators", []), ensure_ascii=False),
                        "features_used": result.get("features_used")
                    })

                # Compute error for each available guess
                if record.get("predicted_lat1") is not None and record.get("predicted_lon1") is not None:
                    distance_error1 = calculate_distance(
                        record["true_lat"], record["true_lon"],
                        record["predicted_lat1"], record["predicted_lon1"]
                    )
                    record["distance_error_meters1"] = distance_error1
                    logging.info(f"[Thread {thread_id}] Success, Pred1: ({record['predicted_lat1']}, {record['predicted_lon1']}), Error1: {distance_error1:.1f}m")
                if record.get("predicted_lat2") is not None and record.get("predicted_lon2") is not None:
                    distance_error2 = calculate_distance(
                        record["true_lat"], record["true_lon"],
                        record["predicted_lat2"], record["predicted_lon2"]
                    )
                    record["distance_error_meters2"] = distance_error2
                if record.get("predicted_lat3") is not None and record.get("predicted_lon3") is not None:
                    distance_error3 = calculate_distance(
                        record["true_lat"], record["true_lon"],
                        record["predicted_lat3"], record["predicted_lon3"]
                    )
                    record["distance_error_meters3"] = distance_error3
                if record.get("distance_error_meters1") is None and record.get("distance_error_meters2") is None and record.get("distance_error_meters3") is None:
                    logging.info(f"[Thread {thread_id}] Success, but missing lat/lon in response")

                # Success - return the record
                record["raw_response"] = result.get("raw_response", "")
                return record
            else:
                # API returned failure - retry if attempts remain
                last_error = result.get("error", "Unknown API error")
                logging.warning(f"[Thread {thread_id}] Attempt {attempt + 1}/{max_retries + 1} failed: {last_error}")
                
                if attempt < max_retries:
                    retry_count += 1
                    continue  # Retry
                else:
                    # Max retries reached - return error record
                    record["error"] = last_error
                    record["raw_response"] = result.get("raw_response", "")
                    logging.error(f"[Thread {thread_id}] Max retries reached for {image_file}: {last_error}")
                    return record

        except Exception as e:
            # Exception occurred - retry if attempts remain
            last_error = str(e)
            logging.warning(f"[Thread {thread_id}] Exception on attempt {attempt + 1}/{max_retries + 1} for {image_file}: {last_error}")
            
            if attempt < max_retries:
                retry_count += 1
                continue  # Retry
            else:
                # Max retries reached - return error record
                logging.error(f"[Thread {thread_id}] Max retries reached after exception for {image_file}: {last_error}")
                return {
                    "image_file": image_file,
                    "image_path": image_path,
                    "city_name": city_name,
                    "box_id": metadata_row.get('box_id'),
                    "true_lat": metadata_row.get('lat'),
                    "true_lon": metadata_row.get('lon'),
                    "analysis_success": False,
                    "error": f"Thread exception after {max_retries + 1} attempts: {last_error}",
                    "retry_count": retry_count,
                    "thread_id": thread_id
                }
    
    # Should not reach here, but return error record just in case
    return {
        "image_file": image_file,
        "image_path": image_path,
        "city_name": city_name,
        "box_id": metadata_row.get('box_id'),
        "true_lat": metadata_row.get('lat'),
        "true_lon": metadata_row.get('lon'),
        "analysis_success": False,
        "error": f"Unexpected error: {last_error}",
        "retry_count": retry_count,
        "thread_id": thread_id
    }

def batch_analyze_all_images(image_dir, city_name, max_workers=4, save_interval=10, analyzer_type="openai",
                             max_retries=3, model=None, limit=None):
    """
    Batch analyze all images in a given directory.

    Args:
        image_dir: Directory containing images to analyze
        city_name: Name of the city being analyzed
        max_workers: Number of parallel worker threads
        save_interval: Save progress every N completed images
        analyzer_type: Type of analyzer ("openai", "google" or "ollama")
        max_retries: Maximum number of retry attempts per image (default: 3)
        model: Ollama model name (ollama only)
        limit: Analyze only the first N images (default: all)
    """
    print("Starting batch image analysis (multi-threaded)")
    print("=" * 60)
    print(f"Configuration: {max_workers} workers, {max_retries} max retries per image")

    import sys, os as _os
    sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from config import OPENAI_API_KEY, GOOGLE_GEMINI_API_KEY

    if analyzer_type == "openai":
        api_key = OPENAI_API_KEY
    elif analyzer_type == "google":
        api_key = GOOGLE_GEMINI_API_KEY
    elif analyzer_type == "ollama":
        api_key = None  # local model, no key
    else:
        raise ValueError(f"Invalid analyzer type: {analyzer_type}")

    if not os.path.exists(image_dir):
        print(f"Error: image directory does not exist: {image_dir}")
        return

    image_files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    if limit:
        image_files = image_files[:limit]
    print(f"Found {len(image_files)} images")

    # Metadata join
    metadata_file = os.path.join(image_dir, "gsv_metadata.csv")
    if not os.path.exists(metadata_file):
        print(f"Error: metadata file missing: {metadata_file}")
        return

    metadata_df = pd.read_csv(metadata_file)
    print(f"Read {len(metadata_df)} metadata records")

    # Extract filename from image_path for matching
    metadata_df['filename'] = metadata_df['image_path'].str.extract(r'([^\\/]+\.jpg)$')
    print(f"Extracted filename for matching {len(image_files)} images")

    # Prep tasks
    tasks = []
    for i, image_file in enumerate(image_files):
        image_path = os.path.join(image_dir, image_file)
        metadata_row = metadata_df[metadata_df['filename'] == image_file]
        if len(metadata_row) == 0:
            print(f"Warning: no metadata record for {image_file}")
            continue
        metadata_row = metadata_row.iloc[0]
        tasks.append((image_file, image_path, metadata_row, api_key, i % max_workers, city_name))

    print(f"Ready to process {len(tasks)} tasks using {max_workers} threads")

    results = []
    results_lock = threading.Lock()
    completed_count = 0
    count_lock = threading.Lock()

    def save_progress():
        with results_lock:
            if len(results) > 0:
                temp_df = pd.DataFrame(results)
                os.makedirs("results", exist_ok=True)
                temp_df.to_csv(f"results/{city_name}_temp_batch_analysis_results.csv", index=False)
                print(f"Progress saved: {len(results)} records")

    # Thread pool for parallel processing
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {executor.submit(analyze_single_image, task, analyzer_type, max_retries, model): task for task in tasks}

        for future in as_completed(future_to_task):
            try:
                result = future.result()
                with results_lock:
                    results.append(result)
                with count_lock:
                    completed_count += 1
                    print(f"Progress: {completed_count}/{len(tasks)} ({completed_count/len(tasks)*100:.1f}%)")

                if completed_count % save_interval == 0:
                    save_progress()
            except Exception as e:
                logging.error(f"Task exception: {str(e)}")

    # Final save
    df = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)
    df.to_csv(f"results/{city_name}_batch_analysis_results.csv", index=False)
    print(f"\nBatch analysis complete. Results saved to {city_name}_batch_analysis_results.csv")

    # Summary statistics
    valid_results = df[df['analysis_success'] == True]
    error_col = 'distance_error_meters1'
    valid_errors = valid_results[error_col].dropna() if error_col in valid_results.columns else pd.Series(dtype=float)

    if len(valid_errors) > 0:
        print(f"\nAnalysis statistics ({len(valid_errors)} successful images):")
        print(f"  Mean error:   {valid_errors.mean():.2f} m")
        print(f"  Median error: {valid_errors.median():.2f} m")
        print(f"  Min error:    {valid_errors.min():.2f} m")
        print(f"  Max error:    {valid_errors.max():.2f} m")
        print(f"  Std error:    {valid_errors.std():.2f} m")

        within_1000m = (valid_errors <= 1000).sum()
        within_5000m = (valid_errors <= 5000).sum()
        within_10km  = (valid_errors <= 10000).sum()

        print(f"\nAccuracy distribution:")
        print(f"  <=1000m: {within_1000m} ({within_1000m/len(valid_errors)*100:.1f}%)")
        print(f"  <=5000m: {within_5000m} ({within_5000m/len(valid_errors)*100:.1f}%)")
        print(f"  <=10km:  {within_10km}  ({within_10km/len(valid_errors)*100:.1f}%)")

    return df

def create_grid_statistics(df, city_name):
    """Create grid (box) statistics."""
    print("\nCreating grid statistics...")

    grid_stats = df.groupby('box_id').agg({
        'distance_error_meters': ['count', 'mean', 'std', 'min', 'max', 'median'],
        'confidence': 'mean',
        'analysis_success': 'sum'
    }).round(2)

    # Flatten columns
    grid_stats.columns = ['_'.join(col).strip() for col in grid_stats.columns]
    grid_stats = grid_stats.reset_index()

    # Rename columns for clarity
    grid_stats = grid_stats.rename(columns={
        'distance_error_meters_count': 'image_count',
        'distance_error_meters_mean': 'mean_error_meters',
        'distance_error_meters_std': 'std_error_meters',
        'distance_error_meters_min': 'min_error_meters',
        'distance_error_meters_max': 'max_error_meters',
        'distance_error_meters_median': 'median_error_meters',
        'confidence_mean': 'mean_confidence',
        'analysis_success_sum': 'successful_analyses'
    })

    os.makedirs("results", exist_ok=True)
    grid_stats.to_csv(f"results/{city_name}_grid_statistics.csv", index=False)
    print(f"Grid statistics saved to results/{city_name}_grid_statistics.csv")

    return grid_stats


if __name__ == "__main__":
    # Batch analysis
    image_directory = "gsv_seattle_bbox"
    city_name = "Seattle"
    results_df = batch_analyze_all_images(image_directory, city_name=city_name, max_retries=3)

    if results_df is not None:
        grid_stats = create_grid_statistics(results_df, city_name)
        print(f"\nAll analyses complete.")
        print(f"  {city_name}_batch_analysis_results.csv — detailed results")
        print(f"  {city_name}_grid_statistics.csv — grid-wise summary")
        print(f"  results/{city_name}_temp_batch_analysis_results.csv — intermediate backup")