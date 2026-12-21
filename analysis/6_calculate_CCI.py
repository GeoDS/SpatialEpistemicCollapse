"""
Compute the Central Collapse Index (CCI) from LLM prediction CSVs.

Uses the direct-use approach for out-of-bounds predictions:
  - Out-of-bounds predictions are retained as-is.
  - They do NOT contribute to the top-attractor box selection.
  - They DO contribute to the D_pull distance calculation using their raw coordinates.

Toponym-resolution failures (predictions more than --max-km, default 200 km, from
the centroid of the study region) are excluded from D_pull and from the error
statistics, and their rate is written to {output_dir}/toponym_failure_rates.csv.

Each sub-folder of results_dir is treated as one model (e.g. gemini/, openai/,
ollama/, gpt5nano/); its name is written to the `subfolder` column.

Usage:
  python analysis/6_calculate_CCI.py [--results-dir results/predictions] [--output-dir DIR] [--k 1,3,5,7] [--max-km 200]

Output (written to --output-dir, which defaults to --results-dir):
  {output_dir}/cci_guess1_results.csv      CCI computed from the first candidate of every image
  {output_dir}/cci_guess2_results.csv      ... from the second candidate
  {output_dir}/cci_guess3_results.csv      ... from the third candidate
  {output_dir}/cci_best_guess_results.csv  ... from the candidate with the lowest mean error
  {output_dir}/toponym_failure_rates.csv   share of predictions beyond --max-km per city and model
"""

import argparse
import glob
import os
import warnings
from math import asin, cos, radians, sin, sqrt

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from tqdm import tqdm

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Distance utilities
# ---------------------------------------------------------------------------

def haversine_meters(lat1, lon1, lat2, lon2):
    """Return distance in meters between two coordinates (Haversine formula)."""
    if any(pd.isna([lat1, lon1, lat2, lon2])):
        return np.nan
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * asin(sqrt(a)) * 6371000


def mean_pairwise_dist(coords):
    """
    Compute mean pairwise geodesic distance in km between all coordinate pairs.
    Uses vectorized haversine; samples up to 1 000 points for very large inputs.
    """
    n = len(coords)
    if n < 2:
        return 0.0

    coords_array = np.array(coords)

    if n > 5000:
        max_pairs = 50000
        n_pairs = n * (n - 1) // 2
        if n_pairs > max_pairs:
            np.random.seed(42)
            indices = np.random.choice(n, size=min(1000, n), replace=False)
            coords_array = coords_array[indices]
            n = len(coords_array)
            tqdm.write(f"  Sampling {n} coordinates for pairwise distance calculation")

    lat_rad = np.radians(coords_array[:, 0])
    lon_rad = np.radians(coords_array[:, 1])

    dists = []
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        dlat = lat_rad[j] - lat_rad[i]
        dlon = lon_rad[j] - lon_rad[i]
        a = np.sin(dlat / 2) ** 2 + np.cos(lat_rad[i]) * np.cos(lat_rad[j]) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        dists.extend((c * 6371).tolist())

    return np.mean(dists) if dists else 0.0


# ---------------------------------------------------------------------------
# Core spatial logic
# ---------------------------------------------------------------------------

def count_predictions_per_box_direct_use(predicted_coords, shapefile_gdf, verbose=False):
    """
    Assign predictions to grid boxes via spatial join.

    Only valid predictions (those landing inside a box) count toward the top-attractor
    selection. Out-of-bounds predictions are returned separately for D_pull calculation.

    Returns:
        box_counts (DataFrame): columns ['box_id', 'predicted_count'] for valid predictions.
        num_invalid (int): number of out-of-bounds predictions.
        invalid_coords (list): raw (lat, lon) tuples of out-of-bounds predictions.
    """
    if len(predicted_coords) == 0:
        return pd.DataFrame({'box_id': [], 'predicted_count': []}), 0, []

    shapefile_copy = shapefile_gdf.copy()
    if shapefile_copy.crs is None:
        shapefile_copy = shapefile_copy.set_crs('EPSG:4326')

    pred_gdf = gpd.GeoDataFrame(
        geometry=[Point(lon, lat) for lat, lon in predicted_coords],
        crs='EPSG:4326',
    )
    if pred_gdf.crs != shapefile_copy.crs:
        pred_gdf = pred_gdf.to_crs(shapefile_copy.crs)

    joined = gpd.sjoin(pred_gdf, shapefile_copy[['box_id', 'geometry']], how='left', predicate='within')

    valid_box_counts = joined['box_id'].dropna().value_counts()
    invalid_mask = joined['box_id'].isna()
    num_invalid = invalid_mask.sum()
    invalid_coords = []

    if num_invalid > 0:
        invalid_indices = joined[invalid_mask].index
        invalid_coords = [predicted_coords[i] for i in invalid_indices]
        if verbose:
            tqdm.write(
                f"    Retained {num_invalid} out-of-bounds predictions "
                "(excluded from top-attractor selection, included in D_pull)"
            )

    box_counts = valid_box_counts.reset_index()
    box_counts.columns = ['box_id', 'predicted_count']
    return box_counts, num_invalid, invalid_coords


def collapse_index_from_df(true_coords, df, pred_col='predicted_count', k=3, invalid_coords=None):
    """
    Compute the Top-K Geo-Spatial Collapse Index (GSCI).

    Top-K box selection is based only on valid prediction counts.
    Out-of-bounds prediction coordinates are appended to pred_coords for D_pull.

    Args:
        true_coords: list of (lat, lon) true locations.
        df: GeoDataFrame with 'box_id', geometry, and a predicted-count column.
        pred_col: name of the count column (default: 'predicted_count').
        k: number of top dominant attractor grids (default: 3).
        invalid_coords: list of (lat, lon) for out-of-bounds predictions.

    Returns:
        dict with D_true, D_pull, collapse_index, top-k metadata.
    """
    centroids = df.geometry.centroid
    centers_latlon = [(c.y, c.x) for c in centroids]
    grid_counts = df[pred_col].values

    order = np.argsort(grid_counts)[::-1]
    topk_idx = order[:k]
    top_k_centers = [centers_latlon[i] for i in topk_idx]
    top_k_counts = [grid_counts[i] for i in topk_idx]
    top_k_box_ids = list(df.iloc[topk_idx]['box_id'])

    D_true = mean_pairwise_dist(true_coords)

    # Build predicted coordinate list weighted by box counts
    pred_coords = []
    for idx, count in enumerate(grid_counts):
        pred_coords.extend([centers_latlon[idx]] * int(round(count)))

    # Append out-of-bounds predictions at their raw coordinates
    if invalid_coords:
        pred_coords.extend(invalid_coords)

    if len(pred_coords) == 0:
        return {
            "D_true(km)": D_true,
            "D_pull(km)": 0.0,
            "collapse_index": np.nan,
            "top_k_box_ids": top_k_box_ids,
            "top_k_centers": top_k_centers,
            "counts": top_k_counts,
        }

    # Vectorized D_pull calculation
    pred_array = np.array(pred_coords)
    attractors_array = np.array(top_k_centers)
    pred_lat_rad = np.radians(pred_array[:, 0])
    pred_lon_rad = np.radians(pred_array[:, 1])
    attr_lat_rad = np.radians(attractors_array[:, 0])
    attr_lon_rad = np.radians(attractors_array[:, 1])

    pull_dists = []
    batch_size = 1000
    for i in range(0, len(pred_array), batch_size):
        end_i = min(i + batch_size, len(pred_array))
        b_lat = pred_lat_rad[i:end_i]
        b_lon = pred_lon_rad[i:end_i]
        dlat = attr_lat_rad[None, :] - b_lat[:, None]
        dlon = attr_lon_rad[None, :] - b_lon[:, None]
        a = np.sin(dlat / 2) ** 2 + np.cos(b_lat[:, None]) * np.cos(attr_lat_rad[None, :]) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        pull_dists.extend(np.min(c * 6371, axis=1).tolist())

    D_pull = np.mean(pull_dists)
    GSCI_k = 1 - (D_pull / D_true) if D_true > 0 else np.nan

    return {
        "D_true(km)": D_true,
        "D_pull(km)": D_pull,
        "collapse_index": GSCI_k,
        "top_k_box_ids": top_k_box_ids,
        "top_k_centers": top_k_centers,
        "counts": top_k_counts,
    }


# ---------------------------------------------------------------------------
# City name normalization
# ---------------------------------------------------------------------------

CITY_MAPPING = {
    'atlanta': 'Atlanta',
    'chicago': 'Chicago',
    'denver': 'Denver',
    'el_paso': 'El_Paso', 'elpaso': 'El_Paso',
    'juárez': 'Juarez', 'juarez': 'Juarez', 'Juárez': 'Juarez',
    'las_vegas': 'Las_Vegas', 'lasvegas': 'Las_Vegas',
    'los': 'LosAngeles', 'los_angeles': 'LosAngeles', 'losangeles': 'LosAngeles',
    'madison': 'Madison',
    'miami': 'Miami',
    'minneapolis': 'Minneapolis',
    'nyc': 'NYC', 'new_york': 'NYC', 'new_york_city': 'NYC',
    'newyork': 'NYC', 'newyorkcity': 'NYC',
    'orlean': 'Orleans_Parish', 'orleans': 'Orleans_Parish',
    'orleans_parish': 'Orleans_Parish', 'orlean_parish': 'Orleans_Parish',
    'orleansparish': 'Orleans_Parish',
    'saint_paul': 'Saint_Paul', 'saintpaul': 'Saint_Paul',
    'st_paul': 'Saint_Paul', 'stpaul': 'Saint_Paul',
    'san': 'San_Francisco', 'san_francisco': 'San_Francisco', 'sanfrancisco': 'San_Francisco',
    'seattle': 'Seattle',
    'washington_dc': 'Washington_DC', 'washington': 'Washington_DC',
    'washington_d.c.': 'Washington_DC', 'washington_d.c': 'Washington_DC', 'dc': 'Washington_DC',
}


def normalize_city_name(city_name):
    if city_name is None:
        return None
    city_lower = city_name.lower().strip()
    if city_lower in CITY_MAPPING:
        return CITY_MAPPING[city_lower]
    city_no_underscore = city_lower.replace('_', '')
    if city_no_underscore in CITY_MAPPING:
        return CITY_MAPPING[city_no_underscore]
    return city_name


def extract_city_name_from_filename(filename):
    """Extract and normalize the city name from a results CSV filename."""
    basename = os.path.basename(filename).replace('.csv', '')

    if basename.startswith('gsv_'):
        parts = basename.split('_')
        if len(parts) >= 3:
            p1, p2 = parts[1], parts[2]
            if p1 == 'Saint' and p2 == 'Paul':
                return normalize_city_name('Saint_Paul')
            if p1 == 'Washington' and p2 == 'DC':
                return normalize_city_name('Washington_DC')
            if p1 == 'El' and p2 == 'Paso':
                return normalize_city_name('El_Paso')
            if p1 == 'Las' and p2 == 'Vegas':
                return normalize_city_name('Las_Vegas')
            if p1.lower() == 'los':
                if p2.lower() == 'angeles':
                    return normalize_city_name('Los_Angeles')
                return normalize_city_name('Los')
            if p1 == 'Orleans' and p2 == 'Parish':
                return normalize_city_name('Orleans_Parish')
            if p1 == 'Orlean' and p2 == 'Parish':
                return normalize_city_name('Orleans_Parish')
            if p1.lower() == 'san':
                if p2.lower() == 'francisco':
                    return normalize_city_name('San_Francisco')
                return normalize_city_name('San')
            return normalize_city_name(p1)

    for suffix in ['_temp_batch_analysis_results', '_batch_analysis_results',
                   '_ollama_results', '_openai_results', '_gpt4o_results']:
        if suffix in basename:
            city = basename.replace(suffix, '').replace('gsv_', '')
            return normalize_city_name(city)

    return None


def _grid_box_stem_variants(city_name):
    """
    Normalized names may not match on-disk filenames (e.g. Juarez vs Juárez).
    Return stems to try in order.
    """
    variants = [city_name]
    if city_name == 'Juarez':
        variants.append('Juárez')
    elif city_name == 'Juárez':
        variants.append('Juarez')
    return variants


def find_shapefile(city_name):
    """Find the grid-box shapefile for a given city."""
    candidates = []
    for stem in _grid_box_stem_variants(city_name):
        candidates.extend([
            f"data/grid_boxes/{stem}_boxes_intersecting.geojson",
            f"gsv_{stem}_bbox/{stem}_boxes_intersecting.geojson",
            f"shapefiles/{stem}_boxes_intersectingWCount2.geojson",
        ])
    for path in candidates:
        if os.path.exists(path):
            return path
    for pattern in [f"**/*{city_name}*boxes*.geojson", f"**/*{city_name}*.geojson"]:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    return None


# ---------------------------------------------------------------------------
# Main processing pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute Central Collapse Index from LLM prediction CSVs.")
    parser.add_argument("--results-dir", default="results/predictions",
                        help="Directory with one sub-folder of prediction CSVs per model (default: results/predictions)")
    parser.add_argument("--output-dir",  default=None,
                        help="Directory for the CCI output files (default: the same as --results-dir)")
    parser.add_argument("--k",           default="1,3,5,7", help="Comma-separated k values for top-attractor selection (default: 1,3,5,7)")
    parser.add_argument("--max-km", type=float, default=200.0,
                        help="Toponym-resolution-failure threshold in km. Predictions further than this "
                             "from the centroid of the study region (e.g. Orleans Parish resolved to "
                             "Orleans, France) are excluded from D_pull and from the error statistics, and "
                             "their rate is reported per city and model. 0 disables the filter.")
    args = parser.parse_args()
    max_km = args.max_km

    k_values = [int(x.strip()) for x in args.k.split(",")]
    results_dir = args.results_dir
    # Keep derived files apart from the raw predictions when --output-dir is given
    output_dir = args.output_dir or results_dir
    os.makedirs(output_dir, exist_ok=True)

    all_results = {gt: [] for gt in ['guess1', 'guess2', 'guess3', 'best_guess']}

    # Collect input CSV files, excluding previously generated output files
    exclude_tags = ['topk_collapse_index', 'invalid_predictions_impact',
                    'three_methods_comparison', 'final_direct_use', 'cci_']
    csv_files = []
    for root, dirs, files in os.walk(results_dir):
        for file in files:
            if file.endswith('.csv') and not any(tag in file for tag in exclude_tags):
                csv_files.append(os.path.join(root, file))

    print(f"Found {len(csv_files)} CSV files to process")
    for f in csv_files[:10]:
        print(f"  - {f}")
    if len(csv_files) > 10:
        print(f"  ... and {len(csv_files) - 10} more")

    for csv_file in tqdm(csv_files, desc="Processing CSV files", unit="file"):
        try:
            # The model label is the name of the sub-folder holding the file
            # (e.g. gemini, openai, ollama, gpt5nano); files placed
            # directly in results_dir are labelled None.
            parent_dir = os.path.normpath(os.path.dirname(csv_file))
            subfolder_name = (os.path.basename(parent_dir)
                              if parent_dir != os.path.normpath(results_dir) else None)

            city_name = extract_city_name_from_filename(csv_file)
            if city_name is None:
                tqdm.write(f"  Warning: Could not extract city name from {csv_file}, skipping")
                continue

            file_basename = os.path.basename(csv_file)
            tqdm.write(f"\n{'='*80}")
            tqdm.write(f"Processing: {csv_file}")
            tqdm.write(f"City: {city_name}, subfolder: {subfolder_name or 'root'}")

            df = pd.read_csv(csv_file)
            tqdm.write(f"  Loaded {len(df)} records")

            if 'true_lat' not in df.columns:
                df['true_lat'] = np.nan
            if 'true_lon' not in df.columns:
                df['true_lon'] = np.nan

            true_coords_df = df[df['true_lat'].notna() & df['true_lon'].notna()]

            # Fallback: parse lat/lon from image filename
            if len(true_coords_df) == 0 and 'image_file' in df.columns:
                def parse_lat_lon(fname):
                    try:
                        stem = str(fname).replace('.jpg', '').replace('.jpeg', '').replace('.png', '')
                        parts = stem.split('_')
                        if len(parts) >= 4:
                            lat, lon = float(parts[2]), float(parts[3])
                            if -90 <= lat <= 90 and -180 <= lon <= 180:
                                return lat, lon
                    except (ValueError, IndexError):
                        pass
                    return np.nan, np.nan

                parsed = df['image_file'].apply(parse_lat_lon)
                df['true_lat'] = [p[0] for p in parsed]
                df['true_lon'] = [p[1] for p in parsed]
                true_coords_df = df[df['true_lat'].notna() & df['true_lon'].notna()]

            if len(true_coords_df) == 0:
                tqdm.write("  Warning: No valid true coordinates found, skipping")
                continue

            true_coords = true_coords_df[['true_lat', 'true_lon']].values.tolist()
            tqdm.write(f"  Found {len(true_coords)} true coordinates")

            # Centroid of the study region, used as the reference for the
            # toponym-resolution-failure test below.
            region_lat = float(np.mean([c[0] for c in true_coords]))
            region_lon = float(np.mean([c[1] for c in true_coords]))

            shapefile_path = find_shapefile(city_name)
            if shapefile_path is None:
                tqdm.write(f"  Warning: No shapefile found for {city_name}, skipping")
                continue

            tqdm.write(f"  Loading shapefile: {shapefile_path}")
            shapefiles = gpd.read_file(shapefile_path)

            if 'box_id' not in shapefiles.columns:
                tqdm.write("  Warning: Shapefile missing 'box_id' column, skipping")
                continue

            guess_configs = [
                ('guess1', 'predicted_lat1', 'predicted_lon1', 'distance_error_meters1'),
                ('guess2', 'predicted_lat2', 'predicted_lon2', 'distance_error_meters2'),
                ('guess3', 'predicted_lat3', 'predicted_lon3', 'distance_error_meters3'),
            ]

            file_all_results = {}

            for guess_type, lat_col, lon_col, err_col in guess_configs:
                if lat_col not in df.columns or lon_col not in df.columns:
                    continue

                pred_df = df[[lat_col, lon_col]].copy()
                pred_df.columns = ['lat', 'lon']
                pred_df = pred_df[pred_df['lat'].notna() & pred_df['lon'].notna()]

                if len(pred_df) == 0:
                    continue

                total_predictions = len(pred_df)

                # --- Toponym resolution failures -------------------------------
                # A prediction more than max_km from the study region centroid is
                # not a within-city hypothesis; it is the model resolving a
                # same-named place elsewhere. Reported as a rate, excluded from
                # D_pull and from the error statistics. Out-of-boundary predictions
                # within max_km are kept.
                guess_df = df[df[lat_col].notna() & df[lon_col].notna()].copy()
                num_toponym = 0
                if max_km and max_km > 0:
                    region_dist_km = pred_df.apply(
                        lambda r: haversine_meters(region_lat, region_lon, r['lat'], r['lon']) / 1000.0,
                        axis=1,
                    )
                    toponym_mask = region_dist_km > max_km
                    num_toponym = int(toponym_mask.sum())
                    if num_toponym > 0:
                        worst = region_dist_km[toponym_mask].max()
                        tqdm.write(
                            f"    {guess_type}: excluded {num_toponym} toponym-resolution failure(s) "
                            f"(>{max_km:g} km from region centroid; farthest {worst:.0f} km)"
                        )
                        pred_df = pred_df[~toponym_mask]
                        guess_df = guess_df[~toponym_mask.values]

                if len(pred_df) == 0:
                    continue

                predicted_coords = pred_df[['lat', 'lon']].values.tolist()
                if err_col not in guess_df.columns or guess_df[err_col].isna().any():
                    guess_df[err_col] = guess_df.apply(
                        lambda row: haversine_meters(
                            row['true_lat'], row['true_lon'], row[lat_col], row[lon_col]
                        ) if pd.notna(row['true_lat']) and pd.notna(row['true_lon'])
                           and pd.notna(row[lat_col]) and pd.notna(row[lon_col])
                        else np.nan,
                        axis=1,
                    )

                box_counts, num_invalid, invalid_coords = count_predictions_per_box_direct_use(
                    predicted_coords, shapefiles, verbose=True
                )
                shapefilesWCounts = shapefiles.merge(box_counts, on='box_id', how='left')
                shapefilesWCounts['predicted_count'] = shapefilesWCounts['predicted_count'].fillna(0.0)

                valid_errors = guess_df[err_col].dropna()
                mean_error_m   = valid_errors.mean()   if len(valid_errors) > 0 else np.nan
                median_error_m = valid_errors.median() if len(valid_errors) > 0 else np.nan

                tqdm.write(
                    f"    {guess_type}: total={total_predictions}, valid={total_predictions - num_invalid}, "
                    f"invalid={num_invalid}, mean error={mean_error_m:.0f}m, median={median_error_m:.0f}m"
                    if not np.isnan(mean_error_m) else
                    f"    {guess_type}: total={total_predictions}, valid={total_predictions - num_invalid}, invalid={num_invalid}"
                )

                file_all_results[guess_type] = {}

                for k in k_values:
                    scores = collapse_index_from_df(true_coords, shapefilesWCounts, k=k, invalid_coords=invalid_coords)
                    result = {
                        'file': file_basename,
                        'subfolder': subfolder_name or '',
                        'city_name': city_name,
                        'guess_type': guess_type,
                        'k': k,
                        'D_true_km': scores['D_true(km)'],
                        'D_pull_km': scores['D_pull(km)'],
                        'cci': scores['collapse_index'],
                        'top_k_box_ids': str(scores['top_k_box_ids']),
                        'num_true_coords': len(true_coords),
                        'num_predicted_coords': total_predictions,
                        'num_valid_predictions': total_predictions - num_invalid,
                        'num_invalid_predictions': num_invalid,
                        'invalid_predictions_pct': (num_invalid / total_predictions * 100) if total_predictions > 0 else 0,
                        'num_toponym_failures': num_toponym,
                        'toponym_failure_pct': (num_toponym / total_predictions * 100) if total_predictions > 0 else 0,
                        'toponym_threshold_km': max_km,
                        'num_boxes': len(shapefilesWCounts),
                        'mean_error_meters': mean_error_m,
                        'median_error_meters': median_error_m,
                    }
                    all_results[guess_type].append(result)
                    file_all_results[guess_type][k] = result

            # Select best guess per k based on lowest mean error
            for k in k_values:
                best_result, best_mean_error = None, float('inf')
                for guess_type in ['guess1', 'guess2', 'guess3']:
                    if guess_type in file_all_results and k in file_all_results[guess_type]:
                        r = file_all_results[guess_type][k]
                        err = r.get('mean_error_meters', float('inf'))
                        if pd.notna(err) and err < best_mean_error:
                            best_mean_error = err
                            best_result = r
                if best_result is not None:
                    br = best_result.copy()
                    br['guess_type'] = 'best_guess'
                    all_results['best_guess'].append(br)

            tqdm.write(f"  Done: {csv_file}")

        except Exception as e:
            import traceback
            tqdm.write(f"  Error processing {csv_file}: {e}")
            traceback.print_exc()

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------

    output_files = {
        'guess1':     os.path.join(output_dir, 'cci_guess1_results.csv'),
        'guess2':     os.path.join(output_dir, 'cci_guess2_results.csv'),
        'guess3':     os.path.join(output_dir, 'cci_guess3_results.csv'),
        'best_guess': os.path.join(output_dir, 'cci_best_guess_results.csv'),
    }

    print(f"\n{'='*80}")
    print("Saving results")
    print(f"{'='*80}")

    for guess_type, output_file in output_files.items():
        if not all_results[guess_type]:
            print(f"\n{guess_type.upper()}: no results")
            continue

        results_df = pd.DataFrame(all_results[guess_type])
        results_df.to_csv(output_file, index=False)

        print(f"\n{guess_type.upper()} results:")
        print(f"  File:    {output_file}")
        print(f"  Records: {len(results_df)}")
        print(f"  Files:   {results_df['file'].nunique()}")
        print(f"  Cities:  {results_df['city_name'].nunique()}")
        print(f"  Mean invalid prediction rate: {results_df['invalid_predictions_pct'].mean():.2f}%")
        valid_errors = results_df['mean_error_meters'].dropna()
        if len(valid_errors) > 0:
            print(f"  Mean distance error:   {valid_errors.mean():.0f} m")
            print(f"  Median distance error: {results_df['median_error_meters'].dropna().median():.0f} m")

    # -----------------------------------------------------------------------
    # Toponym-resolution-failure summary
    # -----------------------------------------------------------------------
    if max_km and max_km > 0 and all_results['guess1']:
        tf = pd.DataFrame(all_results['guess1'])
        tf = tf[tf['k'] == min(k_values)][
            ['subfolder', 'city_name', 'num_predicted_coords',
             'num_toponym_failures', 'toponym_failure_pct']
        ].rename(columns={'subfolder': 'model', 'num_predicted_coords': 'n_predictions'})
        tf = tf.sort_values(['model', 'city_name'])
        tf_path = os.path.join(output_dir, 'toponym_failure_rates.csv')
        tf.to_csv(tf_path, index=False)

        total_n = int(tf['n_predictions'].sum())
        total_f = int(tf['num_toponym_failures'].sum())
        affected = tf[tf['num_toponym_failures'] > 0]

        print(f"\n{'='*80}")
        print(f"Toponym resolution failures (threshold {max_km:g} km from region centroid)")
        print(f"{'='*80}")
        print(f"  Written to: {tf_path}")
        print(f"  Excluded {total_f} of {total_n} predictions "
              f"({(total_f / total_n * 100) if total_n else 0:.3f}%)")
        print(f"  Affected {len(affected)} of {len(tf)} city-model pairs; "
              f"{len(tf) - len(affected)} unaffected")
        if len(affected):
            print("  Affected pairs:")
            for _, r in affected.iterrows():
                print(f"    {r['model']:<12} {r['city_name']:<16} "
                      f"{int(r['num_toponym_failures']):4d} / {int(r['n_predictions']):5d} "
                      f"({r['toponym_failure_pct']:.2f}%)")

    # -----------------------------------------------------------------------
    # Summary statistics
    # -----------------------------------------------------------------------

    all_combined = []
    for gt in ['guess1', 'guess2', 'guess3']:
        all_combined.extend(all_results[gt])

    if all_combined:
        combined_df = pd.DataFrame(all_combined)

        print(f"\n{'='*80}")
        print("Summary statistics")
        print(f"{'='*80}")
        print(f"  Total records:  {len(combined_df)}")
        print(f"  Unique files:   {combined_df['file'].nunique()}")
        print(f"  Unique cities:  {combined_df['city_name'].nunique()}")
        print(f"  Mean invalid %: {combined_df['invalid_predictions_pct'].mean():.2f}%")

        valid_ci = combined_df['cci'].dropna()
        if len(valid_ci) > 0:
            print(f"\nCentral Collapse Index (CCI):")
            print(f"  Mean:   {valid_ci.mean():.6f}")
            print(f"  Median: {valid_ci.median():.6f}")
            print(f"  Std:    {valid_ci.std():.6f}")
            print(f"  Min:    {valid_ci.min():.6f}")
            print(f"  Max:    {valid_ci.max():.6f}")

        print("\nBy k value:")
        for k in k_values:
            k_data = combined_df[combined_df['k'] == k]['cci'].dropna()
            if len(k_data) > 0:
                print(f"  k={k}: mean={k_data.mean():.6f}, median={k_data.median():.6f}, std={k_data.std():.6f}")

        print("\nBy guess type:")
        for gt in ['guess1', 'guess2', 'guess3']:
            g_data = combined_df[combined_df['guess_type'] == gt]['cci'].dropna()
            if len(g_data) > 0:
                print(f"  {gt}: mean={g_data.mean():.6f}, median={g_data.median():.6f}")
    else:
        print("No data to summarize.")


if __name__ == "__main__":
    main()
