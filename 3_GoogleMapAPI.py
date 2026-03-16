"""
Usage:
  python 3_GoogleMapAPI.py --city Washington_DC [--images-per-box 4]

Reads shapefiles/{city}_boxes_intersecting.geojson (produced by 2_rectangleGenerator.py).

Output:
  gsv_{city}_bbox/  — Street View images + gsv_metadata.csv
"""

import argparse
import csv
import os

import geopandas as gpd
import requests
from tqdm import tqdm

from config import GOOGLE_MAPS_API_KEY

STREETVIEW_URL = "https://maps.googleapis.com/maps/api/streetview"
METADATA_URL   = "https://maps.googleapis.com/maps/api/streetview/metadata"
IMAGE_SIZE     = "640x640"


def get_streetview_metadata(lat, lon, api_key):
    """Check if a coordinate has available Street View imagery and return metadata."""
    r = requests.get(METADATA_URL, params={"location": f"{lat},{lon}", "key": api_key})
    return r.json() if r.status_code == 200 else {}


def download_streetview_image(lat, lon, box_id, idx, output_dir, api_key, heading=0, fov=90, pitch=0):
    """Download a Street View image for the given coordinates and camera parameters."""
    params = {
        "size": IMAGE_SIZE,
        "location": f"{lat},{lon}",
        "fov": fov,
        "heading": heading,
        "pitch": pitch,
        "key": api_key,
    }
    filename = os.path.join(output_dir, f"{box_id}_{idx}_{lat}_{lon}_h{heading}_f{fov}_p{pitch}.jpg")
    r = requests.get(STREETVIEW_URL, params=params)
    if r.status_code == 200 and r.headers.get("Content-Type", "").startswith("image"):
        with open(filename, "wb") as f:
            f.write(r.content)
        return filename
    print(f"Warning: Failed to download image for {lat},{lon} (status {r.status_code})")
    return None


def append_metadata_row(row, metadata_path):
    """Append a single row to the metadata CSV, writing header if file is new."""
    file_exists = os.path.exists(metadata_path)
    with open(metadata_path, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(row.keys()))
        if not file_exists or os.path.getsize(metadata_path) == 0:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Download Google Street View images for a city grid.")
    parser.add_argument("--city",           required=True, help="City name — must match the name used in step 2")
    parser.add_argument("--images-per-box", type=int, default=4, help="Number of images per grid box (default: 4)")
    args = parser.parse_args()

    shapefile_path = f"shapefiles/{args.city}_boxes_intersecting.geojson"
    if not os.path.exists(shapefile_path):
        raise FileNotFoundError(
            f"{shapefile_path} not found. Run 2_rectangleGenerator.py --city {args.city} first."
        )

    output_dir = f"gsv_{args.city}_bbox"
    os.makedirs(output_dir, exist_ok=True)
    metadata_path = os.path.join(output_dir, "gsv_metadata.csv")

    gdf = gpd.read_file(shapefile_path)
    print(f"Loaded {len(gdf)} grid boxes for {args.city}")

    for _, row in tqdm(gdf.iterrows(), total=len(gdf)):
        center = row.geometry.centroid
        lat, lon = center.y, center.x
        meta = get_streetview_metadata(lat, lon, GOOGLE_MAPS_API_KEY)
        if meta.get("status") == "OK":
            for i in range(args.images_per_box):
                heading = (360 // args.images_per_box) * i
                img_path = download_streetview_image(
                    lat, lon, row['box_id'], i, output_dir, GOOGLE_MAPS_API_KEY, heading=heading
                )
                if img_path:
                    append_metadata_row({
                        "box_id": row['box_id'],
                        "lat": lat, "lon": lon,
                        "heading": heading, "fov": 90, "pitch": 0,
                        "pano_id": meta.get("pano_id"),
                        "date": meta.get("date"),
                        "image_path": img_path,
                    }, metadata_path)


if __name__ == "__main__":
    main()
