"""
Usage:
  python experiment/1_bboxFinder.py --city Florida --shapefile states/Detailed_Florida_State_Boundary.geojson

Output:
  results/{city}_bbox.txt
"""

import argparse
import json
import os

import geopandas as gpd


def main():
    parser = argparse.ArgumentParser(description="Extract bounding box from a boundary GeoJSON.")
    parser.add_argument("--city",      required=True, help="City/region name (used for output filename)")
    parser.add_argument("--shapefile", required=True, help="Path to the boundary GeoJSON file")
    args = parser.parse_args()

    gdf = gpd.read_file(args.shapefile)

    bbox = [
        min(gdf.bounds['minx']),
        min(gdf.bounds['miny']),
        max(gdf.bounds['maxx']),
        max(gdf.bounds['maxy']),
    ]
    optimized_bbox = [bbox[0] + 0.000001, bbox[1] + 0.000001, bbox[2] - 0.000001, bbox[3] - 0.000001]

    print(f"Bbox:           {bbox}")
    print(f"Optimized bbox: {optimized_bbox}")

    os.makedirs("results", exist_ok=True)
    out_path = f"results/{args.city}_bbox.txt"
    with open(out_path, "w") as f:
        json.dump(optimized_bbox, f)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
