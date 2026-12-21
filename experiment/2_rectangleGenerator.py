"""
Usage:
  python experiment/2_rectangleGenerator.py --city Washington_DC --shapefile shapefilesOfCities/Washington_DC_Boundary.geojson

Reads bbox from results/{city}_bbox.txt (produced by 1_bboxFinder.py).

Output:
  shapefiles/{city}_boxes_intersecting.geojson
"""

import argparse
import json
import os

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Geod
from shapely import prepared
from shapely.geometry import box


def main():
    parser = argparse.ArgumentParser(description="Generate 1 km x 1 km grid over a city boundary.")
    parser.add_argument("--city",      required=True, help="City name — must match the name used in step 1")
    parser.add_argument("--shapefile", required=True, help="Path to the city boundary GeoJSON file")
    args = parser.parse_args()

    # Load bbox saved by 1_bboxFinder.py
    bbox_path = f"results/{args.city}_bbox.txt"
    if not os.path.exists(bbox_path):
        raise FileNotFoundError(
            f"{bbox_path} not found. Run 1_bboxFinder.py --city {args.city} first."
        )
    with open(bbox_path) as f:
        bbox = json.load(f)

    minx, miny, maxx, maxy = bbox

    geod = Geod(ellps="WGS84")

    center_lat = (miny + maxy) / 2
    center_lon = (minx + maxx) / 2

    # Target cell size: 1 km x 1 km
    cell_size_m = 1000.0

    _, lat_1km_north, _ = geod.fwd(center_lon, center_lat, 0, cell_size_m)
    cell_height_deg = lat_1km_north - center_lat

    lon_1km_east, _, _ = geod.fwd(center_lon, center_lat, 90, cell_size_m)
    cell_width_deg = lon_1km_east - center_lon

    bbox_width_m  = geod.line_length([minx, maxx], [center_lat, center_lat])
    bbox_height_m = geod.line_length([center_lon, center_lon], [miny, maxy])

    n_cols = int(np.ceil(bbox_width_m  / cell_size_m)) + 2
    n_rows = int(np.ceil(bbox_height_m / cell_size_m)) + 2

    start_x = minx - cell_width_deg
    start_y = miny - cell_height_deg

    # Generate grid cells
    boxes = []
    for row in range(n_rows):
        for col in range(n_cols):
            x0 = start_x + col * cell_width_deg
            y0 = start_y + row * cell_height_deg
            boxes.append(box(x0, y0, x0 + cell_width_deg, y0 + cell_height_deg))

    gdf_boxes = gpd.GeoDataFrame(geometry=boxes, crs="EPSG:4326")
    print(f"Total grid cells generated: {len(gdf_boxes)} ({n_cols} cols x {n_rows} rows)")

    # Total grid area
    total_area_mi2 = gdf_boxes.to_crs(epsg=2163).geometry.area.sum() / 2_589_988.110336
    print(f"Total grid area: {total_area_mi2:.2f} square miles")

    # Filter to boxes intersecting the city boundary
    gdf_city = gpd.read_file(args.shapefile)
    city_shape = gdf_city.geometry.union_all()
    prep_city = prepared.prep(city_shape)
    boxes_touching = [geom for geom in gdf_boxes.geometry if prep_city.intersects(geom)]
    gdf_touching = gpd.GeoDataFrame(geometry=boxes_touching, crs=gdf_boxes.crs)
    print(f"Boxes touching city limits: {len(gdf_touching)}")

    # Verify cell sizes
    print("\nVerifying cell sizes (should be ~1.0 km x 1.0 km):")
    for idx in [0, len(gdf_boxes) // 4, len(gdf_boxes) // 2]:
        cell_minx, cell_miny, cell_maxx, cell_maxy = gdf_boxes.geometry.iloc[idx].bounds
        cy = (cell_miny + cell_maxy) / 2
        cx = (cell_minx + cell_maxx) / 2
        w = geod.line_length([cell_minx, cell_maxx], [cy, cy])
        h = geod.line_length([cx, cx], [cell_miny, cell_maxy])
        print(f"  Cell {idx}: {w/1000:.4f} km x {h/1000:.4f} km")

    # Plot
    gdf_touching.plot(edgecolor='red', linewidth=1, facecolor='none')
    plt.title(f"Grid Boxes — {args.city}")
    plt.show()

    # Save
    os.makedirs("shapefiles", exist_ok=True)
    out_path = f"shapefiles/{args.city}_boxes_intersecting.geojson"
    gdf_touching['box_id'] = range(1, len(gdf_touching) + 1)
    gdf_touching.to_file(out_path, driver='GeoJSON')
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
