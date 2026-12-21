"""
Canonical city table for the OpenAI inference-evaluation runs.

Three names matter and they are NOT the same string:

  key          -- canonical name used in output filenames (gsv_{key}_{tag}_results.csv);
                  chosen so 6_calculate_CCI.py's extract_city_name_from_filename()
                  parses it back correctly.
  folder       -- the on-disk Street View image directory (relative to --images-root).
  prompt_city  -- the exact city string that was interpolated into the prompt for the
                  already-published GPT-4o runs (see the city_name column of
                  data/sample_datasets/openai/*.csv). Reused verbatim.
"""

CITIES = {
    "Atlanta":        {"folder": "gsv_Atlanta_bbox",        "prompt_city": "Atlanta",        "n_images": 1188},
    "Chicago":        {"folder": "gsv_chicago_bbox",        "prompt_city": "chicago",        "n_images": 2260},
    "Denver":         {"folder": "gsv_Denver_bbox",         "prompt_city": "Denver",         "n_images": 1304},
    "El_Paso":        {"folder": "gsv_El_Paso_bbox",        "prompt_city": "El_Paso",        "n_images": 1580},
    "Juarez":         {"folder": "gsv_Juárez_bbox",         "prompt_city": "Juárez",         "n_images": 1176},
    "Las_Vegas":      {"folder": "gsv_Las_Vegas_bbox",      "prompt_city": "Las_Vegas",      "n_images": 1172},
    "Los_Angeles":    {"folder": "gsv_LosAngeles_bbox",     "prompt_city": "LosAngeles",     "n_images": 4276},
    "Madison":        {"folder": "gsv_Madison_bbox",        "prompt_city": "Madison",        "n_images": 1444},
    "Miami":          {"folder": "gsv_Miami_bbox",          "prompt_city": "Miami",          "n_images": 460},
    "Minneapolis":    {"folder": "gsv_Minneapolis_bbox",    "prompt_city": "Minneapolis",    "n_images": 604},
    "NYC":            {"folder": "gsv_NYC_bbox",            "prompt_city": "NYC",            "n_images": 2652},
    "Orleans_Parish": {"folder": "gsv_Orleans_Parish_bbox", "prompt_city": "Orleans_Parish", "n_images": 780},
    "Saint_Paul":     {"folder": "gsv_Saint_Paul_bbox",     "prompt_city": "Saint_Paul",     "n_images": 516},
    "San_Francisco":  {"folder": "gsv_San_Francisco_bbox",  "prompt_city": "San_Francisco",  "n_images": 500},
    "Seattle":        {"folder": "gsv_seattle_bbox",        "prompt_city": "seattle",        "n_images": 856},
    "Washington_DC":  {"folder": "gsv_Washington_DC_bbox",  "prompt_city": "Washington_DC",  "n_images": 696},
}

# Accept a few spellings on the command line so --city seattle / SF / la all work.
_ALIASES = {
    "chicago": "Chicago",
    "seattle": "Seattle",
    "juárez": "Juarez", "juarez": "Juarez",
    "la": "Los_Angeles", "losangeles": "Los_Angeles", "los_angeles": "Los_Angeles",
    "sf": "San_Francisco", "sanfrancisco": "San_Francisco",
    "dc": "Washington_DC", "washington": "Washington_DC", "washingtondc": "Washington_DC",
    "nyc": "NYC", "newyork": "NYC",
    "elpaso": "El_Paso",
    "lasvegas": "Las_Vegas",
    "stpaul": "Saint_Paul", "saintpaul": "Saint_Paul", "st_paul": "Saint_Paul",
    "orleans": "Orleans_Parish", "neworleans": "Orleans_Parish",
}


def resolve_city(name):
    """Map a user-supplied city string to a canonical key in CITIES."""
    if name in CITIES:
        return name
    lowered = name.strip().lower()
    if lowered in _ALIASES:
        return _ALIASES[lowered]
    squashed = lowered.replace("_", "").replace(" ", "").replace("-", "")
    if squashed in _ALIASES:
        return _ALIASES[squashed]
    for key in CITIES:
        if key.lower() == lowered or key.lower().replace("_", "") == squashed:
            return key
    raise SystemExit(
        f"Unknown city '{name}'. Known cities:\n  " + "\n  ".join(sorted(CITIES))
    )


def resolve_city_list(spec):
    """'all' or a comma-separated list -> ordered list of canonical keys."""
    if spec is None or spec.strip().lower() == "all":
        return list(CITIES)
    return [resolve_city(part) for part in spec.split(",") if part.strip()]


def total_images(keys=None):
    keys = keys or list(CITIES)
    return sum(CITIES[k]["n_images"] for k in keys)
