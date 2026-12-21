# Spatial Epistemic Collapse: Quantifying Spatial Bias in Generative GeoAI Using Street View Imagery

Code for the experiments and the Central Collapse Index (CCI) in the paper. The data are available at figshare: [https://doi.org/10.6084/m9.figshare.31855516](https://doi.org/10.6084/m9.figshare.31855516)

![Framework](figures/framework.jpg)

## Repository structure

```
├── requirements.txt
├── figures/framework.jpg
├── experiment/
│   ├── config.py                       # API keys
│   ├── 1_bboxFinder.py                 # bounding box of a region
│   ├── 2_rectangleGenerator.py         # 1 km grid over a city
│   ├── 4_requestLLMs.py                # GPT-4o / Gemini predictions
│   ├── 5_local_ollama_vlm.py           # Qwen3-VL predictions through Ollama
│   ├── utils/                          # model clients; vlm_eval/ = runner for Gemini-2.5-Flash and GPT-5 models
│   └── SFT/                            # Qwen3-VL fine-tuning and its data preparation
├── analysis/
│   └── 6_calculate_CCI.py              # CCI from prediction CSVs
└── demo/
    └── demo.ipynb                      # CCI of the three VLMs and the main figures
```

## Setup

```bash
pip install -r requirements.txt
```

Put the API keys in `experiment/config.py`. Download the data from figshare and place the `data/` folder in the repository root.

## Usage

All commands run from the repository root.

```bash
# 1–2. Grid over a city
python experiment/1_bboxFinder.py --city Seattle --shapefile states/WA_State_Boundary.geojson
python experiment/2_rectangleGenerator.py --city Seattle --shapefile shapefilesOfCities/Seattle_Boundary.geojson

# 3. Use the grid-level polygons to collect Street View images -> gsv_{city}_bbox/

# 4–5. Predictions -> results/predictions/{openai,gemini,ollama}/
python experiment/4_requestLLMs.py --city Seattle --analyzer openai --threads 10
python experiment/5_local_ollama_vlm.py --city Seattle --model qwen3-vl:8b

# 6. CCI -> cci_guess{1,2,3}_results.csv, cci_best_guess_results.csv
python analysis/6_calculate_CCI.py --results-dir results/predictions --k 1,3,5,7 --max-km 200

# 7. Gemini-2.5-Flash and GPT-5 models -> results/runs/{tag}/
python experiment/utils/vlm_eval/run_all.py --provider gemini --model gemini-2.5-flash \
    --temperature 0.1 --thinking-budget 0 --tag gemini25flash_t01_think0
python experiment/utils/vlm_eval/run_all.py --model gpt-5-nano --tag gpt5nano
```

To compute the CCI from the shared predictions:

```bash
python analysis/6_calculate_CCI.py --results-dir data/sample_datasets --output-dir results/cci --k 1,3,5,7
```

`demo/demo.ipynb` runs this step and plots the main results of the paper.

## Citation

tba
