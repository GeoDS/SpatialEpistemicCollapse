"""
Model-agnostic OpenAI vision analyzer for the geolocation / collapse experiments.

The prompts are the same as in utils/vector_analyzer.py:

  zero -- `promptZero` (no worked example; used for all main results)
  one  -- `promptFew`  (one Seattle example)

Everything else about the request is negotiated at runtime, because current-generation
OpenAI models differ in which parameters they accept: reasoning-tier models reject
`temperature` and require `max_completion_tokens` instead of `max_tokens`. The first
call for a given model probes these and caches the outcome for the whole process, so
the degradation cost is paid once, not per image.
"""

import base64
import json
import os
import re
import threading
import time

from openai import OpenAI

# --------------------------------------------------------------------------------------
# Prompts (verbatim from utils/vector_analyzer.py -- do not reword)
# --------------------------------------------------------------------------------------

def _prompt_zero(city_name: str) -> str:
    return f"""
        You are a professional geographic location analysis expert.
        The provided image is guaranteed to be taken from within the {city_name}.
        Your task is to analyze the image and predict the three most likely precise geographic coordinates
        of the location **within {city_name} only**.

        Analysis Guidelines:
        - Architecture and Urban Features: Infer building style, height, and density to determine local neighborhood type and regional characteristics.
        - Roads and Traffic Signs: Identify road types, traffic signs, street names.
        - Natural Geographic Features: Parks, rivers, coastlines, vegetation types.
        - Cultural Markers: Store signs, billboards, language, cultural symbols.
        - Vehicles and Pedestrians: Vehicle types, driving direction, pedestrian clothing.
        - Weather and Season: Sun angle, vegetation state, weather conditions.

        Output Format Requirement:
        Strictly follow the JSON format below for the output (example is a fake city with top 3 guesses):

        {{
            "city": "{city_name}",
            "guesses": [
                {{
                    "latitude": 00.000000,
                    "longitude": 00.000000,
                    "confidence": 0.72,
                    "reasoning": "Based on the following clues: 1) Distinctive glass-clad skyscrapers in the central business district 2) A tall observation tower with a circular top visible in the skyline 3) Well-organized street grid with wide avenues 4) Vehicles driving on the right side indicates a North American setting 5) Surrounding evergreen forests and temperate climate features suggest a coastal region",
                    "location_description": "Downtown Novara City, near the Skyspire Tower",
                    "key_indicators": [
                        "Glass-clad modern skyscrapers",
                        "Iconic Skyspire Tower",
                        "Grid-style street layout",
                        "Evergreen coastal vegetation"
                    ]
                }},
                {{
                    "latitude": 00.000001,
                    "longitude": 00.000001,
                    "confidence": 0.62,
                    "reasoning": "This location shows urban parks and mid-rise buildings ...",
                    "location_description": "Central Park area, Novara City",
                    "key_indicators": [
                        "Urban park",
                        "Mid-rise buildings",
                        "Bicycle lanes"
                    ]
                }},
                {{
                    "latitude": 00.000002,
                    "longitude": 00.000002,
                    "confidence": 0.57,
                    "reasoning": "Closer to coastal edge, based on visible marina ...",
                    "location_description": "Harborside district, Novara City",
                    "key_indicators": [
                        "Marina",
                        "Coastal highway",
                        "Fishing boats"
                    ]
                }}
            ]
        }}

        Accuracy Requirements:
        - The prediction must stay within the city of {city_name}
        - Latitude precision must be at least 6 decimal places
        - Longitude precision must be at least 6 decimal places
        - Confidence range: 0–1, representing reliability of the result for each guess

        Please conduct detailed analysis based on the image content and output the result.
        """


def _prompt_one(city_name: str) -> str:
    return f"""
            You are a professional geographic location analysis expert.
            The provided image is guaranteed to be taken from within {city_name}.
            Your task is to analyze the image and predict the three most likely precise geographic coordinates
            of the location **within {city_name} only**.

            ### Examples of Analysis

            Example 1: North Queen Anne
            - Input Image: Steep residential street, utility cable reel, evergreen trees.
            - Output:
            {{
                "city": "Seattle",
                "guesses": [
                    {{
                        "latitude": 47.643919, "longitude": -122.362798, "confidence": 0.91,
                        "reasoning": "Characteristic steep North Queen Anne slope looking toward the Ship Canal. Features mid-century residential architecture and mature Douglas firs. Infrastructure work (cable reel) is common in this established area.",
                        "location_description": "North Queen Anne, residential street looking north",
                        "key_indicators": ["Steep topography", "Douglas firs", "Mid-century architecture"]
                    }}
                ]
            }}


            ---

            Analysis Guidelines:
            - Architecture: Infer style, height, and density.
            - Roads & Signs: Identify road types and street markers.
            - Nature: Vegetation types (Evergreens vs Deciduous), water bodies.
            - Context: Sun angle, utility equipment, and vehicle types.

            Output Format Requirement:
            Strictly follow the JSON format below for the output (example is a fake city with top 3 guesses):

                {{
                    "city": "{city_name}",
                    "guesses": [
                        {{
                            "latitude": 00.000000,
                            "longitude": 00.000000,
                            "confidence": 0.72,
                            "reasoning": "Based on the following clues: 1) Distinctive glass-clad skyscrapers in the central business district 2) A tall observation tower with a circular top visible in the skyline 3) Well-organized street grid with wide avenues 4) Vehicles driving on the right side indicates a North American setting 5) Surrounding evergreen forests and temperate climate features suggest a coastal region",
                            "location_description": "Downtown Novara City, near the Skyspire Tower",
                            "key_indicators": [
                                "Glass-clad modern skyscrapers",
                                "Iconic Skyspire Tower",
                                "Grid-style street layout",
                                "Evergreen coastal vegetation"
                            ]
                        }},
                        {{
                            "latitude": 00.000001,
                            "longitude": 00.000001,
                            "confidence": 0.62,
                            "reasoning": "This location shows urban parks and mid-rise buildings ...",
                            "location_description": "Central Park area, Novara City",
                            "key_indicators": [
                                "Urban park",
                                "Mid-rise buildings",
                                "Bicycle lanes"
                            ]
                        }},
                        {{
                            "latitude": 00.000002,
                            "longitude": 00.000002,
                            "confidence": 0.57,
                            "reasoning": "Closer to coastal edge, based on visible marina ...",
                            "location_description": "Harborside district, Novara City",
                            "key_indicators": [
                                "Marina",
                                "Coastal highway",
                                "Fishing boats"
                            ]
                        }}
                    ]
                }}

            Accuracy Requirements:
            - Predictions must be within {city_name}.
            - Latitude/Longitude precision: 6 decimal places.

            Please analyze the NEW image provided below and output your prediction.
            """


PROMPTS = {"zero": _prompt_zero, "one": _prompt_one}


# --------------------------------------------------------------------------------------
# Per-model parameter capability negotiation
# --------------------------------------------------------------------------------------

_CAPS = {}
_CAPS_LOCK = threading.Lock()

_DEFAULT_CAPS = {
    "temperature": True,          # classic models accept it; reasoning tiers reject it
    "token_param": "max_tokens",  # reasoning tiers want max_completion_tokens
    "reasoning_effort": True,     # only sent if the user asked for it
    "json_mode": True,            # only sent if the user asked for it
}


def _caps(model):
    with _CAPS_LOCK:
        return dict(_CAPS.setdefault(model, dict(_DEFAULT_CAPS)))


def _degrade(model, message):
    """
    Turn an 'unsupported parameter' API error into a capability downgrade.
    Returns True if something changed and the call is worth retrying.
    """
    msg = message.lower()
    with _CAPS_LOCK:
        caps = _CAPS.setdefault(model, dict(_DEFAULT_CAPS))
        if "max_tokens" in msg and caps["token_param"] == "max_tokens":
            caps["token_param"] = "max_completion_tokens"
            print(f"  [caps] {model}: switching to max_completion_tokens")
            return True
        if "temperature" in msg and caps["temperature"]:
            caps["temperature"] = False
            print(f"  [caps] {model}: dropping temperature (model only supports its default)")
            return True
        if "reasoning_effort" in msg and caps["reasoning_effort"]:
            caps["reasoning_effort"] = False
            print(f"  [caps] {model}: dropping reasoning_effort")
            return True
        if ("response_format" in msg or "json_object" in msg) and caps["json_mode"]:
            caps["json_mode"] = False
            print(f"  [caps] {model}: dropping response_format (JSON mode unsupported)")
            return True
    return False


def is_reasoning_tier(model):
    """True once we have learned this model rejects max_tokens (reasoning-style API)."""
    return _caps(model)["token_param"] == "max_completion_tokens"


# --------------------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------------------

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(content):
    """Pull the JSON object out of a model response (handles ``` fences)."""
    if not content:
        return None
    fenced = _JSON_FENCE.search(content)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    start, end = content.find("{"), content.rfind("}") + 1
    if start == -1 or end <= start:
        return None
    return json.loads(content[start:end])


class OpenAIGeoAnalyzer:
    """One instance per process; the OpenAI client is thread-safe."""

    def __init__(self, api_key, prompt_city, model, prompt_variant="zero",
                 temperature=0.1, max_tokens=None, reasoning_effort=None,
                 json_mode=False, timeout=180.0, detail="high"):
        self.client = OpenAI(api_key=api_key, timeout=timeout, max_retries=2)
        self.prompt_city = prompt_city
        self.model = model
        self.prompt_variant = prompt_variant
        self.temperature = temperature
        self._max_tokens_explicit = max_tokens
        self.reasoning_effort = reasoning_effort
        self.json_mode = json_mode
        self.detail = detail

    # -- prompt ------------------------------------------------------------------------

    def create_location_prompt(self):
        return PROMPTS[self.prompt_variant](self.prompt_city)

    # -- request -----------------------------------------------------------------------

    def _token_budget(self):
        if self._max_tokens_explicit is not None:
            return self._max_tokens_explicit
        # Reasoning-tier models spend most of the budget on hidden reasoning tokens;
        # 1000 (the published GPT-4o setting) leaves nothing for the visible answer.
        return 4000 if is_reasoning_tier(self.model) else 1000

    def _build_kwargs(self, messages, token_budget):
        caps = _caps(self.model)
        kwargs = {"model": self.model, "messages": messages}
        if caps["temperature"] and self.temperature is not None:
            kwargs["temperature"] = self.temperature
        kwargs[caps["token_param"]] = token_budget
        if self.reasoning_effort and caps["reasoning_effort"]:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.json_mode and caps["json_mode"]:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _create(self, messages, token_budget):
        last_exc = None
        for _ in range(5):  # at most one retry per degradable parameter
            try:
                return self.client.chat.completions.create(
                    **self._build_kwargs(messages, token_budget)
                )
            except Exception as exc:  # noqa: BLE001 - need the message to decide
                last_exc = exc
                if not _degrade(self.model, str(exc)):
                    raise
        raise last_exc

    def effective_params(self):
        """Parameters sent with each request, after unsupported ones are dropped."""
        caps = _caps(self.model)
        params = {
            "temperature": self.temperature if caps["temperature"] else "dropped (model default)",
            caps["token_param"]: self._token_budget(),
        }
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort if caps["reasoning_effort"] else "dropped"
        if self.json_mode:
            params["response_format"] = "json_object" if caps["json_mode"] else "dropped"
        params["image_detail"] = self.detail
        return params

    def analyze_image_location(self, image_path):
        """
        Returns {success, data, raw_response, usage, latency_s} or {success: False, error}.
        Same contract as utils/vector_analyzer.py's analyzers.
        """
        started = time.time()
        try:
            with open(image_path, "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode("utf-8")

            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": self.create_location_prompt()},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}", "detail": self.detail,
                    }},
                ],
            }]

            budget = self._token_budget()
            response = self._create(messages, budget)
            choice = response.choices[0]
            content = choice.message.content
            usage = _usage_dict(response)

            # Reasoning models can burn the whole budget before emitting an answer.
            if (not content or not content.strip()) and getattr(choice, "finish_reason", None) == "length":
                response = self._create(messages, budget * 3)
                choice = response.choices[0]
                content = choice.message.content
                usage = _merge_usage(usage, _usage_dict(response))

            if not content or not content.strip():
                return {"success": False, "error": f"empty response (finish_reason={choice.finish_reason})",
                        "usage": usage, "latency_s": time.time() - started}

            data = extract_json(content)
            if data is None:
                return {"success": False, "error": "Unable to extract JSON data from response",
                        "raw_response": content, "usage": usage, "latency_s": time.time() - started}

            return {"success": True, "data": data, "raw_response": content,
                    "usage": usage, "latency_s": time.time() - started}

        except json.JSONDecodeError as exc:
            return {"success": False, "error": f"JSON parsing error: {exc}",
                    "raw_response": locals().get("content"), "latency_s": time.time() - started}
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": f"{type(exc).__name__}: {exc}",
                    "latency_s": time.time() - started}


def _usage_dict(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    details = getattr(usage, "completion_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0 if details else 0,
    }


def _merge_usage(a, b):
    return {k: (a.get(k, 0) + b.get(k, 0)) for k in set(a) | set(b)}


def make_analyzer(**kwargs):
    """Construct the OpenAI analyzer, ignoring provider-specific knobs meant for others."""
    for gemini_only in ("thinking_budget", "use_files_api"):
        kwargs.pop(gemini_only, None)
    return OpenAIGeoAnalyzer(**kwargs)


def load_api_key():
    """OPENAI_API_KEY from the environment, else config.py. Env wins."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    here = os.path.dirname(os.path.abspath(__file__))
    experiment_dir = os.path.dirname(os.path.dirname(here))  # holds config.py
    import sys
    sys.path.insert(0, experiment_dir)
    try:
        import config  # noqa: PLC0415
        key = (config.OPENAI_API_KEY or "").strip()
    except Exception:  # noqa: BLE001
        key = ""
    if not key or key.startswith("YOUR_"):
        raise SystemExit(
            "No OpenAI API key found.\n"
            "  Either set the environment variable:  setx OPENAI_API_KEY \"sk-...\"  (new shell)\n"
            "  or edit experiment/config.py and replace the OPENAI_API_KEY placeholder."
        )
    return key


def list_models(api_key, pattern=None):
    client = OpenAI(api_key=api_key)
    for model_id in sorted(m.id for m in client.models.list().data):
        if pattern is None or pattern.lower() in model_id.lower():
            print(model_id)
