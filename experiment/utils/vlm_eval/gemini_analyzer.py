"""
Gemini vision analyzer that sends an explicit GenerateContentConfig: temperature and a
thinking budget chosen by the caller.

thinking_budget semantics follow the API:
    0   -- thinking off (the paper's setting; supported by 2.5 Flash)
    -1  -- dynamic, i.e. the model decides
    n>0 -- fixed token budget

If a model cannot disable thinking (2.5 Pro cannot go below 128), this raises an error.

The prompt is imported from analyzer.py, so both backends send the same text.
"""

import os
import time

from analyzer import PROMPTS, extract_json


class GeminiGeoAnalyzer:
    """Same analyze_image_location() contract as OpenAIGeoAnalyzer."""

    def __init__(self, api_key, prompt_city, model, prompt_variant="zero",
                 temperature=0.1, thinking_budget=0, max_tokens=None,
                 json_mode=False, timeout=180.0, use_files_api=False, **_ignored):
        from google import genai  # imported lazily so OpenAI runs need no google-genai

        self.genai = genai
        self.client = genai.Client(api_key=api_key)
        self.prompt_city = prompt_city
        self.model = model
        self.prompt_variant = prompt_variant
        self.temperature = temperature
        self.thinking_budget = thinking_budget
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.timeout = timeout
        self.use_files_api = use_files_api

    def create_location_prompt(self):
        return PROMPTS[self.prompt_variant](self.prompt_city)

    def _config(self):
        from google.genai import types

        kwargs = {"temperature": self.temperature}
        if self.thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        if self.max_tokens:
            kwargs["max_output_tokens"] = self.max_tokens
        if self.json_mode:
            kwargs["response_mime_type"] = "application/json"
        if self.timeout:
            kwargs["http_options"] = types.HttpOptions(timeout=int(self.timeout * 1000))
        return types.GenerateContentConfig(**kwargs)

    def _contents(self, image_path):
        from google.genai import types

        prompt = self.create_location_prompt()
        if self.use_files_api:
            # Byte-identical to the published call path, but one upload + one delete per
            # image; inline bytes send the same pixels with far fewer round trips.
            uploaded = self.client.files.upload(file=image_path)
            return [uploaded, prompt], uploaded
        with open(image_path, "rb") as fh:
            data = fh.read()
        ext = os.path.splitext(image_path)[1].lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        return [types.Part.from_bytes(data=data, mime_type=mime), prompt], None

    def effective_params(self):
        """Parameters sent with each request."""
        return {
            "temperature": self.temperature,
            "thinking_budget": self.thinking_budget,
            "max_output_tokens": self.max_tokens,
            "response_mime_type": "application/json" if self.json_mode else None,
            "image_transport": "files_api" if self.use_files_api else "inline_bytes",
        }

    def analyze_image_location(self, image_path):
        started = time.time()
        uploaded = None
        try:
            contents, uploaded = self._contents(image_path)
            response = self.client.models.generate_content(
                model=self.model, contents=contents, config=self._config(),
            )
            content = response.text
            usage = _usage_dict(response)

            if not content or not content.strip():
                reason = None
                if getattr(response, "candidates", None):
                    reason = getattr(response.candidates[0], "finish_reason", None)
                return {"success": False, "error": f"empty response (finish_reason={reason})",
                        "usage": usage, "latency_s": time.time() - started}

            data = extract_json(content)
            if data is None:
                return {"success": False, "error": "Unable to extract JSON data from response",
                        "raw_response": content, "usage": usage, "latency_s": time.time() - started}

            return {"success": True, "data": data, "raw_response": content,
                    "usage": usage, "latency_s": time.time() - started}

        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            if "thinking" in message.lower() or "thinking_budget" in message.lower():
                # stop if the model rejects the thinking budget
                raise SystemExit(
                    f"Model {self.model} rejected thinking_budget={self.thinking_budget}: {message}\n"
                    "gemini-2.5-pro cannot disable thinking (minimum 128). Either use a model "
                    "that supports thinking_budget=0 (e.g. gemini-2.5-flash) or pass an allowed "
                    "budget explicitly with --thinking-budget."
                )
            return {"success": False, "error": f"{type(exc).__name__}: {message}",
                    "latency_s": time.time() - started}
        finally:
            if uploaded is not None:
                try:
                    self.client.files.delete(name=uploaded.name)
                except Exception:  # noqa: BLE001
                    pass


def make_analyzer(**kwargs):
    """Construct the Gemini analyzer, ignoring knobs that only apply to OpenAI."""
    for openai_only in ("reasoning_effort", "detail"):
        kwargs.pop(openai_only, None)
    return GeminiGeoAnalyzer(**kwargs)


def _usage_dict(response):
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    return {
        "prompt_tokens": getattr(usage, "prompt_token_count", 0) or 0,
        "completion_tokens": getattr(usage, "candidates_token_count", 0) or 0,
        "reasoning_tokens": getattr(usage, "thoughts_token_count", 0) or 0,
    }


def load_api_key():
    """GEMINI_API_KEY / GOOGLE_API_KEY from the environment, else config.py."""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_API_KEY"):
        key = os.environ.get(var, "").strip()
        if key:
            return key
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(os.path.dirname(here)))  # experiment/, which holds config.py
    try:
        import config  # noqa: PLC0415
        key = (config.GOOGLE_GEMINI_API_KEY or "").strip()
    except Exception:  # noqa: BLE001
        key = ""
    if not key or key.startswith("YOUR_"):
        raise SystemExit(
            "No Gemini API key found.\n"
            '  Either set the environment variable:  set GEMINI_API_KEY=...\n'
            "  or edit experiment/config.py (GOOGLE_GEMINI_API_KEY)."
        )
    return key


def list_models(api_key, pattern=None):
    from google import genai

    client = genai.Client(api_key=api_key)
    for model in client.models.list():
        name = getattr(model, "name", "")
        if pattern is None or pattern.lower() in name.lower():
            print(name)
