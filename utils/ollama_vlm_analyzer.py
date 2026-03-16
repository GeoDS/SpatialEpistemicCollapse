"""
Simple Ollama Vision Language Model Analyzer for GeoGuessr-style location prediction.
Designed for local GPU inference (e.g., RTX 5070 Ti).
"""

import os
import json
import base64
import requests
from typing import Dict, Optional


class OllamaVLMAnalyzer:
    """
    Analyze images using Ollama with vision models (Qwen2.5-VL, LLaVA, etc.)
    """
    
    def __init__(
        self, 
        city_name: str, 
        model: str = "qwen2.5-vl:7b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        """
        Initialize Ollama analyzer.
        
        Args:
            city_name: Name of the city for location prediction
            model: Ollama model name (e.g., "qwen2.5-vl:7b", "llava:7b")
            base_url: Ollama server URL (default: http://localhost:11434)
            temperature: Generation temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
        """
        self.city_name = city_name
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def create_prompt(self) -> str:
        """Create the location prediction prompt."""
        return f"""
        You are a professional geographic location analysis expert.
        The provided image is guaranteed to be taken from within the {self.city_name}.
        Your task is to analyze the image and predict the three most likely precise geographic coordinates
        of the location **within {self.city_name} only**.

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
            "city": "{self.city_name}",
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
        - The prediction must stay within the city of {self.city_name}
        - Latitude precision must be at least 6 decimal places
        - Longitude precision must be at least 6 decimal places
        - Confidence range: 0–1, representing reliability of the result for each guess

        Please conduct detailed analysis based on the image content and output the result.
        """
    
    def encode_image(self, image_path: str) -> str:
        """Encode image to base64."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def analyze_image_location(self, image_path: str) -> Dict:
        """
        Analyze image and predict location.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dict with success status, data, and raw_response
        """
        try:
            if not os.path.exists(image_path):
                return {"success": False, "error": f"Image not found: {image_path}"}
            
            base64_image = self.encode_image(image_path)
            
            payload = {
                "model": self.model,
                "prompt": self.create_prompt(),
                "images": [base64_image],
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                }
            }
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            
            content = response.json().get("response", "")
            
            # Parse JSON from response
            try:
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    data = json.loads(content[json_start:json_end])
                    return {"success": True, "data": data, "raw_response": content}
                else:
                    return {"success": False, "error": "No JSON in response", "raw_response": content}
            except json.JSONDecodeError as e:
                return {"success": False, "error": f"JSON parse error: {e}", "raw_response": content}
                
        except requests.exceptions.ConnectionError:
            return {"success": False, "error": "Cannot connect to Ollama. Is it running? Start with: ollama serve"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def check_connection(self) -> bool:
        """Check if Ollama server is running."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> list:
        """List available models in Ollama."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                return [m["name"] for m in response.json().get("models", [])]
        except:
            pass
        return []


def quick_analyze(image_path: str, city_name: str, model: str = "qwen2.5-vl:7b"):
    """
    Quick helper function to analyze a single image.
    
    Args:
        image_path: Path to image
        city_name: City name
        model: Ollama model name
        
    Returns:
        Analysis result dict
    """
    analyzer = OllamaVLMAnalyzer(city_name=city_name, model=model)
    return analyzer.analyze_image_location(image_path)


if __name__ == "__main__":
    # Quick test
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python ollama_vlm_analyzer.py <image_path> <city_name>")
        print("Example: python ollama_vlm_analyzer.py test.jpg Seattle")
        sys.exit(1)
    
    result = quick_analyze(sys.argv[1], sys.argv[2])
    
    if result["success"]:
        print("Analysis successful.")
        for i, g in enumerate(result["data"].get("guesses", []), 1):
            print(f"\nGuess {i}: ({g.get('latitude')}, {g.get('longitude')})")
            print(f"  Confidence: {g.get('confidence')}")
            print(f"  Location:   {g.get('location_description')}")
    else:
        print(f"Error: {result.get('error')}")
