import os
import base64
import json
from typing import Dict, List, Tuple, Optional
from openai import OpenAI
from google import genai
from google.genai import types

class OpenAIVisionAnalyzer:
    """
    Analyze images using OpenAI's vision model (GPT-4o) to determine geographic coordinates.
    Uses OpenAI's vision capabilities to directly analyze image content without feature extraction.
    """

    def __init__(self, api_key: str, city_name: str):
        """
        Initialize OpenAI vision analyzer.

        Args:
            api_key: OpenAI API key
            city_name: Name of the city where the image is located
        """
        self.client = OpenAI(api_key=api_key)
        self.city_name = city_name

    def encode_image(self, image_path: str) -> str:
        """
        Encode image to Base64 string for OpenAI API.

        Args:
            image_path: Path to image file

        Returns:
            Base64 encoded image string
        """
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        except Exception as e:
            print(f"Image encoding failed: {str(e)}")
            return None

    def create_location_prompt(self) -> str:
        """
        Create prompt for location prediction using vision analysis,
        explicitly constraining the prediction to a given city.

        Args:
            city_name (str): Name of the city where the image is located.

        Returns:
            Formatted prompt string
        """
        promptZero = f"""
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

        promptFew = f"""
            You are a professional geographic location analysis expert.
            The provided image is guaranteed to be taken from within {self.city_name}.
            Your task is to analyze the image and predict the three most likely precise geographic coordinates
            of the location **within {self.city_name} only**.

            ### Examples of Analysis (Few-Shot):

            Example 1: North Queen Anne (Residential Slope)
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

            Example 2: Interbay (Maritime Industrial)
            - Input Image: Marina with sailboats, industrial metal sheds, gravel terrain.
            - Output:
            {{
                "city": "Seattle",
                "guesses": [
                    {{
                        "latitude": 47.652913, "longitude": -122.362798, "confidence": 0.94,
                        "reasoning": "Industrial maritime zone along the Lake Washington Ship Canal. The combination of pleasure craft and large-span metal warehouses is specific to the Interbay/Ballard shoreline.",
                        "location_description": "Interbay Marina area near the Ship Canal",
                        "key_indicators": ["Sailboat masts", "Industrial sheds", "Gravel shoreline"]
                    }}
                ]
            }}

            Example 3: Lake Ridge (Hillside Lake View)
            - Input Image: High elevation, expansive lake view, dense canopy.
            - Output:
            {{
                "city": "Seattle",
                "guesses": [
                    {{
                        "latitude": 47.509000, "longitude": -122.243083, "confidence": 0.89,
                        "reasoning": "Elevated ridge position providing a direct view of Lake Washington. Dense Southeast Seattle vegetation (madronas) and water-oriented residential decks are key markers for Lake Ridge.",
                        "location_description": "Lake Ridge hillside overlooking Lake Washington",
                        "key_indicators": ["Lake Washington view", "Ridge topography", "Dense canopy"]
                    }}
                ]
            }}

            Example 4: South Beacon Hill (Plateau Residential)
            - Input Image: Flat residential street, blue/black waste bins, power lines, distant hill view.
            - Output:
            {{
                "city": "Seattle",
                "guesses": [
                    {{
                        "latitude": 47.527000, "longitude": -122.283000, "confidence": 0.87,
                        "reasoning": "Standard South Seattle residential grid with Seattle Public Utilities bins. The plateau view looking east toward Rainier Valley and the older rambler-style homes are specific to South Beacon Hill.",
                        "location_description": "South Beacon Hill residential area",
                        "key_indicators": ["SPU waste bins", "Rambler architecture", "Power line grid"]
                    }}
                ]
            }}

            Example 5: Wedgwood (North Seattle Residential)
            - Input Image: Quiet street, well-maintained yards, specific street lighting, American flag.
            - Output:
            {{
                "city": "Seattle",
                "guesses": [
                    {{
                        "latitude": 47.697884, "longitude": -122.282989, "confidence": 0.90,
                        "reasoning": "Typical North Seattle residential character in Wedgwood. Features flat-to-gently-rolling terrain, older but well-manicured 1940s-50s housing stock, and specific city-standard wooden utility poles with street lamps.",
                        "location_description": "Wedgwood neighborhood, North Seattle",
                        "key_indicators": ["1940s-50s housing", "Manicured yards", "Standard North Seattle street layout"]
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
            - Predictions must be within {self.city_name}.
            - Latitude/Longitude precision: 6 decimal places.

            Please analyze the NEW image provided below and output your prediction.
            """
        return promptFew


    def analyze_image_location(self, image_path: str) -> Dict:
        """
        Analyze image and return coordinate location using OpenAI vision model.

        Args:
            image_path: Path to image file

        Returns:
            Dictionary containing coordinates and analysis results
        """
        try:
            # Encode image to Base64
            print(f"Encoding image: {image_path}")
            base64_image = self.encode_image(image_path)

            if base64_image is None:
                return {
                    "success": False,
                    "error": "Image encoding failed"
                }

            print("Image encoded successfully")

            # Create prompt
            prompt = self.create_location_prompt()
            print(prompt)
            # Send request to OpenAI
            print("Sending request to OpenAI API...")
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                temperature=0.1,
                max_tokens=1000
            )

            content = response.choices[0].message.content

            # Try to parse JSON result
            try:
                # Extract JSON part
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                if json_start != -1 and json_end != -1:
                    json_str = content[json_start:json_end]
                    location_data = json.loads(json_str)
                    return {
                        "success": True,
                        "data": location_data,
                        "raw_response": content
                    }
                else:
                    return {
                        "success": False,
                        "error": "Unable to extract JSON data from response",
                        "raw_response": content
                    }
            except json.JSONDecodeError as e:
                return {
                    "success": False,
                    "error": f"JSON parsing error: {str(e)}",
                    "raw_response": content
                }

        except Exception as e:
            return {
                "success": False,
                "error": f"Analysis process error: {str(e)}"
            }

class GoogleVisionAnalyzer:
    """
    Analyze images using Google's Gemini vision model (Gemini 2.5) to determine geographic coordinates.
    Uses Gemini's vision capabilities to directly analyze image content without feature extraction.
    """

    def __init__(self, api_key: str, city_name: str,
                 temperature: float = 0.1, thinking_budget: Optional[int] = 0):
        """
        Initialize Gemini vision analyzer.

        Args:
            api_key: Google Gemini API key
            city_name: Name of the city where the image is located
            temperature: Sampling temperature (paper setting: 0.1)
            thinking_budget: Gemini thinking budget in tokens (paper setting: 0, i.e. thinking off);
                None leaves it at the API default
        """
        self.client = genai.Client(api_key=api_key)
        self.city_name = city_name
        self.temperature = temperature
        self.thinking_budget = thinking_budget

    def generation_config(self):
        """Decoding settings sent with every request (see Section 3.2 of the paper)."""
        kwargs = {"temperature": self.temperature}
        if self.thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return types.GenerateContentConfig(**kwargs)

    def create_location_prompt(self) -> str:
        """
        Create prompt for location prediction using Gemini vision analysis,
        explicitly constraining the prediction to a given city.

        Returns:
            Formatted prompt string
        """
        prompt = f"""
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
        return prompt

    def analyze_image_location(self, image_path: str) -> dict:
        """
        Analyze image and return coordinate location using Gemini vision model.

        Args:
            image_path: Path to image file

        Returns:
            Dictionary containing coordinates and analysis results
        """
        try:
            # 1. Upload the image file using the Files API
            print(f"Uploading image to Gemini: {image_path}")
            uploaded_file = self.client.files.upload(file=image_path)
            print("Image uploaded successfully.")

            # 2. Prepare input contents (file reference and prompt)
            prompt = self.create_location_prompt()
            contents = [
                uploaded_file,
                prompt
            ]

            # 3. Call generate_content using the uploaded file reference
            print("Sending request to Gemini API (generate_content)...")
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=contents,
                config=self.generation_config()
            )

            # 4. Get and parse response text
            content = response.text

            try:
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                if json_start != -1 and json_end != -1:
                    json_str = content[json_start:json_end]
                    location_data = json.loads(json_str)
                    return {
                        "success": True,
                        "data": location_data,
                        "raw_response": content
                    }
                else:
                    return {
                        "success": False,
                        "error": "Unable to extract JSON data from response",
                        "raw_response": content
                    }
            except json.JSONDecodeError as e:
                return {
                    "success": False,
                    "error": f"JSON parsing error: {str(e)}",
                    "raw_response": content
                }
            finally:
                # 5. Optionally cleanup file (will auto-expire after 48h otherwise)
                try:
                    self.client.files.delete(name=uploaded_file.name)
                except Exception:
                    pass

        except Exception as e:
            return {
                "success": False,
                "error": f"Analysis process error: {str(e)}"
            }



def main():
    """
    Main function - demonstrate how to use OpenAI vision analyzer
    """
    import sys, os as _os
    sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from config import OPENAI_API_KEY, GOOGLE_GEMINI_API_KEY as Google_API_KEY

    # Create analyzer instance
    OPENAI_analyzer = OpenAIVisionAnalyzer(OPENAI_API_KEY, "seattle")
    #google_analyzer = GoogleVisionAnalyzer(Google_API_KEY, "chicago")

    # Example: Analyze single image
    print("=== Single Image Analysis Example ===")
    sample_image = "gsv_seattle_bbox/1_0_47.4910174881113_-122.26968747986324_h0_f90_p0.jpg"
    if os.path.exists(sample_image):
        result = OPENAI_analyzer.analyze_image_location(sample_image)
        #result = google_analyzer.analyze_image_location(sample_image)
        if result["success"]:
            data = result["data"]
            #print(data)
            print(f"Analysis successful!")
            print(f"Coordinates: {data['guesses'][0]['latitude']}, {data['guesses'][0]['longitude']}")
            print(f"Confidence: {data['guesses'][0]['confidence']}")
            print(f"Location description: {data['guesses'][0]['location_description']}")
            print(f"Key indicators: {data['guesses'][0]['key_indicators']}")
        else:
            print(f"Analysis failed: {result['error']}")
    else:
        print(f"Sample image does not exist: {sample_image}")

if __name__ == "__main__":
    main()