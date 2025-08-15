"""
LLM-based chart analyzer for extracting structure and rough estimates from box plots.
"""

import base64
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import requests
from PIL import Image
import io
import anthropic


@dataclass
class ChartAnalysis:
    """Structure to hold LLM analysis results"""
    y_axis_min: float
    y_axis_max: float
    categories: List[str]  # e.g., ["2024", "2025"]
    percentiles: Dict[str, Dict[str, float]]  # {category: {percentile: value}}
    chart_title: str
    confidence: float  # 0-1 scale


class LLMAnalyzer:
    """Analyzes chart images using Claude API to extract structure and estimates."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
    
    def _create_analysis_prompt(self) -> str:
        """Create structured prompt for chart analysis."""
        return """
        Analyze this box and whisker plot image. Extract the following information in JSON format:

        1. Y-axis range (minimum and maximum values)
        2. Category labels on X-axis (e.g., years, groups)
        3. For each category, estimate the values of all percentile markers:
           - 10th percentile (red square)
           - 25th percentile (blue diamond) 
           - Mean (green triangle)
           - 75th percentile (black circle)
           - 90th percentile (gray X)

        Return ONLY a valid JSON object with this structure:
        {
            "y_axis_min": <number>,
            "y_axis_max": <number>, 
            "chart_title": "<string>",
            "categories": ["<category1>", "<category2>"],
            "percentiles": {
                "<category1>": {
                    "10th": <value>,
                    "25th": <value>,
                    "mean": <value>,
                    "75th": <value>,
                    "90th": <value>
                },
                "<category2>": {
                    "10th": <value>,
                    "25th": <value>,
                    "mean": <value>,
                    "75th": <value>,
                    "90th": <value>
                }
            },
            "confidence": <0-1 number>
        }
        """
    
    def analyze_chart(self, image_path: str) -> ChartAnalysis:
        """
        Send chart image to Claude API for analysis.
        
        Args:
            image_path: Path to the chart image file
            
        Returns:
            ChartAnalysis object with extracted information
        """
        if not self.api_key:
            raise ValueError("API key required for LLM analysis")
        
        try:
            # Initialize Anthropic client
            client = anthropic.Anthropic(api_key=self.api_key)
            
            # Read and encode image
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
            
            # Determine media type based on file extension
            media_type = "image/png"
            if image_path.lower().endswith(('.jpg', '.jpeg')):
                media_type = "image/jpeg"
            
            # Make API request using the SDK
            message = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": self._create_analysis_prompt()
                            },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_data
                                }
                            }
                        ]
                    }
                ]
            )
            
            # Parse response
            analysis_text = message.content[0].text
            
            # Parse JSON response - handle markdown code blocks
            try:
                # Extract JSON from markdown code blocks if present
                json_text = analysis_text.strip()
                if json_text.startswith('```json'):
                    # Remove markdown code block markers
                    json_text = json_text[7:]  # Remove ```json
                    if json_text.endswith('```'):
                        json_text = json_text[:-3]  # Remove closing ```
                elif json_text.startswith('```'):
                    # Handle generic code blocks
                    json_text = json_text[3:]
                    if json_text.endswith('```'):
                        json_text = json_text[:-3]
                
                json_text = json_text.strip()
                
                analysis_data = json.loads(json_text)
                return ChartAnalysis(
                    y_axis_min=analysis_data["y_axis_min"],
                    y_axis_max=analysis_data["y_axis_max"],
                    categories=analysis_data["categories"],
                    percentiles=analysis_data["percentiles"],
                    chart_title=analysis_data["chart_title"],
                    confidence=analysis_data.get("confidence", 0.8)
                )
            except json.JSONDecodeError as e:
                # If JSON parsing still fails, return error details for debugging
                raise ValueError(f"Failed to parse LLM response as JSON. Original response: {analysis_text[:500]}... Error: {e}")
                
        except anthropic.APIError as e:
            raise ValueError(f"Anthropic API error: {e}")
        except Exception as e:
            raise ValueError(f"Error during LLM analysis: {e}")
    
    def mock_analyze_chart(self, image_path: str) -> ChartAnalysis:
        """
        Mock analysis for testing without API calls.
        Returns plausible estimates for the sample chart.
        """
        return ChartAnalysis(
            y_axis_min=40.0,
            y_axis_max=200.0,
            categories=["2024", "2025"],
            percentiles={
                "2024": {
                    "10th": 50.0,
                    "25th": 65.0,
                    "mean": 85.0,
                    "75th": 110.0,
                    "90th": 160.0
                },
                "2025": {
                    "10th": 55.0,
                    "25th": 70.0,
                    "mean": 90.0,
                    "75th": 110.0,
                    "90th": 180.0
                }
            },
            chart_title="Ultimate SCR vs. net premium",
            confidence=0.85
        )


def main():
    """Manual test CLI for LLM analyzer."""
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python llm_analyzer.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    analyzer = LLMAnalyzer()  # Will use mock analysis without API key
    
    print(f"Analyzing chart: {image_path}")
    
    try:
        analysis = analyzer.mock_analyze_chart(image_path)
        print(f"\nChart Analysis Results:")
        print(f"Title: {analysis.chart_title}")
        print(f"Y-axis range: {analysis.y_axis_min} - {analysis.y_axis_max}")
        print(f"Categories: {analysis.categories}")
        print(f"Confidence: {analysis.confidence:.2f}")
        
        print(f"\nPercentile Estimates:")
        for category in analysis.categories:
            print(f"\n{category}:")
            for percentile, value in analysis.percentiles[category].items():
                print(f"  {percentile}: {value:.1f}")
                
    except Exception as e:
        print(f"Error analyzing chart: {e}")


if __name__ == "__main__":
    main()