"""
Tests for LLM analyzer module.
"""

import pytest
import json
from unittest.mock import Mock, patch
from src.llm_analyzer import LLMAnalyzer, ChartAnalysis


class TestLLMAnalyzer:
    
    def test_mock_analyze_chart(self):
        """Test mock analysis returns expected structure."""
        analyzer = LLMAnalyzer()
        result = analyzer.mock_analyze_chart("dummy_path.png")
        
        assert isinstance(result, ChartAnalysis)
        assert result.y_axis_min == 40.0
        assert result.y_axis_max == 200.0
        assert result.categories == ["2024", "2025"]
        assert "2024" in result.percentiles
        assert "2025" in result.percentiles
        assert result.confidence > 0
    
    def test_percentile_structure(self):
        """Test that percentile data has correct structure."""
        analyzer = LLMAnalyzer()
        result = analyzer.mock_analyze_chart("dummy_path.png")
        
        for category in result.categories:
            percentiles = result.percentiles[category]
            expected_keys = {"10th", "25th", "mean", "75th", "90th"}
            assert set(percentiles.keys()) == expected_keys
            
            # Values should be in logical order (mostly)
            assert percentiles["10th"] <= percentiles["25th"]
            assert percentiles["25th"] <= percentiles["75th"]
            assert percentiles["75th"] <= percentiles["90th"]
    
    @patch('requests.post')
    @patch('builtins.open', create=True)
    def test_real_api_call_structure(self, mock_open, mock_post):
        """Test API call structure without making real request."""
        # Mock file reading
        mock_open.return_value.__enter__.return_value.read.return_value = b"fake_image_data"
        
        # Mock API response
        mock_response = Mock()
        mock_response.json.return_value = {
            "content": [{
                "text": json.dumps({
                    "y_axis_min": 40.0,
                    "y_axis_max": 200.0,
                    "chart_title": "Test Chart",
                    "categories": ["A", "B"],
                    "percentiles": {
                        "A": {"10th": 50, "25th": 60, "mean": 70, "75th": 80, "90th": 90},
                        "B": {"10th": 55, "25th": 65, "mean": 75, "75th": 85, "90th": 95}
                    },
                    "confidence": 0.9
                })
            }]
        }
        mock_post.return_value = mock_response
        
        analyzer = LLMAnalyzer(api_key="test_key")
        result = analyzer.analyze_chart("test_image.png")
        
        assert result.chart_title == "Test Chart"
        assert len(result.categories) == 2
        assert mock_post.called
    
    def test_missing_api_key(self):
        """Test that missing API key raises appropriate error."""
        analyzer = LLMAnalyzer()  # No API key
        
        with pytest.raises(ValueError, match="API key required"):
            analyzer.analyze_chart("test_image.png")
    
    def test_invalid_json_response(self):
        """Test handling of invalid JSON responses."""
        with patch('requests.post') as mock_post:
            mock_response = Mock()
            mock_response.json.return_value = {
                "content": [{"text": "Invalid JSON response"}]
            }
            mock_post.return_value = mock_response
            
            with patch('builtins.open', create=True):
                analyzer = LLMAnalyzer(api_key="test_key")
                
                with pytest.raises(ValueError, match="Failed to parse LLM response"):
                    analyzer.analyze_chart("test_image.png")