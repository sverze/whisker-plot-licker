"""
Tests for Computer Vision processor module.
"""

import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch
from src.cv_processor import CVProcessor, ChartRegion, DetectedMarker, CVResults


class TestCVProcessor:
    
    def create_mock_image(self, width=800, height=600):
        """Create a mock chart image for testing."""
        image = np.ones((height, width, 3), dtype=np.uint8) * 255  # White background
        
        # Draw chart boundaries (simplified)
        cv2.rectangle(image, (100, 50), (700, 500), (0, 0, 0), 2)
        
        # Add some mock markers
        cv2.circle(image, (200, 300), 5, (0, 0, 255), -1)  # Red marker
        cv2.circle(image, (600, 250), 5, (255, 0, 0), -1)  # Blue marker
        
        return image
    
    @patch('cv2.imread')
    def test_process_image_basic(self, mock_imread):
        """Test basic image processing pipeline."""
        mock_image = self.create_mock_image()
        mock_imread.return_value = mock_image
        
        processor = CVProcessor(debug_mode=False)
        results = processor.process_image("dummy_path.png")
        
        assert isinstance(results, CVResults)
        assert isinstance(results.chart_region, ChartRegion)
        assert isinstance(results.detected_markers, dict)
        assert isinstance(results.scale_info, dict)
    
    def test_chart_region_detection(self):
        """Test chart region boundary detection."""
        processor = CVProcessor(debug_mode=False)
        mock_image = self.create_mock_image()
        gray = cv2.cvtColor(mock_image, cv2.COLOR_BGR2GRAY)
        
        region = processor._detect_chart_region(gray, mock_image)
        
        assert isinstance(region, ChartRegion)
        assert region.left < region.right
        assert region.top < region.bottom
        assert region.width > 0
        assert region.height > 0
    
    def test_scale_calibration_with_llm(self):
        """Test scale calibration using LLM analysis."""
        processor = CVProcessor()
        
        # Mock LLM analysis
        mock_llm = Mock()
        mock_llm.y_axis_min = 40.0
        mock_llm.y_axis_max = 200.0
        
        chart_region = ChartRegion(left=100, right=700, top=50, bottom=500, width=600, height=450)
        
        scale_info = processor._calibrate_scale(None, chart_region, mock_llm)
        
        assert 'pixels_per_unit' in scale_info
        assert 'y_offset' in scale_info
        assert scale_info['y_offset'] == 40.0
        
        expected_pixels_per_unit = 450 / (200 - 40)  # height / y_range
        assert abs(scale_info['pixels_per_unit'] - expected_pixels_per_unit) < 0.1
    
    def test_scale_calibration_fallback(self):
        """Test scale calibration without LLM analysis."""
        processor = CVProcessor()
        chart_region = ChartRegion(left=100, right=700, top=50, bottom=500, width=600, height=450)
        
        scale_info = processor._calibrate_scale(None, chart_region, llm_analysis=None)
        
        assert 'pixels_per_unit' in scale_info
        assert 'y_offset' in scale_info
        assert scale_info['y_offset'] == 40.0  # Fallback value
    
    def test_convert_to_values(self):
        """Test conversion from pixel coordinates to actual values."""
        processor = CVProcessor()
        
        # Mock detected markers
        markers = {
            "2024": [
                DetectedMarker(x=200, y=300, marker_type="mean", confidence=0.8),
                DetectedMarker(x=200, y=250, marker_type="75th", confidence=0.8)
            ]
        }
        
        chart_region = ChartRegion(left=100, right=700, top=50, bottom=500, width=600, height=450)
        scale_info = {'pixels_per_unit': 2.8125, 'y_offset': 40.0}  # 450 pixels / 160 units
        
        values = processor.convert_to_values(markers, chart_region, scale_info)
        
        assert "2024" in values
        assert "mean" in values["2024"]
        assert "75th" in values["2024"]
        
        # Values should be reasonable (between 40-200)
        assert 40 <= values["2024"]["mean"] <= 200
        assert 40 <= values["2024"]["75th"] <= 200
    
    @patch('cv2.imread')
    def test_image_not_found(self, mock_imread):
        """Test handling of missing image files."""
        mock_imread.return_value = None
        
        processor = CVProcessor()
        
        with pytest.raises(ValueError, match="Could not load image"):
            processor.process_image("nonexistent.png")
    
    def test_debug_mode(self):
        """Test debug mode functionality."""
        processor = CVProcessor(debug_mode=True)
        
        # Store a test debug image
        test_image = np.ones((100, 100), dtype=np.uint8)
        processor._store_debug_image("test", test_image)
        
        assert "test" in processor.debug_images
        assert np.array_equal(processor.debug_images["test"], test_image)
    
    def test_debug_mode_disabled(self):
        """Test that debug images are not stored when debug mode is off."""
        processor = CVProcessor(debug_mode=False)
        
        test_image = np.ones((100, 100), dtype=np.uint8)
        processor._store_debug_image("test", test_image)
        
        assert len(processor.debug_images) == 0
    
    @patch('cv2.imwrite')
    @patch('os.makedirs')
    def test_save_debug_images(self, mock_makedirs, mock_imwrite):
        """Test saving debug images to disk."""
        processor = CVProcessor(debug_mode=True)
        
        # Add some mock debug images
        processor.debug_images["test1"] = np.ones((100, 100), dtype=np.uint8)
        processor.debug_images["test2"] = np.ones((50, 50), dtype=np.uint8)
        
        processor.save_debug_images("output_dir")
        
        mock_makedirs.assert_called_once_with("output_dir", exist_ok=True)
        assert mock_imwrite.call_count == 2
    
    def test_detected_marker_dataclass(self):
        """Test DetectedMarker dataclass."""
        marker = DetectedMarker(x=100, y=200, marker_type="mean", confidence=0.9)
        
        assert marker.x == 100
        assert marker.y == 200
        assert marker.marker_type == "mean"
        assert marker.confidence == 0.9
    
    def test_chart_region_dataclass(self):
        """Test ChartRegion dataclass."""
        region = ChartRegion(left=10, right=90, top=20, bottom=80, width=80, height=60)
        
        assert region.left == 10
        assert region.right == 90
        assert region.width == 80
        assert region.height == 60