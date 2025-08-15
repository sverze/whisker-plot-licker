"""
Computer Vision module for precise detection of box plot elements and percentile markers.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from PIL import Image
import os


@dataclass
class DetectedMarker:
    """A detected percentile marker with its coordinates and type."""
    x: int
    y: int
    marker_type: str  # '10th', '25th', 'mean', '75th', '90th'
    confidence: float


@dataclass
class ChartRegion:
    """Defines the chart plotting area boundaries."""
    left: int
    right: int
    top: int
    bottom: int
    width: int
    height: int


@dataclass
class CVResults:
    """Results from computer vision processing."""
    chart_region: ChartRegion
    detected_markers: Dict[str, List[DetectedMarker]]  # {category: [markers]}
    scale_info: Dict[str, float]  # {'pixels_per_unit', 'y_offset'}
    debug_images: Dict[str, np.ndarray]  # For visualization


class CVProcessor:
    """Computer Vision processor for extracting precise measurements from box plots."""
    
    def __init__(self, debug_mode: bool = True):
        self.debug_mode = debug_mode
        self.debug_images = {}
    
    def process_image(self, image_path: str, llm_analysis=None) -> CVResults:
        """
        Process chart image to detect precise marker locations.
        
        Args:
            image_path: Path to chart image
            llm_analysis: Optional LLM analysis results for scale calibration
            
        Returns:
            CVResults with detected markers and measurements
        """
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self._store_debug_image("original", image)
        self._store_debug_image("grayscale", gray)
        
        # Detect chart boundaries
        chart_region = self._detect_chart_region(gray, image)
        
        # Detect grid lines for scale calibration
        scale_info = self._calibrate_scale(gray, chart_region, llm_analysis)
        
        # Detect percentile markers
        detected_markers = self._detect_percentile_markers(image, chart_region)
        
        return CVResults(
            chart_region=chart_region,
            detected_markers=detected_markers,
            scale_info=scale_info,
            debug_images=self.debug_images.copy()
        )
    
    def _detect_chart_region(self, gray: np.ndarray, color_image: np.ndarray) -> ChartRegion:
        """Detect the main chart plotting area boundaries."""
        height, width = gray.shape
        
        # Find chart boundaries using edge detection
        edges = cv2.Canny(gray, 50, 150)
        self._store_debug_image("edges", edges)
        
        # Find horizontal and vertical lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)
        
        # Find chart boundaries
        # Look for prominent horizontal lines (top/bottom of chart)
        h_line_points = np.where(horizontal_lines > 0)
        v_line_points = np.where(vertical_lines > 0)
        
        if len(h_line_points[0]) > 0 and len(v_line_points[0]) > 0:
            top = np.min(h_line_points[0])
            bottom = np.max(h_line_points[0])
            left = np.min(v_line_points[1])
            right = np.max(v_line_points[1])
        else:
            # Fallback: assume chart takes up central 70% of image
            margin_h = int(height * 0.15)
            margin_w = int(width * 0.15)
            top, bottom = margin_h, height - margin_h
            left, right = margin_w, width - margin_w
        
        # Create debug visualization
        debug_chart = color_image.copy()
        cv2.rectangle(debug_chart, (left, top), (right, bottom), (0, 255, 0), 2)
        self._store_debug_image("chart_region", debug_chart)
        
        return ChartRegion(
            left=left, right=right, top=top, bottom=bottom,
            width=right-left, height=bottom-top
        )
    
    def _calibrate_scale(self, gray: np.ndarray, chart_region: ChartRegion, 
                        llm_analysis=None) -> Dict[str, float]:
        """Calibrate pixel-to-value scale using chart region and LLM data."""
        if llm_analysis:
            # Use LLM-provided Y-axis range
            y_range = llm_analysis.y_axis_max - llm_analysis.y_axis_min
            pixels_per_unit = chart_region.height / y_range
            y_offset = llm_analysis.y_axis_min
        else:
            # Fallback: Try to detect axis labels with OCR or use common range
            # For now, use common financial chart range
            pixels_per_unit = chart_region.height / 160.0  # 40-200 range (common for SCR charts)
            y_offset = 40.0
        
        return {
            'pixels_per_unit': pixels_per_unit,
            'y_offset': y_offset,
            'scale_method': 'LLM' if llm_analysis else 'Default'
        }
    
    def _detect_percentile_markers(self, image: np.ndarray, 
                                 chart_region: ChartRegion) -> Dict[str, List[DetectedMarker]]:
        """Detect different percentile marker types within the chart region."""
        # Extract chart area
        chart_area = image[chart_region.top:chart_region.bottom, 
                          chart_region.left:chart_region.right]
        
        detected_markers = {"2024": [], "2025": []}  # Assuming two categories
        
        # Convert to different color spaces for better detection
        hsv = cv2.cvtColor(chart_area, cv2.COLOR_BGR2HSV)
        
        # Define improved color ranges for different markers based on typical chart colors
        marker_colors = {
            '10th': {  # Red square - more precise red detection
                'name': 'red_square', 
                'ranges': [
                    {'lower': np.array([0, 100, 100]), 'upper': np.array([10, 255, 255])},    # Red hue 1
                    {'lower': np.array([170, 100, 100]), 'upper': np.array([180, 255, 255])}  # Red hue 2
                ]
            },
            '25th': {  # Blue diamond - broader blue range
                'name': 'blue_diamond', 
                'ranges': [
                    {'lower': np.array([90, 80, 80]), 'upper': np.array([130, 255, 255])}
                ]
            },
            'mean': {  # Green triangle - broader green range
                'name': 'green_triangle', 
                'ranges': [
                    {'lower': np.array([35, 80, 80]), 'upper': np.array([85, 255, 255])}
                ]
            },
            '75th': {  # Black circle - better black detection
                'name': 'black_circle', 
                'ranges': [
                    {'lower': np.array([0, 0, 0]), 'upper': np.array([180, 255, 80])}
                ]
            },
            '90th': {  # Gray X - improved gray detection
                'name': 'gray_x', 
                'ranges': [
                    {'lower': np.array([0, 0, 80]), 'upper': np.array([180, 80, 200])}
                ]
            }
        }
        
        # Detect each marker type using improved multi-range detection
        for percentile, color_info in marker_colors.items():
            # Combine masks from all color ranges for this marker
            combined_mask = None
            for color_range in color_info['ranges']:
                mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
                if combined_mask is None:
                    combined_mask = mask
                else:
                    combined_mask = cv2.bitwise_or(combined_mask, mask)
            
            # Apply morphological operations to clean up the mask
            kernel = np.ones((3,3), np.uint8)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
            
            # Store debug mask
            self._store_debug_image(f"mask_{percentile}", combined_mask)
            
            # Find contours
            contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter and classify contours with improved criteria
            candidates = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if 8 < area < 300:  # More lenient size range
                    # Get center point
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        
                        # Calculate confidence based on area and shape
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area / (perimeter * perimeter)
                            confidence = min(0.9, max(0.3, circularity * 0.8 + area / 200 * 0.2))
                        else:
                            confidence = 0.5
                        
                        candidates.append({
                            'cx': cx, 'cy': cy, 'area': area, 'confidence': confidence
                        })
            
            # For each category (2024, 2025), pick the best candidate
            # Split candidates by X position
            mid_x_chart = chart_region.width // 2
            
            for category, is_left in [("2024", True), ("2025", False)]:
                category_candidates = []
                for candidate in candidates:
                    if (is_left and candidate['cx'] < mid_x_chart) or (not is_left and candidate['cx'] >= mid_x_chart):
                        category_candidates.append(candidate)
                
                if category_candidates:
                    # Pick candidate with highest confidence, but also consider Y position reasonableness
                    # Apply bonus for candidates that are in reasonable Y positions relative to percentile
                    for candidate in category_candidates:
                        # Expected Y positions (higher percentiles should be lower on image = smaller Y values)
                        expected_y_order = {'10th': 0.8, '25th': 0.65, 'mean': 0.5, '75th': 0.35, '90th': 0.2}
                        expected_relative_y = expected_y_order.get(percentile, 0.5)
                        actual_relative_y = candidate['cy'] / chart_region.height
                        
                        # Apply position bonus (closer to expected = higher bonus)
                        position_accuracy = 1.0 - min(1.0, abs(expected_relative_y - actual_relative_y) * 2)
                        candidate['total_score'] = candidate['confidence'] * 0.7 + position_accuracy * 0.3
                    
                    # Pick candidate with highest total score
                    best_candidate = max(category_candidates, key=lambda x: x['total_score'])
                    
                    # Convert back to original image coordinates
                    abs_x = best_candidate['cx'] + chart_region.left
                    abs_y = best_candidate['cy'] + chart_region.top
                    
                    marker = DetectedMarker(
                        x=abs_x, y=abs_y,
                        marker_type=percentile,
                        confidence=best_candidate['confidence']
                    )
                    detected_markers[category].append(marker)
        
        # Create debug visualization
        debug_markers = image.copy()
        colors = {'10th': (0, 0, 255), '25th': (255, 0, 0), 'mean': (0, 255, 0), 
                 '75th': (0, 0, 0), '90th': (128, 128, 128)}
        
        for category, markers in detected_markers.items():
            for marker in markers:
                color = colors.get(marker.marker_type, (255, 255, 255))
                cv2.circle(debug_markers, (marker.x, marker.y), 5, color, -1)
                cv2.putText(debug_markers, f"{marker.marker_type}", 
                           (marker.x + 10, marker.y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        self._store_debug_image("detected_markers", debug_markers)
        
        # Post-process: Validate marker ordering within each category
        detected_markers = self._validate_marker_ordering(detected_markers, chart_region)
        
        return detected_markers
    
    def _validate_marker_ordering(self, detected_markers: Dict[str, List[DetectedMarker]], 
                                chart_region: ChartRegion) -> Dict[str, List[DetectedMarker]]:
        """Validate that markers follow expected percentile ordering (higher percentiles = lower Y coordinates)."""
        validated_markers = {}
        
        # Expected ordering (10th should be highest Y, 90th should be lowest Y)
        percentile_order = ['90th', '75th', 'mean', '25th', '10th']  # From lowest Y to highest Y
        
        for category, markers in detected_markers.items():
            if len(markers) < 2:  # Need at least 2 markers to validate ordering
                validated_markers[category] = markers
                continue
            
            # Group markers by type
            markers_by_type = {marker.marker_type: marker for marker in markers}
            
            # Check if we have a reasonable ordering
            ordered_markers = []
            prev_y = -1  # Start with invalid Y
            
            for percentile in percentile_order:
                if percentile in markers_by_type:
                    marker = markers_by_type[percentile]
                    current_y = marker.y
                    
                    # If this marker violates ordering, reduce its confidence
                    if prev_y != -1 and current_y < prev_y:  # Should be increasing Y
                        # This marker is out of order, reduce confidence
                        marker = DetectedMarker(
                            x=marker.x, y=marker.y, 
                            marker_type=marker.marker_type,
                            confidence=max(0.1, marker.confidence * 0.5)  # Reduce confidence
                        )
                    
                    ordered_markers.append(marker)
                    prev_y = current_y
            
            # Add any remaining markers that weren't in the expected order
            for marker in markers:
                if marker.marker_type not in [m.marker_type for m in ordered_markers]:
                    ordered_markers.append(marker)
            
            validated_markers[category] = ordered_markers
        
        return validated_markers
    
    def convert_to_values(self, detected_markers: Dict[str, List[DetectedMarker]], 
                         chart_region: ChartRegion, scale_info: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        """Convert pixel coordinates to actual values using scale calibration."""
        results = {}
        
        for category, markers in detected_markers.items():
            category_results = {}
            
            for marker in markers:
                # Convert Y coordinate to value
                # Y coordinates are inverted in images (0 = top)
                pixel_from_bottom = chart_region.bottom - marker.y
                value = (pixel_from_bottom / scale_info['pixels_per_unit']) + scale_info['y_offset']
                category_results[marker.marker_type] = value
            
            results[category] = category_results
        
        return results
    
    def _store_debug_image(self, name: str, image: np.ndarray):
        """Store debug image if debug mode is enabled."""
        if self.debug_mode:
            self.debug_images[name] = image
    
    def save_debug_images(self, output_dir: str):
        """Save all debug images to specified directory."""
        os.makedirs(output_dir, exist_ok=True)
        
        for name, image in self.debug_images.items():
            output_path = os.path.join(output_dir, f"{name}.png")
            cv2.imwrite(output_path, image)
            print(f"Saved debug image: {output_path}")


def main():
    """Manual test CLI for CV processor."""
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python cv_processor.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    processor = CVProcessor(debug_mode=True)
    
    print(f"Processing image: {image_path}")
    
    try:
        results = processor.process_image(image_path)
        
        print(f"\nChart Region:")
        print(f"  Boundaries: ({results.chart_region.left}, {results.chart_region.top}) to "
              f"({results.chart_region.right}, {results.chart_region.bottom})")
        print(f"  Size: {results.chart_region.width} x {results.chart_region.height}")
        
        print(f"\nDetected Markers:")
        for category, markers in results.detected_markers.items():
            print(f"  {category}: {len(markers)} markers")
            for marker in markers:
                print(f"    {marker.marker_type}: ({marker.x}, {marker.y}) confidence={marker.confidence:.2f}")
        
        # Convert to values
        values = processor.convert_to_values(
            results.detected_markers, results.chart_region, results.scale_info
        )
        
        print(f"\nExtracted Values:")
        for category, percentiles in values.items():
            print(f"  {category}:")
            for percentile, value in percentiles.items():
                print(f"    {percentile}: {value:.1f}")
        
        # Save debug images
        processor.save_debug_images("debug_output")
        print(f"\nDebug images saved to debug_output/")
        
    except Exception as e:
        print(f"Error processing image: {e}")


if __name__ == "__main__":
    main()