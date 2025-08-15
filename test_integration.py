#!/usr/bin/env python3
"""
Integration test script that runs the full pipeline end-to-end.
Usage: python test_integration.py <path_to_chart_image>
"""

import sys
import os
import tempfile
import numpy as np
from PIL import Image, ImageDraw

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.llm_analyzer import LLMAnalyzer
from src.cv_processor import CVProcessor
from src.validator import ResultValidator


def create_synthetic_chart():
    """Create a synthetic box plot for testing when no real image is available."""
    
    # Create image
    width, height = 800, 600
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    
    # Chart boundaries
    chart_left, chart_right = 150, 650
    chart_top, chart_bottom = 100, 450
    
    # Draw chart border
    draw.rectangle([(chart_left, chart_top), (chart_right, chart_bottom)], outline='black', width=2)
    
    # Draw two box plots (2024 and 2025)
    categories = [
        {'name': '2024', 'x_center': 300},
        {'name': '2025', 'x_center': 500}
    ]
    
    # Define marker colors and shapes
    colors = {
        '10th': 'red',      # Red square
        '25th': 'blue',     # Blue diamond  
        'mean': 'green',    # Green triangle
        '75th': 'black',    # Black circle
        '90th': 'gray'      # Gray X
    }
    
    # Y positions for percentiles (pixel coordinates)
    y_positions_2024 = {
        '10th': 400,   # ~50
        '25th': 350,   # ~65
        'mean': 300,   # ~85
        '75th': 250,   # ~110
        '90th': 150    # ~160
    }
    
    y_positions_2025 = {
        '10th': 390,   # ~55
        '25th': 340,   # ~70
        'mean': 310,   # ~90
        '75th': 250,   # ~110
        '90th': 120    # ~180
    }
    
    positions = [y_positions_2024, y_positions_2025]
    
    # Draw markers
    for cat_idx, category in enumerate(categories):
        x_center = category['x_center']
        y_pos = positions[cat_idx]
        
        # Draw category label
        draw.text((x_center - 20, chart_bottom + 20), category['name'], fill='black')
        
        # Draw percentile markers
        for percentile, y in y_pos.items():
            color = colors[percentile]
            
            if percentile == '10th':  # Square
                draw.rectangle([(x_center-4, y-4), (x_center+4, y+4)], fill=color, outline=color)
            elif percentile == '25th':  # Diamond (rotated square)
                points = [(x_center, y-5), (x_center+5, y), (x_center, y+5), (x_center-5, y)]
                draw.polygon(points, fill=color, outline=color)
            elif percentile == 'mean':  # Triangle
                points = [(x_center, y-5), (x_center-5, y+5), (x_center+5, y+5)]
                draw.polygon(points, fill=color, outline=color)
            elif percentile == '75th':  # Circle
                draw.ellipse([(x_center-4, y-4), (x_center+4, y+4)], fill=color, outline=color)
            elif percentile == '90th':  # X shape
                draw.line([(x_center-4, y-4), (x_center+4, y+4)], fill=color, width=2)
                draw.line([(x_center-4, y+4), (x_center+4, y-4)], fill=color, width=2)
    
    # Draw Y-axis labels
    y_labels = [(chart_bottom, '40'), (chart_bottom - 100, '100'), (chart_top, '200')]
    for y, label in y_labels:
        draw.text((chart_left - 30, y), label, fill='black')
    
    # Add title
    draw.text((width//2 - 100, 30), 'Test SCR vs. net premium', fill='black')
    
    return image


def test_full_pipeline(image_path=None):
    """Test the complete pipeline from image to final results."""
    
    print("🚀 Integration Test - Full Pipeline")
    print("=" * 60)
    
    # Create or use provided image
    if image_path and os.path.exists(image_path):
        print(f"📁 Using provided image: {image_path}")
        temp_path = image_path
        cleanup_temp = False
    else:
        print("🎨 Creating synthetic test image...")
        synthetic_image = create_synthetic_chart()
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
            synthetic_image.save(tmp_file.name)
            temp_path = tmp_file.name
            cleanup_temp = True
        
        print(f"💾 Saved synthetic image to: {temp_path}")
    
    try:
        # Step 1: LLM Analysis
        print("\n🤖 Step 1: LLM Analysis")
        print("-" * 30)
        
        llm_analyzer = LLMAnalyzer()
        llm_analysis = llm_analyzer.mock_analyze_chart(temp_path)
        
        print(f"✅ Chart title: {llm_analysis.chart_title}")
        print(f"✅ Y-axis range: {llm_analysis.y_axis_min} - {llm_analysis.y_axis_max}")
        print(f"✅ Categories: {llm_analysis.categories}")
        print(f"✅ LLM confidence: {llm_analysis.confidence:.2f}")
        
        # Step 2: Computer Vision
        print("\n🔍 Step 2: Computer Vision Processing")
        print("-" * 40)
        
        cv_processor = CVProcessor(debug_mode=True)
        cv_results = cv_processor.process_image(temp_path, llm_analysis)
        cv_values = cv_processor.convert_to_values(
            cv_results.detected_markers, cv_results.chart_region, cv_results.scale_info
        )
        
        total_markers = sum(len(markers) for markers in cv_results.detected_markers.values())
        print(f"✅ Chart region: {cv_results.chart_region.width} x {cv_results.chart_region.height}")
        print(f"✅ Total markers detected: {total_markers}")
        print(f"✅ Scale: {cv_results.scale_info['pixels_per_unit']:.2f} pixels/unit")
        
        # Step 3: Validation
        print("\n✅ Step 3: Validation")
        print("-" * 25)
        
        validator = ResultValidator(tolerance_percent=15.0)
        validation_summary = validator.validate_results(llm_analysis, cv_results, cv_values)
        
        print(f"✅ Total comparisons: {validation_summary.total_comparisons}")
        print(f"✅ Valid comparisons: {validation_summary.valid_comparisons}")
        print(f"✅ Success rate: {validation_summary.valid_comparisons/max(validation_summary.total_comparisons,1)*100:.1f}%")
        print(f"✅ Overall confidence: {validation_summary.overall_confidence:.2f}")
        
        # Step 4: Final Results
        print("\n🎯 Step 4: Final Results")
        print("-" * 30)
        
        best_estimates = validator.get_best_estimates(validation_summary)
        
        print("📊 Extracted Data:")
        print(f"{'Category':<10} {'10th':<6} {'25th':<6} {'Mean':<6} {'75th':<6} {'90th':<6}")
        print("-" * 50)
        
        for category in sorted(best_estimates.keys()):
            percentiles = best_estimates[category]
            row = f"{category:<10} "
            for p in ['10th', '25th', 'mean', '75th', '90th']:
                val = percentiles.get(p, 0)
                row += f"{val:<6.1f} "
            print(row)
        
        # Comparison with LLM estimates
        print("\n📈 LLM vs Final Comparison:")
        print(f"{'Category':<8} {'Metric':<6} {'LLM':<8} {'Final':<8} {'Source':<8}")
        print("-" * 50)
        
        for category in sorted(best_estimates.keys()):
            if category in llm_analysis.percentiles:
                final_vals = best_estimates[category]
                llm_vals = llm_analysis.percentiles[category]
                
                for percentile in ['10th', '25th', 'mean', '75th', '90th']:
                    if percentile in final_vals and percentile in llm_vals:
                        final_val = final_vals[percentile]
                        llm_val = llm_vals[percentile]
                        
                        # Determine source
                        source = "LLM"
                        for result in validation_summary.detailed_results:
                            if result.category == category and result.percentile == percentile:
                                if result.confidence_score >= 0.8:
                                    source = "CV"
                                elif result.confidence_score >= 0.6:
                                    source = "AVG"
                                break
                        
                        print(f"{category:<8} {percentile:<6} {llm_val:<8.1f} {final_val:<8.1f} {source:<8}")
        
        # Save debug images
        if cv_processor.debug_images:
            debug_dir = "integration_test_output"
            cv_processor.save_debug_images(debug_dir)
            print(f"\n🖼️  Debug images saved to: {debug_dir}/")
        
        # Validation report
        print(f"\n📋 Full Validation Report:")
        print(validator.generate_report(validation_summary))
        
        print(f"\n🎉 Integration test completed successfully!")
        
        # Test summary
        if validation_summary.overall_confidence >= 0.7:
            print("✅ HIGH CONFIDENCE: Pipeline working well")
        elif validation_summary.overall_confidence >= 0.5:
            print("⚠️ MODERATE CONFIDENCE: Some issues detected")  
        else:
            print("❌ LOW CONFIDENCE: Significant problems")
        
        return True
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Clean up temporary file
        if cleanup_temp and os.path.exists(temp_path):
            os.unlink(temp_path)


def main():
    """Main integration test runner."""
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = None
    
    success = test_full_pipeline(image_path)
    
    if success:
        print(f"\n✅ Integration test PASSED")
        return 0
    else:
        print(f"\n❌ Integration test FAILED")
        return 1


if __name__ == "__main__":
    exit(main())