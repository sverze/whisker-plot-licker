#!/usr/bin/env python3
"""
Manual test script for CV processor.
Usage: python test_cv_manual.py <path_to_chart_image>
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.cv_processor import CVProcessor
from src.llm_analyzer import LLMAnalyzer


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_cv_manual.py <path_to_chart_image>")
        print("Example: python test_cv_manual.py sample_data/chart.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    
    print(f"🔍 Processing chart with Computer Vision: {image_path}")
    print("=" * 60)
    
    try:
        # Get LLM analysis for scale calibration
        print("📊 Getting LLM analysis for scale calibration...")
        llm_analyzer = LLMAnalyzer()
        llm_analysis = llm_analyzer.mock_analyze_chart(image_path)
        
        # Process with CV
        print("🖥️  Running computer vision analysis...")
        cv_processor = CVProcessor(debug_mode=True)
        cv_results = cv_processor.process_image(image_path, llm_analysis)
        
        # Display results
        print(f"\n📐 Chart Region Detection:")
        region = cv_results.chart_region
        print(f"  Boundaries: ({region.left}, {region.top}) to ({region.right}, {region.bottom})")
        print(f"  Size: {region.width} x {region.height} pixels")
        
        print(f"\n🎯 Scale Calibration:")
        scale = cv_results.scale_info
        print(f"  Pixels per unit: {scale['pixels_per_unit']:.2f}")
        print(f"  Y-axis offset: {scale['y_offset']:.1f}")
        
        print(f"\n🔍 Marker Detection Results:")
        total_markers = sum(len(markers) for markers in cv_results.detected_markers.values())
        print(f"  Total markers detected: {total_markers}")
        
        for category, markers in cv_results.detected_markers.items():
            print(f"\n  {category} ({len(markers)} markers):")
            for marker in markers:
                print(f"    {marker.marker_type:<6}: pixel ({marker.x:3d}, {marker.y:3d}) "
                      f"confidence={marker.confidence:.2f}")
        
        # Convert to actual values
        print(f"\n📊 Extracted Values:")
        print("-" * 50)
        values = cv_processor.convert_to_values(
            cv_results.detected_markers, cv_results.chart_region, cv_results.scale_info
        )
        
        # Print comparison table
        print(f"{'Category':<10} {'10th':<6} {'25th':<6} {'Mean':<6} {'75th':<6} {'90th':<6}")
        print("-" * 50)
        
        for category in ["2024", "2025"]:
            if category in values:
                percentiles = values[category]
                row = f"{category:<10} "
                for p in ['10th', '25th', 'mean', '75th', '90th']:
                    val = percentiles.get(p, 0)
                    row += f"{val:<6.1f} "
                print(row)
            else:
                print(f"{category:<10} No markers detected")
        
        # Compare with LLM estimates
        print(f"\n📊 Comparison with LLM Estimates:")
        print("-" * 60)
        print(f"{'Category':<8} {'Metric':<6} {'CV':<8} {'LLM':<8} {'Diff':<8}")
        print("-" * 60)
        
        for category in ["2024", "2025"]:
            if category in values and category in llm_analysis.percentiles:
                cv_vals = values[category]
                llm_vals = llm_analysis.percentiles[category]
                
                for percentile in ['10th', '25th', 'mean', '75th', '90th']:
                    cv_val = cv_vals.get(percentile, 0)
                    llm_val = llm_vals.get(percentile, 0)
                    diff = abs(cv_val - llm_val)
                    
                    print(f"{category:<8} {percentile:<6} {cv_val:<8.1f} {llm_val:<8.1f} {diff:<8.1f}")
        
        # Save debug images
        debug_dir = "debug_output"
        cv_processor.save_debug_images(debug_dir)
        print(f"\n🖼️  Debug images saved to {debug_dir}/")
        print("   - original.png: Original image")
        print("   - edges.png: Edge detection")
        print("   - chart_region.png: Detected chart boundaries")  
        print("   - detected_markers.png: Found markers with labels")
        
        print(f"\n✅ Computer Vision analysis completed!")
        print("\nNext steps:")
        print("1. Check debug images to verify detection accuracy")
        print("2. Adjust color ranges or detection parameters if needed")
        print("3. Test with real Claude API for better LLM analysis")
        
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())