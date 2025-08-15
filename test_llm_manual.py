#!/usr/bin/env python3
"""
Manual test script for LLM analyzer.
Usage: python test_llm_manual.py <path_to_chart_image>
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.llm_analyzer import LLMAnalyzer


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_llm_manual.py <path_to_chart_image>")
        print("Example: python test_llm_manual.py sample_data/chart.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    
    print(f"🔍 Analyzing chart: {image_path}")
    print("=" * 50)
    
    # Initialize analyzer (will use mock without API key)
    analyzer = LLMAnalyzer()
    
    try:
        # Use mock analysis for now
        analysis = analyzer.mock_analyze_chart(image_path)
        
        print(f"📊 Chart Analysis Results")
        print(f"Title: {analysis.chart_title}")
        print(f"Y-axis range: {analysis.y_axis_min}% - {analysis.y_axis_max}%")
        print(f"Categories: {', '.join(analysis.categories)}")
        print(f"Confidence: {analysis.confidence:.1%}")
        
        print(f"\n📈 Percentile Estimates:")
        print("-" * 30)
        
        # Print table header
        print(f"{'Category':<10} {'10th':<6} {'25th':<6} {'Mean':<6} {'75th':<6} {'90th':<6}")
        print("-" * 50)
        
        # Print data for each category
        for category in analysis.categories:
            percentiles = analysis.percentiles[category]
            print(f"{category:<10} "
                  f"{percentiles['10th']:<6.1f} "
                  f"{percentiles['25th']:<6.1f} "
                  f"{percentiles['mean']:<6.1f} "
                  f"{percentiles['75th']:<6.1f} "
                  f"{percentiles['90th']:<6.1f}")
        
        print("\n✅ Analysis completed successfully!")
        print("\nNext steps:")
        print("1. Add your Claude API key to test real LLM analysis")
        print("2. Run computer vision module to get precise measurements")
        print("3. Compare LLM estimates with CV results")
        
    except Exception as e:
        print(f"❌ Error analyzing chart: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())