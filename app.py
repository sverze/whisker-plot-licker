"""
Streamlit demo application for Whisker Plot Data Extractor.
"""

import streamlit as st
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import io
import os
import tempfile
import base64
import argparse
import sys
from typing import Dict, Any

# Import our modules
from src.llm_analyzer import LLMAnalyzer, ChartAnalysis
from src.cv_processor import CVProcessor, CVResults
from src.validator import ResultValidator, ValidationSummary


def get_api_key():
    """Get API key from environment variable or command line arguments."""
    # First check environment variable
    api_key = os.getenv('ANTHROPIC_API_KEY')
    
    # Then check command line arguments (if not running in Streamlit server mode)
    if not api_key and len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description='Whisker Plot Data Extractor')
        parser.add_argument('--api-key', help='Anthropic API key')
        parser.add_argument('--port', help='Streamlit port (ignored, for compatibility)')
        
        try:
            args, _ = parser.parse_known_args()
            if args.api_key:
                api_key = args.api_key
        except:
            pass  # Ignore parsing errors in Streamlit context
    
    return api_key


def setup_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Whisker Plot Data Extractor",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📊 Whisker Plot Data Extractor")
    st.markdown("*Extract numerical data from box and whisker plot images using AI + Computer Vision*")


def sidebar_controls():
    """Create sidebar controls for configuration."""
    st.sidebar.header("⚙️ Configuration")
    
    # Get auto-detected API key
    auto_api_key = get_api_key()
    
    # API configuration
    st.sidebar.subheader("🤖 LLM Settings")
    
    # Auto-enable if API key is detected
    default_use_api = bool(auto_api_key)
    use_real_api = st.sidebar.checkbox("Use Real Claude API", value=default_use_api, 
                                      help="Enable to use actual Claude API (requires API key)")
    
    api_key = None
    if use_real_api:
        # Show where the API key came from if auto-detected
        if auto_api_key:
            api_source = "environment variable" if os.getenv('ANTHROPIC_API_KEY') else "command line"
            st.sidebar.info(f"ℹ️ API key auto-detected from {api_source}")
            
        # Allow override of auto-detected key
        api_key = st.sidebar.text_input(
            "Claude API Key", 
            value=auto_api_key or "",
            type="password",
            help="Your Anthropic API key for Claude. Auto-detected if set in environment."
        )
        
        # Validate API key format
        if api_key and not api_key.startswith('sk-ant-'):
            st.sidebar.warning("⚠️ API key should start with 'sk-ant-'")
    
    # Show instructions if no API key
    if not use_real_api or not api_key:
        st.sidebar.info("💡 **To enable Claude API:**\n"
                       "1. Set environment variable: `export ANTHROPIC_API_KEY=sk-ant-...`\n"
                       "2. Or pass via command line: `streamlit run app.py -- --api-key sk-ant-...`\n"
                       "3. Or enter manually above")
    
    # CV settings
    st.sidebar.subheader("🔍 Computer Vision Settings")
    debug_mode = st.sidebar.checkbox("Debug Mode", value=True,
                                    help="Save intermediate processing images")
    
    # Validation settings
    st.sidebar.subheader("✅ Validation Settings")
    tolerance = st.sidebar.slider("Tolerance (%)", min_value=5, max_value=30, value=15,
                                 help="Maximum acceptable percentage difference between LLM and CV results")
    
    return {
        'use_real_api': use_real_api,
        'api_key': api_key,
        'debug_mode': debug_mode,
        'tolerance': tolerance
    }


def file_upload_section():
    """Handle file upload and display."""
    st.header("📁 Upload Chart Image")
    
    uploaded_file = st.file_uploader(
        "Choose a box and whisker plot image",
        type=['png', 'jpg', 'jpeg'],
        help="Upload an image of a box plot with percentile markers"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(image, caption="Uploaded Chart", use_container_width=True)
        
        with col2:
            st.write("**Image Info:**")
            st.write(f"Size: {image.size[0]} x {image.size[1]} pixels")
            st.write(f"Format: {image.format}")
            st.write(f"Mode: {image.mode}")
        
        return uploaded_file, image
    
    return None, None


def process_image(uploaded_file, image, config):
    """Process the uploaded image through the full pipeline."""
    if uploaded_file is None:
        return None
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
        image.save(tmp_file.name)
        temp_path = tmp_file.name
    
    try:
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: LLM Analysis
        status_text.text("🤖 Analyzing chart structure with LLM...")
        progress_bar.progress(25)
        
        # Step 1: LLM Analysis (optional)
        llm_analysis = None
        if config['use_real_api'] and config['api_key']:
            llm_analyzer = LLMAnalyzer(api_key=config['api_key'])
            try:
                llm_analysis = llm_analyzer.analyze_chart(temp_path)
                st.success("✅ Claude API analysis completed!")
            except Exception as e:
                st.warning(f"⚠️ Claude API analysis failed: {str(e)[:100]}... Proceeding with CV-only analysis.")
                llm_analysis = None
        else:
            st.info("ℹ️ Running CV-only analysis. Enable Claude API for enhanced accuracy and validation.")
        
        # Step 2: CV Processing  
        status_text.text("🔍 Detecting markers with Computer Vision...")
        progress_bar.progress(50)
        
        cv_processor = CVProcessor(debug_mode=config['debug_mode'])
        cv_results = cv_processor.process_image(temp_path, llm_analysis)
        cv_values = cv_processor.convert_to_values(
            cv_results.detected_markers, cv_results.chart_region, cv_results.scale_info
        )
        
        # Step 3: Validation (only if LLM analysis is available)
        validation_summary = None
        validator = None
        if llm_analysis is not None:
            status_text.text("✅ Validating results...")
            progress_bar.progress(75)
            
            validator = ResultValidator(tolerance_percent=config['tolerance'])
            validation_summary = validator.validate_results(llm_analysis, cv_results, cv_values)
        else:
            progress_bar.progress(75)
            st.info("ℹ️ Validation skipped - requires Claude API for comparison.")
        
        progress_bar.progress(100)
        status_text.text("🎉 Processing complete!")
        
        return {
            'llm_analysis': llm_analysis,
            'cv_results': cv_results,
            'cv_values': cv_values,
            'validation_summary': validation_summary,
            'validator': validator,
            'cv_processor': cv_processor
        }
    
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def display_results(results):
    """Display processing results in organized tabs."""
    if results is None:
        return
    
    llm_analysis = results.get('llm_analysis')
    cv_values = results['cv_values']
    validation_summary = results.get('validation_summary')
    validator = results.get('validator')
    
    # Create tabs based on available data
    tabs = ["📊 Final Results", "🔍 CV Detection", "🖼️ Debug Images"]
    
    if llm_analysis is not None:
        tabs.insert(1, "🤖 LLM Analysis")
        
    if validation_summary is not None:
        tabs.insert(-1, "✅ Validation")
    
    # Create tabs dynamically
    tab_objects = st.tabs(tabs)
    
    # Display results in each tab
    tab_idx = 0
    
    # Final Results tab (always first)
    with tab_objects[tab_idx]:
        display_final_results(results)
    tab_idx += 1
    
    # LLM Analysis tab (if available)
    if llm_analysis is not None:
        with tab_objects[tab_idx]:
            display_llm_results(llm_analysis)
        tab_idx += 1
    
    # CV Detection tab (always present)
    with tab_objects[tab_idx]:
        display_cv_results(results)
    tab_idx += 1
    
    # Validation tab (if available)
    if validation_summary is not None:
        with tab_objects[tab_idx]:
            display_validation_results(validation_summary, validator)
        tab_idx += 1
    
    # Debug Images tab (always last)
    with tab_objects[tab_idx]:
        display_debug_images(results)


def display_final_results(results):
    """Display the final consolidated results."""
    st.header("🎯 Final Extracted Data")
    
    validation_summary = results.get('validation_summary')
    validator = results.get('validator')
    cv_values = results['cv_values']
    
    # Get best estimates (from validation if available, otherwise raw CV values)
    if validation_summary and validator:
        best_estimates = validator.get_best_estimates(validation_summary)
    else:
        # Use CV values directly when no validation is available
        best_estimates = cv_values
    
    if not best_estimates:
        st.error("No data could be extracted from the chart.")
        return
    
    # Create results DataFrame
    df_data = []
    for category in sorted(best_estimates.keys()):
        percentiles = best_estimates[category]
        row = {'Category': category}
        for percentile in ['10th', '25th', 'mean', '75th', '90th']:
            row[percentile] = percentiles.get(percentile, np.nan)
        df_data.append(row)
    
    df = pd.DataFrame(df_data)
    
    # Display table
    st.subheader("📋 Extracted Values")
    st.dataframe(df, use_container_width=True)
    
    # Download buttons
    col1, col2 = st.columns(2)
    
    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name="whisker_plot_data.csv",
            mime="text/csv"
        )
    
    with col2:
        # Create Excel file in memory
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Extracted_Data')
        excel_data = excel_buffer.getvalue()
        
        st.download_button(
            label="📥 Download as Excel",
            data=excel_data,
            file_name="whisker_plot_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    
    # Confidence indicator
    if validation_summary:
        confidence = validation_summary.overall_confidence
        if confidence >= 0.8:
            st.success(f"🟢 High confidence results ({confidence:.1%})")
        elif confidence >= 0.6:
            st.warning(f"🟡 Moderate confidence results ({confidence:.1%}) - consider manual verification")
        else:
            st.error(f"🔴 Low confidence results ({confidence:.1%}) - manual review recommended")
    else:
        st.info("ℹ️ Computer Vision results only. Enable Claude API for confidence validation.")


def display_llm_results(llm_analysis: ChartAnalysis):
    """Display LLM analysis results."""
    st.header("🤖 LLM Analysis Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Chart Information")
        st.write(f"**Title:** {llm_analysis.chart_title}")
        st.write(f"**Y-axis Range:** {llm_analysis.y_axis_min} - {llm_analysis.y_axis_max}")
        st.write(f"**Categories:** {', '.join(llm_analysis.categories)}")
        st.write(f"**Confidence:** {llm_analysis.confidence:.1%}")
    
    with col2:
        st.subheader("📊 Estimated Values")
        
        # Convert to DataFrame for nice display
        df_data = []
        for category in llm_analysis.categories:
            percentiles = llm_analysis.percentiles[category]
            row = {'Category': category}
            for percentile, value in percentiles.items():
                row[percentile] = value
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)


def display_cv_results(results):
    """Display computer vision results."""
    st.header("🔍 Computer Vision Results")
    
    cv_results = results['cv_results']
    cv_values = results['cv_values']
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📐 Chart Detection")
        region = cv_results.chart_region
        st.write(f"**Chart Region:** ({region.left}, {region.top}) to ({region.right}, {region.bottom})")
        st.write(f"**Chart Size:** {region.width} x {region.height} pixels")
        
        scale = cv_results.scale_info
        st.write(f"**Scale:** {scale['pixels_per_unit']:.2f} pixels per unit")
        st.write(f"**Y-offset:** {scale['y_offset']:.1f}")
        st.write(f"**Scale Method:** {scale.get('scale_method', 'Unknown')}")
    
    with col2:
        st.subheader("🎯 Marker Detection")
        total_markers = sum(len(markers) for markers in cv_results.detected_markers.values())
        st.write(f"**Total Markers Found:** {total_markers}")
        
        for category, markers in cv_results.detected_markers.items():
            st.write(f"**{category}:** {len(markers)} markers")
    
    # Converted values
    if cv_values:
        st.subheader("📊 Extracted Values")
        df_data = []
        for category, percentiles in cv_values.items():
            row = {'Category': category}
            for percentile, value in percentiles.items():
                row[percentile] = value
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)


def display_validation_results(validation_summary: ValidationSummary, validator: ResultValidator):
    """Display validation results."""
    st.header("✅ Validation Results")
    
    # Overall summary
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Success Rate", 
                 f"{validation_summary.valid_comparisons}/{validation_summary.total_comparisons}",
                 f"{validation_summary.valid_comparisons/max(validation_summary.total_comparisons, 1)*100:.1f}%")
    
    with col2:
        st.metric("Average Error", f"{validation_summary.average_error:.1f}")
    
    with col3:
        st.metric("Overall Confidence", f"{validation_summary.overall_confidence:.1%}")
    
    # Detailed comparison
    if validation_summary.detailed_results:
        st.subheader("📊 Detailed Comparison")
        
        comparison_data = []
        for result in validation_summary.detailed_results:
            comparison_data.append({
                'Category': result.category,
                'Percentile': result.percentile,
                'LLM': result.llm_value,
                'CV': result.cv_value,
                'Difference': result.difference,
                'Error %': result.relative_error,
                'Valid': '✅' if result.is_valid else '❌',
                'Confidence': f"{result.confidence_score:.2f}"
            })
        
        df = pd.DataFrame(comparison_data)
        st.dataframe(df, use_container_width=True)
    
    # Issues
    if validation_summary.missing_cv_markers or validation_summary.missing_llm_estimates:
        st.subheader("⚠️ Issues Detected")
        
        if validation_summary.missing_cv_markers:
            st.warning(f"Missing CV markers: {len(validation_summary.missing_cv_markers)}")
            for category, percentile in validation_summary.missing_cv_markers:
                st.write(f"• {category} - {percentile}")
        
        if validation_summary.missing_llm_estimates:
            st.warning(f"Missing LLM estimates: {len(validation_summary.missing_llm_estimates)}")
            for category, percentile in validation_summary.missing_llm_estimates:
                st.write(f"• {category} - {percentile}")
    
    # Full validation report
    with st.expander("📋 Full Validation Report"):
        report = validator.generate_report(validation_summary)
        st.code(report, language=None)


def display_debug_images(results):
    """Display debug images from CV processing."""
    st.header("🖼️ Debug Images")
    
    cv_processor = results['cv_processor']
    debug_images = cv_processor.debug_images
    
    if not debug_images:
        st.info("No debug images available. Enable debug mode in the sidebar.")
        return
    
    # Display images in grid
    cols = st.columns(2)
    
    for i, (name, image) in enumerate(debug_images.items()):
        with cols[i % 2]:
            st.subheader(name.replace('_', ' ').title())
            
            # Convert OpenCV image to PIL for Streamlit
            if len(image.shape) == 3:
                # Color image
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
            else:
                # Grayscale image
                pil_image = Image.fromarray(image)
            
            st.image(pil_image, use_container_width=True, caption=f"{name}.png")


def main():
    """Main Streamlit application."""
    setup_page()
    
    # Sidebar configuration
    config = sidebar_controls()
    
    # File upload
    uploaded_file, image = file_upload_section()
    
    # Process image if uploaded
    if uploaded_file is not None:
        st.header("🔄 Processing Pipeline")
        
        with st.container():
            results = process_image(uploaded_file, image, config)
            
            if results:
                st.success("✅ Processing completed successfully!")
                
                # Display results
                display_results(results)
            else:
                st.error("❌ Failed to process image. Please try again.")
    
    else:
        # Instructions
        st.info("👆 Please upload a box and whisker plot image to get started.")
        
        st.header("📋 How It Works")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("1. 🤖 LLM Analysis")
            st.write("Claude analyzes the chart structure and provides rough estimates of percentile values.")
        
        with col2:
            st.subheader("2. 🔍 Computer Vision")
            st.write("OpenCV detects precise marker locations and converts pixel coordinates to actual values.")
        
        with col3:
            st.subheader("3. ✅ Validation")
            st.write("Cross-validate results and provide confidence scores for the extracted data.")
        
        st.header("📊 Supported Chart Types")
        st.write("This tool works best with:")
        st.write("• Box and whisker plots with clear percentile markers")
        st.write("• Charts with distinct colors for different percentiles (10th, 25th, mean, 75th, 90th)")
        st.write("• Clean white backgrounds with good contrast")
        st.write("• Standard chart layouts with axis labels")


if __name__ == "__main__":
    main()