# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Whisker Plot Data Extractor - An AI-powered tool that automatically extracts numerical data from box and whisker plot images using a hybrid LLM + Computer Vision approach.

## Development Environment

- Python virtual environment in `.venv/`
- Activate with: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows)
- Install dependencies: `pip install -r requirements.txt`

## Key Commands

### Running the Application
- **Streamlit Demo**: `streamlit run app.py`
- **Manual Tests**: 
  - `python test_llm_manual.py <image_path>`
  - `python test_cv_manual.py <image_path>` 
  - `python test_integration.py <image_path>`

### Testing
- **All Tests**: `python run_tests.py`
- **Unit Tests**: `pytest tests/ -v`
- **Integration Test**: `python test_integration.py`

### Development Tools
- **Lint**: Use `ruff check .` or `flake8 .` if configured
- **Format**: Use `black .` if configured
- **Type Check**: Use `mypy .` if configured

## Architecture

### Core Modules (`src/`)
1. **`llm_analyzer.py`**: Claude API integration for chart structure analysis
2. **`cv_processor.py`**: OpenCV-based marker detection and measurement
3. **`validator.py`**: Cross-validation and confidence scoring
4. **`app.py`**: Streamlit web interface

### Processing Pipeline
1. **LLM Analysis**: Understand chart structure, extract axis info, get rough estimates
2. **Computer Vision**: Detect precise marker locations, convert to values
3. **Validation**: Cross-check results, provide confidence scores
4. **Output**: Best estimates combining both approaches

## Testing Strategy

- **Unit Tests** (`tests/`): Test individual modules with mocks
- **Manual Tests**: CLI tools for testing components individually
- **Integration Test**: End-to-end pipeline testing with synthetic charts
- **Debug Mode**: Saves intermediate images for visual verification

## Key Configuration

- **API Keys**: Claude API key for real LLM analysis (optional, has mock fallback)
- **CV Parameters**: Color ranges for marker detection in `cv_processor.py`
- **Validation**: Tolerance percentages in `validator.py`

## Common Development Tasks

### Adding New Chart Types
1. Update color detection ranges in `cv_processor.py`
2. Modify LLM prompt in `llm_analyzer.py`
3. Add test cases with new chart formats
4. Update validation logic if needed

### Improving Marker Detection
1. Adjust HSV color ranges in `_detect_percentile_markers()`
2. Test with debug images in `debug_output/`
3. Run `python test_cv_manual.py` to verify changes

### Enhancing LLM Analysis
1. Update prompt in `_create_analysis_prompt()`
2. Test with mock and real API
3. Update `ChartAnalysis` dataclass if response format changes

## Troubleshooting

- **No markers detected**: Check debug images, adjust color ranges
- **Poor scale calibration**: Verify LLM axis detection, check chart boundaries
- **API errors**: Verify API key, check rate limits, use mock fallback
- **Import errors**: Ensure virtual environment is activated and dependencies installed