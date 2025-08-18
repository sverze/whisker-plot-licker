# 📊 Whisker Plot Data Extractor

An AI-powered tool that automatically extracts numerical data from box and whisker plot images using a hybrid approach combining Large Language Models (LLM) and Computer Vision (CV).

## 🚀 Features

- **Hybrid LLM + CV Processing**: Combines Claude AI for chart understanding with OpenCV for precise measurements
- **Interactive Web Interface**: Streamlit-powered demo with real-time processing
- **Robust Validation**: Cross-validates LLM estimates against CV measurements
- **Multiple Export Formats**: Download results as CSV or Excel
- **Debug Visualization**: Shows intermediate processing steps and detected markers
- **Comprehensive Testing**: Unit tests, integration tests, and manual testing tools

## 🏗️ Architecture

1. **LLM Analyzer** (`src/llm_analyzer.py`): Uses Claude API to understand chart structure and provide initial estimates
2. **CV Processor** (`src/cv_processor.py`): Uses OpenCV to detect precise marker locations and convert to values
3. **Validator** (`src/validator.py`): Cross-validates results and provides confidence scores
4. **Streamlit Demo** (`app.py`): Interactive web interface for end-to-end processing

## 📋 Supported Chart Types

Works best with:
- Box and whisker plots with clear percentile markers (10th, 25th, mean, 75th, 90th)
- Charts with distinct colors for different percentiles
- Clean white backgrounds with good contrast
- Standard chart layouts with readable axis labels

## 🛠️ Installation

### Recommended: UV (Fast & Modern)

1. **Install UV**:
```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

2. **Clone and setup**:
```bash
git clone <repository-url>
cd whisker-plot-licker
uv sync  # Creates venv and installs all dependencies
```

### Alternative: Traditional Setup

1. **Clone the repository**:
```bash
git clone <repository-url>
cd whisker-plot-licker
```

2. **Set up Python virtual environment**:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## 🚦 Quick Start

### 1. Run the Streamlit Demo

**UV Method (Recommended)**
```bash
# Set your API key in environment (most secure)
export ANTHROPIC_API_KEY=sk-ant-your-key-here
uv run streamlit run app.py

# Or pass API key via command line
uv run python run_app.py --api-key sk-ant-your-key-here

# Or use different port/host
uv run python run_app.py --port 8502 --host 0.0.0.0
```

**Traditional Method**
```bash
# Basic startup (enter API key in UI)
python run_app.py

# With environment variable
export ANTHROPIC_API_KEY=sk-ant-your-key-here
streamlit run app.py

# With command line argument
streamlit run app.py -- --api-key sk-ant-your-key-here
```

Then open your browser to the URL shown (typically `http://localhost:8501`) and upload a chart image.

### 2. Manual Testing

**UV Method**
```bash
# Test LLM analyzer
uv run python test_llm_manual.py sample_data/your_chart.png

# Test CV processor  
uv run python test_cv_manual.py sample_data/your_chart.png

# Test full integration
uv run python test_integration.py sample_data/your_chart.png
```

**Traditional Method**
```bash
# Test LLM analyzer
python test_llm_manual.py sample_data/your_chart.png

# Test CV processor  
python test_cv_manual.py sample_data/your_chart.png

# Test full integration
python test_integration.py sample_data/your_chart.png
```

### 3. Run Unit Tests

**UV Method**
```bash
uv run python run_tests.py
```

**Traditional Method**
```bash
python run_tests.py
```

## 🔧 Configuration

### API Key Setup

**Method 1: Environment Variable (Recommended)**
```bash
# Linux/macOS
export ANTHROPIC_API_KEY=sk-ant-your-key-here

# Windows
set ANTHROPIC_API_KEY=sk-ant-your-key-here
```

**Method 2: Command Line**
```bash
python run_app.py --api-key sk-ant-your-key-here
# or
streamlit run app.py -- --api-key sk-ant-your-key-here
```

**Method 3: Manual Entry**
- Run the app without an API key
- Enable "Use Real Claude API" in the sidebar
- Enter your API key in the text field

**Get an API Key:**
1. Visit [Anthropic Console](https://console.anthropic.com/)
2. Create an account or sign in
3. Generate a new API key
4. API keys start with `sk-ant-`

### Computer Vision Settings
- **Debug Mode**: Saves intermediate processing images for analysis
- **Tolerance**: Adjusts acceptable difference between LLM and CV results (5-30%)

## 📁 Project Structure

```
whisker-plot-licker/
├── src/
│   ├── llm_analyzer.py     # LLM-based chart analysis
│   ├── cv_processor.py     # Computer vision processing
│   ├── validator.py        # Result validation
│   └── __init__.py
├── tests/
│   ├── test_llm_analyzer.py
│   ├── test_cv_processor.py
│   ├── test_validator.py
│   └── __init__.py
├── sample_data/            # Sample chart images
├── app.py                  # Streamlit demo app
├── run_app.py              # Convenient startup script
├── test_llm_manual.py      # Manual LLM testing
├── test_cv_manual.py       # Manual CV testing  
├── test_integration.py     # End-to-end integration test
├── run_tests.py           # Test runner
├── pyproject.toml         # Modern Python package config (UV)
├── uv.lock               # Dependency lock file (UV)  
├── requirements.txt       # Python dependencies (fallback)
├── CLAUDE.md             # Claude Code guidance
└── README.md
```

## 🧪 Testing

### Automated Tests

**UV Method**
```bash
# Run all unit tests
uv run python run_tests.py

# Run specific test module
uv run pytest tests/test_llm_analyzer.py -v
```

**Traditional Method**
```bash
# Run all unit tests
python run_tests.py

# Run specific test module
pytest tests/test_llm_analyzer.py -v
```

### Manual Testing

**UV Method**
```bash
# Test with your own image
uv run python test_integration.py path/to/your/chart.png

# Test with synthetic image (if no real image available)
uv run python test_integration.py
```

**Traditional Method**
```bash
# Test with your own image
python test_integration.py path/to/your/chart.png

# Test with synthetic image (if no real image available)
python test_integration.py
```

### Integration Test
The integration test creates a synthetic box plot if no image is provided and runs the full pipeline end-to-end.

## 📊 Output Format

The tool extracts data in the following format:

| Category | 10th | 25th | Mean | 75th | 90th  |
|----------|------|------|------|------|-------|
| 2024     | 52.1 | 65.3 | 85.7 | 108.2 | 158.9 |
| 2025     | 57.4 | 72.1 | 88.5 | 112.3 | 182.1 |

## 🔍 How It Works

1. **LLM Analysis**: Claude analyzes the chart image to understand:
   - Chart structure and boundaries
   - Y-axis scale and range
   - Category labels
   - Rough percentile value estimates

2. **Computer Vision**: OpenCV performs:
   - Precise marker detection by color and shape
   - Pixel coordinate extraction
   - Scale calibration using LLM-provided axis information
   - Coordinate-to-value conversion

3. **Validation**: Cross-validates results:
   - Compares LLM estimates with CV measurements
   - Flags discrepancies beyond tolerance threshold
   - Provides confidence scores for each measurement
   - Generates best estimates combining both approaches

## ⚙️ Advanced Usage

### Programmatic API
```python
from src.llm_analyzer import LLMAnalyzer
from src.cv_processor import CVProcessor
from src.validator import ResultValidator

# Initialize components
llm_analyzer = LLMAnalyzer(api_key="your_api_key")
cv_processor = CVProcessor(debug_mode=True)
validator = ResultValidator(tolerance_percent=15.0)

# Process image
llm_analysis = llm_analyzer.analyze_chart("chart.png")
cv_results = cv_processor.process_image("chart.png", llm_analysis)
cv_values = cv_processor.convert_to_values(
    cv_results.detected_markers, 
    cv_results.chart_region, 
    cv_results.scale_info
)

# Validate and get best estimates
validation_summary = validator.validate_results(llm_analysis, cv_results, cv_values)
best_estimates = validator.get_best_estimates(validation_summary)
```

### Batch Processing
```python
import os
import pandas as pd

results = []
for image_file in os.listdir("chart_images/"):
    if image_file.endswith(('.png', '.jpg', '.jpeg')):
        # Process each image...
        # Append results to list
        
# Combine all results
df = pd.DataFrame(results)
df.to_csv("extracted_data.csv", index=False)
```

### Startup Options

The `run_app.py` script provides convenient startup options:

**UV Method**
```bash
# Basic usage
uv run python run_app.py

# With API key
uv run python run_app.py --api-key sk-ant-your-key-here

# Custom port and host
uv run python run_app.py --port 8502 --host 0.0.0.0

# Help
uv run python run_app.py --help
```

**Traditional Method**
```bash
# Basic usage
python run_app.py

# With API key
python run_app.py --api-key sk-ant-your-key-here

# Custom port and host
python run_app.py --port 8502 --host 0.0.0.0

# Help
python run_app.py --help
```

**Environment Variables:**
- `ANTHROPIC_API_KEY`: Your Claude API key (automatically detected)

## 🐛 Troubleshooting

### Common Issues

**No markers detected**:
- Check image quality and contrast
- Verify marker colors match expected values
- Adjust color detection ranges in `cv_processor.py`

**Poor LLM analysis**:
- Ensure chart has clear axis labels
- Check if chart format matches expected structure
- Try with a real Claude API key for better results

**Scale calibration errors**:
- Verify Y-axis labels are readable
- Check if chart boundaries are detected correctly
- Review debug images in output directory

### Debug Mode
Enable debug mode to save intermediate processing images:
- `original.png`: Original input image
- `edges.png`: Edge detection results
- `chart_region.png`: Detected chart boundaries
- `detected_markers.png`: Found markers with labels

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch  
3. Set up development environment: `uv sync --dev`
4. Add tests for new functionality
5. Ensure all tests pass: `uv run python run_tests.py`
6. Run linting: `uv run ruff check .`
7. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Anthropic Claude](https://www.anthropic.com/) for LLM analysis capabilities
- [OpenCV](https://opencv.org/) for computer vision processing
- [Streamlit](https://streamlit.io/) for the web interface