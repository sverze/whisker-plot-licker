#!/usr/bin/env python3
"""
Test runner for the Whisker Plot Data Extractor.
"""

import subprocess
import sys
import os


def run_tests():
    """Run all tests with pytest."""
    print("🧪 Running all tests...")
    print("=" * 50)
    
    try:
        # Run pytest with verbose output
        result = subprocess.run([
            sys.executable, "-m", "pytest", 
            "tests/", 
            "-v", 
            "--tb=short",
            "--color=yes"
        ], check=True, capture_output=False)
        
        print("\n✅ All tests passed!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Tests failed with exit code {e.returncode}")
        return False
    except FileNotFoundError:
        print("❌ pytest not found. Please install with: pip install pytest")
        return False


def run_manual_tests():
    """Instructions for running manual tests."""
    print("\n🔧 Manual Testing Instructions:")
    print("=" * 50)
    print("1. Test LLM Analyzer:")
    print("   python test_llm_manual.py <image_path>")
    print()
    print("2. Test CV Processor:")
    print("   python test_cv_manual.py <image_path>")
    print()
    print("3. Test Validator:")
    print("   python src/validator.py <image_path>")
    print()
    print("4. Run Streamlit Demo:")
    print("   streamlit run app.py")
    print()
    print("Example with sample image:")
    print("   python test_llm_manual.py sample_data/chart.png")


def check_dependencies():
    """Check if required packages are installed."""
    print("📦 Checking dependencies...")
    
    required_packages = [
        'opencv-python', 'pillow', 'numpy', 'requests', 
        'pytest', 'streamlit', 'pandas', 'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_').split('.')[0])
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies available!")
    return True


def main():
    """Main test runner."""
    print("🚀 Whisker Plot Data Extractor - Test Suite")
    print("=" * 60)
    
    # Check dependencies first
    if not check_dependencies():
        print("\n❌ Please install missing dependencies before running tests.")
        return 1
    
    # Run unit tests
    if not run_tests():
        return 1
    
    # Show manual testing instructions
    run_manual_tests()
    
    print("\n🎉 Test suite completed successfully!")
    return 0


if __name__ == "__main__":
    exit(main())