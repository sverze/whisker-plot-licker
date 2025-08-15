"""
Tests for result validator module.
"""

import pytest
from src.validator import ResultValidator, ValidationResult, ValidationSummary
from src.llm_analyzer import ChartAnalysis


class TestResultValidator:
    
    def create_mock_llm_analysis(self):
        """Create mock LLM analysis for testing."""
        return ChartAnalysis(
            y_axis_min=40.0,
            y_axis_max=200.0,
            categories=["2024", "2025"],
            percentiles={
                "2024": {"10th": 50.0, "25th": 65.0, "mean": 85.0, "75th": 110.0, "90th": 160.0},
                "2025": {"10th": 55.0, "25th": 70.0, "mean": 90.0, "75th": 110.0, "90th": 180.0}
            },
            chart_title="Test Chart",
            confidence=0.8
        )
    
    def create_mock_cv_values(self):
        """Create mock CV values for testing."""
        return {
            "2024": {"10th": 52.0, "25th": 63.0, "mean": 87.0, "75th": 108.0, "90th": 158.0},
            "2025": {"10th": 57.0, "25th": 72.0, "mean": 88.0, "75th": 112.0}  # Missing 90th
        }
    
    def test_validator_initialization(self):
        """Test validator initialization with parameters."""
        validator = ResultValidator(tolerance_percent=20.0, min_confidence=0.7)
        
        assert validator.tolerance_percent == 20.0
        assert validator.min_confidence == 0.7
    
    def test_compare_values_exact_match(self):
        """Test comparison of identical values."""
        validator = ResultValidator()
        
        result = validator._compare_values("2024", "mean", 85.0, 85.0)
        
        assert isinstance(result, ValidationResult)
        assert result.category == "2024"
        assert result.percentile == "mean"
        assert result.llm_value == 85.0
        assert result.cv_value == 85.0
        assert result.difference == 0.0
        assert result.relative_error == 0.0
        assert result.is_valid is True
        assert result.confidence_score == 1.0
    
    def test_compare_values_within_tolerance(self):
        """Test comparison of values within tolerance."""
        validator = ResultValidator(tolerance_percent=15.0)
        
        result = validator._compare_values("2024", "mean", 100.0, 110.0)  # 10% difference
        
        assert result.difference == 10.0
        assert result.relative_error == 10.0
        assert result.is_valid is True
        assert result.confidence_score > 0.6
    
    def test_compare_values_outside_tolerance(self):
        """Test comparison of values outside tolerance."""
        validator = ResultValidator(tolerance_percent=10.0)
        
        result = validator._compare_values("2024", "mean", 100.0, 125.0)  # 25% difference
        
        assert result.difference == 25.0
        assert result.relative_error == 25.0
        assert result.is_valid is False
        assert result.confidence_score < 0.6
    
    def test_compare_values_zero_handling(self):
        """Test handling of zero values in comparison."""
        validator = ResultValidator()
        
        # LLM value is zero
        result1 = validator._compare_values("2024", "test", 0.0, 10.0)
        assert result1.relative_error == 100.0
        
        # Both values are zero
        result2 = validator._compare_values("2024", "test", 0.0, 0.0)
        assert result2.relative_error == 0.0
    
    def test_validate_results_complete(self):
        """Test validation with complete data from both sources."""
        validator = ResultValidator()
        llm_analysis = self.create_mock_llm_analysis()
        cv_values = {
            "2024": {"10th": 52.0, "25th": 63.0, "mean": 87.0, "75th": 108.0, "90th": 158.0},
            "2025": {"10th": 57.0, "25th": 72.0, "mean": 88.0, "75th": 112.0, "90th": 182.0}
        }
        
        summary = validator.validate_results(llm_analysis, None, cv_values)
        
        assert isinstance(summary, ValidationSummary)
        assert summary.total_comparisons == 10  # 5 percentiles × 2 categories
        assert len(summary.missing_cv_markers) == 0
        assert len(summary.missing_llm_estimates) == 0
        assert summary.overall_confidence > 0
    
    def test_validate_results_missing_cv_data(self):
        """Test validation with missing CV data."""
        validator = ResultValidator()
        llm_analysis = self.create_mock_llm_analysis()
        cv_values = self.create_mock_cv_values()  # Missing some values
        
        summary = validator.validate_results(llm_analysis, None, cv_values)
        
        assert len(summary.missing_cv_markers) == 1  # Missing 90th percentile for 2025
        assert ("2025", "90th") in summary.missing_cv_markers
    
    def test_validate_results_missing_llm_data(self):
        """Test validation with missing LLM data."""
        validator = ResultValidator()
        llm_analysis = self.create_mock_llm_analysis()
        # Remove some LLM data
        del llm_analysis.percentiles["2024"]["90th"]
        
        cv_values = self.create_mock_cv_values()
        
        summary = validator.validate_results(llm_analysis, None, cv_values)
        
        assert len(summary.missing_llm_estimates) >= 1
    
    def test_calculate_overall_confidence(self):
        """Test overall confidence calculation."""
        validator = ResultValidator()
        
        results = [
            ValidationResult("2024", "mean", 100, 102, 2, 2.0, True, 0.9),
            ValidationResult("2024", "75th", 110, 108, 2, 1.8, True, 0.9),
            ValidationResult("2025", "mean", 90, 100, 10, 11.1, True, 0.7)
        ]
        
        confidence = validator._calculate_overall_confidence(results)
        assert 0.7 <= confidence <= 0.9
    
    def test_calculate_overall_confidence_empty(self):
        """Test confidence calculation with empty results."""
        validator = ResultValidator()
        confidence = validator._calculate_overall_confidence([])
        assert confidence == 0.0
    
    def test_generate_report(self):
        """Test report generation."""
        validator = ResultValidator()
        
        # Create a simple summary
        detailed_results = [
            ValidationResult("2024", "mean", 85.0, 87.0, 2.0, 2.4, True, 0.9)
        ]
        
        summary = ValidationSummary(
            total_comparisons=1,
            valid_comparisons=1,
            average_error=2.0,
            max_error=2.0,
            overall_confidence=0.9,
            detailed_results=detailed_results,
            missing_cv_markers=[],
            missing_llm_estimates=[]
        )
        
        report = validator.generate_report(summary)
        
        assert "VALIDATION REPORT" in report
        assert "Total comparisons: 1" in report
        assert "Valid comparisons: 1" in report
        assert "Success rate: 100.0%" in report
    
    def test_get_best_estimates_high_confidence(self):
        """Test best estimate selection with high confidence."""
        validator = ResultValidator()
        
        detailed_results = [
            ValidationResult("2024", "mean", 85.0, 87.0, 2.0, 2.4, True, 0.9),  # High confidence -> CV
            ValidationResult("2024", "75th", 110.0, 108.0, 2.0, 1.8, True, 0.7),  # Medium -> average
            ValidationResult("2024", "90th", 160.0, 140.0, 20.0, 12.5, False, 0.3)  # Low -> LLM
        ]
        
        summary = ValidationSummary(
            total_comparisons=3, valid_comparisons=2, average_error=8.0, max_error=20.0,
            overall_confidence=0.7, detailed_results=detailed_results,
            missing_cv_markers=[], missing_llm_estimates=[]
        )
        
        best_estimates = validator.get_best_estimates(summary)
        
        assert best_estimates["2024"]["mean"] == 87.0  # CV value (high confidence)
        assert best_estimates["2024"]["75th"] == 109.0  # Average (medium confidence)
        assert best_estimates["2024"]["90th"] == 160.0  # LLM value (low confidence)
    
    def test_validation_result_dataclass(self):
        """Test ValidationResult dataclass."""
        result = ValidationResult(
            category="2024", percentile="mean", llm_value=85.0, cv_value=87.0,
            difference=2.0, relative_error=2.4, is_valid=True, confidence_score=0.9
        )
        
        assert result.category == "2024"
        assert result.percentile == "mean"
        assert result.is_valid is True
        assert result.confidence_score == 0.9
    
    def test_validation_summary_dataclass(self):
        """Test ValidationSummary dataclass."""
        summary = ValidationSummary(
            total_comparisons=5, valid_comparisons=4, average_error=3.2, max_error=8.5,
            overall_confidence=0.8, detailed_results=[], missing_cv_markers=[], missing_llm_estimates=[]
        )
        
        assert summary.total_comparisons == 5
        assert summary.valid_comparisons == 4
        assert summary.overall_confidence == 0.8