"""
Result validator for cross-checking LLM estimates against CV measurements.
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
import numpy as np
from src.llm_analyzer import ChartAnalysis
from src.cv_processor import CVResults


@dataclass
class ValidationResult:
    """Results of validation comparison between LLM and CV."""
    category: str
    percentile: str
    llm_value: float
    cv_value: float
    difference: float
    relative_error: float
    is_valid: bool
    confidence_score: float


@dataclass
class ValidationSummary:
    """Overall validation summary."""
    total_comparisons: int
    valid_comparisons: int
    average_error: float
    max_error: float
    overall_confidence: float
    detailed_results: List[ValidationResult]
    missing_cv_markers: List[Tuple[str, str]]  # (category, percentile) pairs
    missing_llm_estimates: List[Tuple[str, str]]


class ResultValidator:
    """Validates and cross-checks LLM estimates against CV measurements."""
    
    def __init__(self, tolerance_percent: float = 15.0, min_confidence: float = 0.6):
        """
        Initialize validator with tolerance parameters.
        
        Args:
            tolerance_percent: Maximum acceptable percentage difference
            min_confidence: Minimum confidence threshold for validation
        """
        self.tolerance_percent = tolerance_percent
        self.min_confidence = min_confidence
    
    def validate_results(self, llm_analysis: ChartAnalysis, 
                        cv_results: CVResults, cv_values: Dict[str, Dict[str, float]]) -> ValidationSummary:
        """
        Compare LLM estimates with CV measurements and validate results.
        
        Args:
            llm_analysis: Results from LLM analyzer
            cv_results: Results from CV processor  
            cv_values: Converted CV measurements
            
        Returns:
            ValidationSummary with detailed comparison results
        """
        detailed_results = []
        missing_cv = []
        missing_llm = []
        
        # Compare each category and percentile
        all_categories = set(llm_analysis.categories + list(cv_values.keys()))
        
        for category in all_categories:
            llm_percentiles = llm_analysis.percentiles.get(category, {})
            cv_percentiles = cv_values.get(category, {})
            
            # Check all possible percentiles
            all_percentiles = set(llm_percentiles.keys()) | set(cv_percentiles.keys())
            
            for percentile in all_percentiles:
                llm_value = llm_percentiles.get(percentile)
                cv_value = cv_percentiles.get(percentile)
                
                if llm_value is None:
                    missing_llm.append((category, percentile))
                elif cv_value is None:
                    missing_cv.append((category, percentile))
                else:
                    # Compare values
                    validation_result = self._compare_values(
                        category, percentile, llm_value, cv_value
                    )
                    detailed_results.append(validation_result)
        
        # Calculate summary statistics
        valid_results = [r for r in detailed_results if r.is_valid]
        errors = [r.difference for r in detailed_results]
        
        summary = ValidationSummary(
            total_comparisons=len(detailed_results),
            valid_comparisons=len(valid_results),
            average_error=np.mean(errors) if errors else 0.0,
            max_error=max(errors, default=0.0),
            overall_confidence=self._calculate_overall_confidence(detailed_results),
            detailed_results=detailed_results,
            missing_cv_markers=missing_cv,
            missing_llm_estimates=missing_llm
        )
        
        return summary
    
    def _compare_values(self, category: str, percentile: str, 
                       llm_value: float, cv_value: float) -> ValidationResult:
        """Compare individual LLM and CV values."""
        difference = abs(llm_value - cv_value)
        
        # Calculate relative error (avoid division by zero)
        if llm_value != 0:
            relative_error = (difference / abs(llm_value)) * 100
        else:
            relative_error = 100.0 if cv_value != 0 else 0.0
        
        # Determine if comparison is valid
        is_valid = relative_error <= self.tolerance_percent
        
        # Calculate confidence score based on agreement
        if relative_error == 0:
            confidence_score = 1.0
        elif relative_error <= self.tolerance_percent:
            confidence_score = max(0.6, 1.0 - (relative_error / self.tolerance_percent) * 0.4)
        else:
            confidence_score = max(0.1, 0.6 - (relative_error - self.tolerance_percent) / 100)
        
        return ValidationResult(
            category=category,
            percentile=percentile,
            llm_value=llm_value,
            cv_value=cv_value,
            difference=difference,
            relative_error=relative_error,
            is_valid=is_valid,
            confidence_score=confidence_score
        )
    
    def _calculate_overall_confidence(self, results: List[ValidationResult]) -> float:
        """Calculate overall confidence score from individual results."""
        if not results:
            return 0.0
        
        # Weight by individual confidence scores
        confidence_scores = [r.confidence_score for r in results]
        return np.mean(confidence_scores)
    
    def generate_report(self, summary: ValidationSummary) -> str:
        """Generate a human-readable validation report."""
        report = []
        report.append("=" * 60)
        report.append("VALIDATION REPORT")
        report.append("=" * 60)
        
        # Overall summary
        report.append(f"\nOVERALL SUMMARY:")
        report.append(f"  Total comparisons: {summary.total_comparisons}")
        report.append(f"  Valid comparisons: {summary.valid_comparisons}")
        if summary.total_comparisons > 0:
            success_rate = (summary.valid_comparisons / summary.total_comparisons) * 100
            report.append(f"  Success rate: {success_rate:.1f}%")
        report.append(f"  Average error: {summary.average_error:.2f}")
        report.append(f"  Maximum error: {summary.max_error:.2f}")
        report.append(f"  Overall confidence: {summary.overall_confidence:.2f}")
        
        # Detailed results
        if summary.detailed_results:
            report.append(f"\nDETAILED COMPARISONS:")
            report.append(f"{'Category':<8} {'Metric':<6} {'LLM':<8} {'CV':<8} {'Diff':<8} {'Error%':<8} {'Valid':<6}")
            report.append("-" * 60)
            
            for result in summary.detailed_results:
                status = "✓" if result.is_valid else "✗"
                report.append(f"{result.category:<8} {result.percentile:<6} "
                            f"{result.llm_value:<8.1f} {result.cv_value:<8.1f} "
                            f"{result.difference:<8.1f} {result.relative_error:<8.1f} {status:<6}")
        
        # Missing data
        if summary.missing_cv_markers:
            report.append(f"\nMISSING CV MARKERS:")
            for category, percentile in summary.missing_cv_markers:
                report.append(f"  {category} - {percentile}")
        
        if summary.missing_llm_estimates:
            report.append(f"\nMISSING LLM ESTIMATES:")
            for category, percentile in summary.missing_llm_estimates:
                report.append(f"  {category} - {percentile}")
        
        # Recommendations
        report.append(f"\nRECOMMENDATIONS:")
        if summary.overall_confidence >= 0.8:
            report.append("  ✓ Results look good! High confidence in extracted data.")
        elif summary.overall_confidence >= 0.6:
            report.append("  ⚠ Moderate confidence. Consider manual verification.")
        else:
            report.append("  ✗ Low confidence. Manual review required.")
            
        if len(summary.missing_cv_markers) > 2:
            report.append("  • Many CV markers missing - check image quality or adjust detection parameters")
            
        if summary.max_error > 20:
            report.append("  • Large discrepancies detected - verify scale calibration")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def get_best_estimates(self, summary: ValidationSummary) -> Dict[str, Dict[str, float]]:
        """
        Get the best estimate for each value, preferring CV when confidence is high,
        LLM when CV is missing, and averaging when both are uncertain.
        """
        best_estimates = {}
        
        # Group results by category
        by_category = {}
        for result in summary.detailed_results:
            if result.category not in by_category:
                by_category[result.category] = {}
            by_category[result.category][result.percentile] = result
        
        # For each category, determine best estimates
        for category, results in by_category.items():
            category_estimates = {}
            
            for percentile, result in results.items():
                if result.confidence_score >= 0.8:
                    # High confidence: prefer CV
                    category_estimates[percentile] = result.cv_value
                elif result.confidence_score >= 0.6:
                    # Medium confidence: average LLM and CV
                    category_estimates[percentile] = (result.llm_value + result.cv_value) / 2
                else:
                    # Low confidence: prefer LLM (more robust to variations)
                    category_estimates[percentile] = result.llm_value
            
            best_estimates[category] = category_estimates
        
        return best_estimates


def main():
    """Manual test CLI for validator."""
    from src.llm_analyzer import LLMAnalyzer
    from src.cv_processor import CVProcessor
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python validator.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    print(f"Validating results for: {image_path}")
    print("=" * 50)
    
    try:
        # Get LLM analysis
        llm_analyzer = LLMAnalyzer()
        llm_analysis = llm_analyzer.mock_analyze_chart(image_path)
        
        # Get CV analysis
        cv_processor = CVProcessor(debug_mode=False)
        cv_results = cv_processor.process_image(image_path, llm_analysis)
        cv_values = cv_processor.convert_to_values(
            cv_results.detected_markers, cv_results.chart_region, cv_results.scale_info
        )
        
        # Validate
        validator = ResultValidator(tolerance_percent=15.0)
        summary = validator.validate_results(llm_analysis, cv_results, cv_values)
        
        # Print report
        print(validator.generate_report(summary))
        
        # Show best estimates
        best_estimates = validator.get_best_estimates(summary)
        print(f"\nBEST ESTIMATES:")
        for category, percentiles in best_estimates.items():
            print(f"  {category}:")
            for percentile, value in percentiles.items():
                print(f"    {percentile}: {value:.1f}")
        
    except Exception as e:
        print(f"Error during validation: {e}")


if __name__ == "__main__":
    main()