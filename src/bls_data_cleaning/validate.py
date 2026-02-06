"""
Validate module for BLS JOLTS data quality checks.

This module provides comprehensive data validation including schema validation,
data integrity checks, business rule validation, and quality scoring.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pydantic import BaseModel, Field
import warnings


logger = logging.getLogger(__name__)


class ValidationRule(BaseModel):
    """Definition of a single validation rule."""
    
    name: str
    description: str
    severity: str = "error"  # error, warning, info
    category: str = "data_quality"  # schema, data_quality, business_logic
    enabled: bool = True


class ValidationConfig(BaseModel):
    """Configuration for data validation."""
    
    # Schema validation rules
    required_columns: List[str] = [
        "series_id", "date", "value", "data_type"
    ]
    
    # Data type expectations
    column_types: Dict[str, str] = Field(default_factory=lambda: {
        "series_id": "string",
        "date": "datetime64",
        "year": "int64",
        "month": "int64", 
        "value": "float64",
        "data_type": "string"
    })
    
    # Value range validations
    value_ranges: Dict[str, Dict[str, float]] = Field(default_factory=lambda: {
        "year": {"min": 1990, "max": 2030},
        "month": {"min": 1, "max": 13},  # 13 for annual data
        "value": {"min": 0, "max": 50000}  # JOLTS values in thousands
    })
    
    # Business rules for JOLTS data
    business_rules: List[ValidationRule] = Field(default_factory=lambda: [
        ValidationRule(
            name="series_id_format",
            description="Series ID should follow BLS JOLTS format (JT*)",
            category="business_logic"
        ),
        ValidationRule(
            name="temporal_consistency",
            description="Date components should be consistent with date column",
            category="data_quality"
        ),
        ValidationRule(
            name="value_reasonableness",
            description="Values should be within reasonable ranges for labor market data",
            category="business_logic"
        ),
        ValidationRule(
            name="time_series_continuity",
            description="Time series should have reasonable continuity",
            category="data_quality"
        )
    ])
    
    # Quality thresholds
    quality_thresholds: Dict[str, float] = Field(default_factory=lambda: {
        "completeness_min": 0.95,  # 95% data completeness
        "validity_min": 0.99,      # 99% valid values
        "uniqueness_min": 0.999,   # 99.9% unique primary keys
        "consistency_min": 0.95    # 95% internal consistency
    })


class ValidationResult(BaseModel):
    """Result of a validation check."""
    
    rule_name: str
    passed: bool
    severity: str
    message: str
    details: Optional[Dict[str, Any]] = None
    affected_rows: int = 0
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class DataValidator:
    """Comprehensive data validator for BLS JOLTS data."""
    
    def __init__(self, config: Optional[ValidationConfig] = None):
        self.config = config or ValidationConfig()
        self.validation_results: List[ValidationResult] = []
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def validate_dataset(
        self, 
        df: pd.DataFrame, 
        dataset_name: str = "dataset"
    ) -> Dict[str, Any]:
        """
        Run comprehensive validation on a dataset.
        
        Args:
            df: DataFrame to validate
            dataset_name: Name for logging/reporting
            
        Returns:
            Validation report with results and scores
        """
        if df.empty:
            logger.warning(f"Dataset {dataset_name} is empty")
            return self._create_empty_report(dataset_name)
        
        logger.info(f"Starting validation of {dataset_name}: {len(df):,} rows, {len(df.columns)} columns")
        
        # Clear previous results
        self.validation_results = []
        
        # Run validation categories
        schema_results = self._validate_schema(df)
        quality_results = self._validate_data_quality(df)
        business_results = self._validate_business_rules(df)
        
        # Calculate overall scores
        quality_score = self._calculate_quality_score(df)
        
        # Generate report
        report = {
            "dataset_name": dataset_name,
            "validation_timestamp": datetime.now().isoformat(),
            "dataset_info": {
                "total_rows": len(df),
                "total_columns": len(df.columns),
                "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024),
                "date_range": self._get_date_range(df)
            },
            "validation_results": {
                "schema": schema_results,
                "data_quality": quality_results, 
                "business_rules": business_results
            },
            "quality_scores": quality_score,
            "overall_status": self._determine_overall_status(),
            "recommendations": self._generate_recommendations()
        }
        
        # Log summary
        self._log_validation_summary(report)
        
        return report
    
    def _validate_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate dataset schema."""
        schema_results = {
            "tests_run": 0,
            "tests_passed": 0,
            "issues": []
        }
        
        # Check required columns
        missing_columns = set(self.config.required_columns) - set(df.columns)
        schema_results["tests_run"] += 1
        
        if missing_columns:
            result = ValidationResult(
                rule_name="required_columns",
                passed=False,
                severity="error",
                message=f"Missing required columns: {list(missing_columns)}",
                details={"missing_columns": list(missing_columns)}
            )
            schema_results["issues"].append(result.model_dump())
        else:
            schema_results["tests_passed"] += 1
        
        # Check column data types
        for column, expected_type in self.config.column_types.items():
            if column in df.columns:
                schema_results["tests_run"] += 1
                actual_type = str(df[column].dtype)
                
                type_valid = self._check_type_compatibility(actual_type, expected_type)
                
                if not type_valid:
                    result = ValidationResult(
                        rule_name="column_types",
                        passed=False,
                        severity="warning",
                        message=f"Column '{column}' has type '{actual_type}', expected '{expected_type}'",
                        details={"column": column, "actual_type": actual_type, "expected_type": expected_type}
                    )
                    schema_results["issues"].append(result.model_dump())
                else:
                    schema_results["tests_passed"] += 1
        
        # Check for unexpected columns (info only)
        expected_columns = set(self.config.column_types.keys())
        unexpected_columns = set(df.columns) - expected_columns
        
        if unexpected_columns:
            result = ValidationResult(
                rule_name="unexpected_columns",
                passed=True,
                severity="info",
                message=f"Found {len(unexpected_columns)} additional columns",
                details={"unexpected_columns": list(unexpected_columns)}
            )
            schema_results["issues"].append(result.model_dump())
        
        return schema_results
    
    def _validate_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate data quality aspects."""
        quality_results = {
            "tests_run": 0,
            "tests_passed": 0,
            "issues": []
        }
        
        # Completeness checks
        for column in df.columns:
            quality_results["tests_run"] += 1
            null_count = df[column].isnull().sum()
            completeness = 1 - (null_count / len(df))
            
            if column in self.config.required_columns and completeness < self.config.quality_thresholds["completeness_min"]:
                result = ValidationResult(
                    rule_name="data_completeness",
                    passed=False,
                    severity="error",
                    message=f"Column '{column}' has low completeness: {completeness:.1%}",
                    details={"column": column, "completeness": completeness, "null_count": null_count},
                    affected_rows=null_count
                )
                quality_results["issues"].append(result.model_dump())
            else:
                quality_results["tests_passed"] += 1
        
        # Value range checks
        for column, ranges in self.config.value_ranges.items():
            if column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
                quality_results["tests_run"] += 1
                
                valid_values = df[column].dropna()
                if len(valid_values) > 0:
                    min_val, max_val = valid_values.min(), valid_values.max()
                    
                    out_of_range = 0
                    if "min" in ranges:
                        out_of_range += (valid_values < ranges["min"]).sum()
                    if "max" in ranges:
                        out_of_range += (valid_values > ranges["max"]).sum()
                    
                    if out_of_range > 0:
                        result = ValidationResult(
                            rule_name="value_ranges",
                            passed=False,
                            severity="warning",
                            message=f"Column '{column}' has {out_of_range} values outside expected range",
                            details={
                                "column": column,
                                "expected_range": ranges,
                                "actual_range": {"min": float(min_val), "max": float(max_val)},
                                "out_of_range_count": out_of_range
                            },
                            affected_rows=out_of_range
                        )
                        quality_results["issues"].append(result.model_dump())
                    else:
                        quality_results["tests_passed"] += 1
        
        # Duplicate checks
        if len(df) > 1:
            quality_results["tests_run"] += 1
            
            # Check for exact duplicates
            duplicate_rows = df.duplicated().sum()
            
            # Check for primary key duplicates
            pk_columns = ["series_id", "date"]
            pk_duplicates = 0
            if all(col in df.columns for col in pk_columns):
                pk_duplicates = df.duplicated(subset=pk_columns).sum()
            
            if duplicate_rows > 0 or pk_duplicates > 0:
                result = ValidationResult(
                    rule_name="duplicates",
                    passed=False,
                    severity="error",
                    message=f"Found duplicates: {duplicate_rows} exact, {pk_duplicates} primary key",
                    details={"exact_duplicates": duplicate_rows, "primary_key_duplicates": pk_duplicates},
                    affected_rows=max(duplicate_rows, pk_duplicates)
                )
                quality_results["issues"].append(result.model_dump())
            else:
                quality_results["tests_passed"] += 1
        
        # Outlier detection for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for column in numeric_columns:
            if column != "year":  # Skip year column
                quality_results["tests_run"] += 1
                outliers = self._detect_outliers(df[column])
                
                if outliers > len(df) * 0.05:  # More than 5% outliers
                    result = ValidationResult(
                        rule_name="outliers",
                        passed=False,
                        severity="info",
                        message=f"Column '{column}' has {outliers} potential outliers",
                        details={"column": column, "outlier_count": outliers},
                        affected_rows=outliers
                    )
                    quality_results["issues"].append(result.model_dump())
                else:
                    quality_results["tests_passed"] += 1
        
        return quality_results
    
    def _validate_business_rules(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate business-specific rules for JOLTS data."""
        business_results = {
            "tests_run": 0,
            "tests_passed": 0,
            "issues": []
        }
        
        # Series ID format validation
        if "series_id" in df.columns:
            business_results["tests_run"] += 1
            
            # JOLTS series IDs should start with "JT"
            valid_series_pattern = df["series_id"].astype(str).str.match(r"^JT[S]?[0-9A-Z]{15,20}$", na=False)
            invalid_series = (~valid_series_pattern).sum()
            
            if invalid_series > 0:
                result = ValidationResult(
                    rule_name="series_id_format",
                    passed=False,
                    severity="warning",
                    message=f"{invalid_series} series IDs don't match JOLTS format",
                    details={"invalid_count": invalid_series},
                    affected_rows=invalid_series
                )
                business_results["issues"].append(result.model_dump())
            else:
                business_results["tests_passed"] += 1
        
        # Temporal consistency
        if all(col in df.columns for col in ["date", "year", "month"]):
            business_results["tests_run"] += 1
            
            # Check if year/month match the date column
            date_year = df["date"].dt.year
            date_month = df["date"].dt.month
            
            year_mismatch = (df["year"] != date_year).sum()
            month_mismatch = (df["month"] != date_month).sum()
            
            if year_mismatch > 0 or month_mismatch > 0:
                result = ValidationResult(
                    rule_name="temporal_consistency",
                    passed=False,
                    severity="error",
                    message=f"Date inconsistencies: {year_mismatch} year, {month_mismatch} month mismatches",
                    details={"year_mismatches": year_mismatch, "month_mismatches": month_mismatch},
                    affected_rows=max(year_mismatch, month_mismatch)
                )
                business_results["issues"].append(result.model_dump())
            else:
                business_results["tests_passed"] += 1
        
        # Value reasonableness for JOLTS data
        if "value" in df.columns and "data_type" in df.columns:
            business_results["tests_run"] += 1
            
            unreasonable_values = 0
            
            # Check for negative values (unusual in JOLTS)
            negative_values = (df["value"] < 0).sum()
            
            # Check for extremely large values (likely errors)
            extremely_large = (df["value"] > 100000).sum()  # >100M jobs unlikely
            
            # Check for zero values in job openings (suspicious)
            if "job_openings" in df["data_type"].str.lower().values:
                job_openings_df = df[df["data_type"].str.lower().str.contains("job", na=False)]
                zero_job_openings = (job_openings_df["value"] == 0).sum()
                unreasonable_values += zero_job_openings
            
            unreasonable_values += negative_values + extremely_large
            
            if unreasonable_values > 0:
                result = ValidationResult(
                    rule_name="value_reasonableness",
                    passed=False,
                    severity="warning",
                    message=f"Found {unreasonable_values} potentially unreasonable values",
                    details={
                        "negative_values": negative_values,
                        "extremely_large_values": extremely_large,
                        "total_unreasonable": unreasonable_values
                    },
                    affected_rows=unreasonable_values
                )
                business_results["issues"].append(result.model_dump())
            else:
                business_results["tests_passed"] += 1
        
        # Time series continuity
        if "series_id" in df.columns and "date" in df.columns:
            business_results["tests_run"] += 1
            
            discontinuous_series = 0
            
            for series_id in df["series_id"].unique()[:10]:  # Check first 10 series
                series_data = df[df["series_id"] == series_id].sort_values("date")
                if len(series_data) > 1:
                    # Check for large gaps in the time series
                    date_diffs = series_data["date"].diff().dt.days
                    large_gaps = (date_diffs > 60).sum()  # Gaps > 2 months
                    if large_gaps > 0:
                        discontinuous_series += 1
            
            if discontinuous_series > 0:
                result = ValidationResult(
                    rule_name="time_series_continuity",
                    passed=False,
                    severity="info",
                    message=f"{discontinuous_series} series have temporal discontinuities",
                    details={"discontinuous_series_count": discontinuous_series},
                    affected_rows=discontinuous_series
                )
                business_results["issues"].append(result.model_dump())
            else:
                business_results["tests_passed"] += 1
        
        return business_results
    
    def _calculate_quality_score(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate overall quality scores."""
        scores = {}
        
        # Completeness score
        total_cells = len(df) * len(df.columns)
        null_cells = df.isnull().sum().sum()
        scores["completeness"] = 1 - (null_cells / total_cells) if total_cells > 0 else 0
        
        # Validity score (based on validation results)
        total_tests = sum(len(cat["issues"]) + cat["tests_passed"] for cat in [
            result for result in [
                getattr(self, "_validate_schema")(df),
                getattr(self, "_validate_data_quality")(df),
                getattr(self, "_validate_business_rules")(df)
            ]
        ])
        
        passed_tests = sum(cat["tests_passed"] for cat in [
            getattr(self, "_validate_schema")(df),
            getattr(self, "_validate_data_quality")(df),
            getattr(self, "_validate_business_rules")(df)
        ])
        
        scores["validity"] = passed_tests / total_tests if total_tests > 0 else 0
        
        # Uniqueness score
        if "series_id" in df.columns and "date" in df.columns:
            expected_unique = len(df)
            actual_unique = len(df.drop_duplicates(subset=["series_id", "date"]))
            scores["uniqueness"] = actual_unique / expected_unique
        else:
            scores["uniqueness"] = 1.0
        
        # Consistency score (average of other scores)
        scores["consistency"] = np.mean(list(scores.values()))
        
        # Overall score (weighted average)
        weights = {"completeness": 0.3, "validity": 0.4, "uniqueness": 0.2, "consistency": 0.1}
        scores["overall"] = sum(scores[metric] * weights[metric] for metric in weights)
        
        return scores
    
    def _check_type_compatibility(self, actual_type: str, expected_type: str) -> bool:
        """Check if actual data type is compatible with expected type."""
        type_mappings = {
            "string": ["object", "string"],
            "datetime64": ["datetime64", "datetime64[ns]"],
            "int64": ["int64", "Int64", "int32", "int16"],
            "float64": ["float64", "float32", "Float64"]
        }
        
        compatible_types = type_mappings.get(expected_type, [expected_type])
        return any(comp_type in actual_type for comp_type in compatible_types)
    
    def _detect_outliers(self, series: pd.Series) -> int:
        """Detect outliers using IQR method."""
        if len(series.dropna()) < 4:
            return 0
        
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((series < lower_bound) | (series > upper_bound)).sum()
        return outliers
    
    def _get_date_range(self, df: pd.DataFrame) -> Optional[Dict[str, str]]:
        """Get date range information from dataset."""
        if "date" not in df.columns:
            return None
        
        date_col = pd.to_datetime(df["date"], errors="coerce")
        valid_dates = date_col.dropna()
        
        if len(valid_dates) == 0:
            return None
        
        return {
            "start_date": valid_dates.min().isoformat(),
            "end_date": valid_dates.max().isoformat(),
            "total_months": len(valid_dates.dt.to_period("M").unique())
        }
    
    def _determine_overall_status(self) -> str:
        """Determine overall validation status."""
        error_count = sum(1 for result in self.validation_results if result.severity == "error")
        warning_count = sum(1 for result in self.validation_results if result.severity == "warning")
        
        if error_count > 0:
            return "FAILED"
        elif warning_count > 3:
            return "WARNING"
        else:
            return "PASSED"
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on validation results."""
        recommendations = []
        
        # Analyze validation results to generate specific recommendations
        error_issues = [r for r in self.validation_results if r.severity == "error"]
        warning_issues = [r for r in self.validation_results if r.severity == "warning"]
        
        if any("missing_columns" in r.rule_name for r in error_issues):
            recommendations.append("Add missing required columns to meet schema requirements")
        
        if any("duplicates" in r.rule_name for r in error_issues):
            recommendations.append("Remove duplicate records to ensure data uniqueness")
        
        if any("completeness" in r.rule_name for r in error_issues):
            recommendations.append("Investigate and address high levels of missing data")
        
        if any("value_ranges" in r.rule_name for r in warning_issues):
            recommendations.append("Review values outside expected ranges for potential data quality issues")
        
        if any("series_id_format" in r.rule_name for r in warning_issues):
            recommendations.append("Verify series ID formats match BLS JOLTS standards")
        
        if not recommendations:
            recommendations.append("Data quality looks good - no major issues identified")
        
        return recommendations
    
    def _create_empty_report(self, dataset_name: str) -> Dict[str, Any]:
        """Create report for empty dataset."""
        return {
            "dataset_name": dataset_name,
            "validation_timestamp": datetime.now().isoformat(),
            "dataset_info": {"total_rows": 0, "total_columns": 0},
            "validation_results": {"schema": {}, "data_quality": {}, "business_rules": {}},
            "quality_scores": {"overall": 0.0},
            "overall_status": "EMPTY",
            "recommendations": ["Dataset is empty - no validation possible"]
        }
    
    def _log_validation_summary(self, report: Dict[str, Any]):
        """Log validation summary."""
        status = report["overall_status"]
        scores = report["quality_scores"]
        
        logger.info(f"Validation completed: {status}")
        logger.info(f"Quality scores - Overall: {scores.get('overall', 0):.2%}")
        
        if status == "FAILED":
            logger.error("Validation failed - see report for details")
        elif status == "WARNING":
            logger.warning("Validation passed with warnings")
        else:
            logger.info("Validation passed successfully")
    
    def export_validation_report(
        self, 
        report: Dict[str, Any], 
        output_path: Union[str, Path]
    ):
        """Export validation report to file."""
        output_path = Path(output_path)
        
        # Export as JSON
        with open(output_path.with_suffix(".json"), 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Export as readable text
        with open(output_path.with_suffix(".txt"), 'w') as f:
            f.write(f"Validation Report: {report['dataset_name']}\\n")
            f.write(f"Timestamp: {report['validation_timestamp']}\\n")
            f.write(f"Status: {report['overall_status']}\\n")
            f.write(f"Overall Quality Score: {report['quality_scores'].get('overall', 0):.2%}\\n\\n")
            
            f.write("Recommendations:\\n")
            for i, rec in enumerate(report['recommendations'], 1):
                f.write(f"{i}. {rec}\\n")
        
        logger.info(f"Validation report exported to {output_path}")


def validate_jolts_data(
    df: pd.DataFrame,
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[ValidationConfig] = None
) -> Dict[str, Any]:
    """
    Convenience function to validate JOLTS data.
    
    Args:
        df: DataFrame to validate
        output_dir: Directory to save validation report
        config: Validation configuration
        
    Returns:
        Validation report
    """
    validator = DataValidator(config)
    report = validator.validate_dataset(df, "JOLTS_Dataset")
    
    if output_dir:
        output_path = Path(output_dir) / "validation_report"
        validator.export_validation_report(report, output_path)
    
    return report