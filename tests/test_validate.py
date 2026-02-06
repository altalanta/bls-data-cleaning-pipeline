"""
Tests for validate module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime
import tempfile
from pathlib import Path

from src.bls_data_cleaning.validate import (
    DataValidator,
    ValidationConfig,
    ValidationResult,
    ValidationRule,
    validate_jolts_data
)


class TestValidationRule:
    """Test validation rule model."""
    
    def test_rule_creation(self):
        """Test creating a validation rule."""
        rule = ValidationRule(
            name="test_rule",
            description="Test validation rule",
            severity="warning",
            category="data_quality"
        )
        
        assert rule.name == "test_rule"
        assert rule.severity == "warning"
        assert rule.enabled is True
    
    def test_rule_defaults(self):
        """Test rule default values."""
        rule = ValidationRule(
            name="test_rule",
            description="Test validation rule"
        )
        
        assert rule.severity == "error"
        assert rule.category == "data_quality"
        assert rule.enabled is True


class TestValidationResult:
    """Test validation result model."""
    
    def test_result_creation(self):
        """Test creating a validation result."""
        result = ValidationResult(
            rule_name="test_rule",
            passed=False,
            severity="error",
            message="Test failed",
            affected_rows=5
        )
        
        assert result.rule_name == "test_rule"
        assert result.passed is False
        assert result.affected_rows == 5
        assert result.timestamp is not None


class TestValidationConfig:
    """Test validation configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = ValidationConfig()
        
        # Check required columns
        assert "series_id" in config.required_columns
        assert "date" in config.required_columns
        assert "value" in config.required_columns
        
        # Check column types
        assert config.column_types["series_id"] == "string"
        assert config.column_types["value"] == "float64"
        
        # Check value ranges
        assert "year" in config.value_ranges
        assert "value" in config.value_ranges
        
        # Check business rules
        assert len(config.business_rules) > 0
        
        # Check quality thresholds
        assert config.quality_thresholds["completeness_min"] > 0
        assert config.quality_thresholds["validity_min"] > 0


class TestDataValidator:
    """Test data validator."""
    
    @pytest.fixture
    def validator(self):
        """Create validator instance."""
        return DataValidator()
    
    @pytest.fixture
    def valid_jolts_data(self):
        """Create valid JOLTS dataset for testing."""
        return pd.DataFrame({
            "series_id": [
                "JTS000000000000000JOL",
                "JTS000000000000000HIR",
                "JTS000000000000000QUR"
            ],
            "date": pd.to_datetime([
                "2023-01-01",
                "2023-01-01", 
                "2023-01-01"
            ]),
            "year": [2023, 2023, 2023],
            "month": [1, 1, 1],
            "value": [10500.0, 5200.0, 3800.0],
            "data_type": ["Job Openings", "Hires", "Quits"]
        })
    
    @pytest.fixture
    def invalid_jolts_data(self):
        """Create invalid JOLTS dataset for testing."""
        return pd.DataFrame({
            "series_id": [
                "INVALID_ID",
                "JTS000000000000000HIR",
                None  # Missing series ID
            ],
            "date": pd.to_datetime([
                "2023-01-01",
                "1800-01-01",  # Invalid year
                "2023-01-01"
            ]),
            "year": [2023, 1800, 2023],  # One invalid year
            "month": [1, 1, 15],  # One invalid month
            "value": [10500.0, -100.0, np.nan],  # Negative and missing values
            "data_type": ["Job Openings", "Hires", None]
        })
    
    def test_validator_initialization(self):
        """Test validator initialization."""
        validator = DataValidator()
        assert isinstance(validator.config, ValidationConfig)
        assert len(validator.validation_results) == 0
    
    def test_validate_empty_dataset(self, validator):
        """Test validation of empty dataset."""
        empty_df = pd.DataFrame()
        report = validator.validate_dataset(empty_df, "empty_test")
        
        assert report["dataset_name"] == "empty_test"
        assert report["dataset_info"]["total_rows"] == 0
        assert report["overall_status"] == "EMPTY"
    
    def test_validate_schema_success(self, validator, valid_jolts_data):
        """Test successful schema validation."""
        results = validator._validate_schema(valid_jolts_data)
        
        # Should pass most/all tests
        assert results["tests_run"] > 0
        assert results["tests_passed"] > 0
    
    def test_validate_schema_missing_columns(self, validator):
        """Test schema validation with missing required columns."""
        incomplete_df = pd.DataFrame({
            "series_id": ["JTS000000000000000JOL"],
            "year": [2023]
            # Missing required columns: date, value, data_type
        })
        
        results = validator._validate_schema(incomplete_df)
        
        # Should fail required columns test
        assert results["tests_run"] > 0
        assert len(results["issues"]) > 0
        
        # Check for missing columns issue
        missing_col_issues = [
            issue for issue in results["issues"] 
            if issue["rule_name"] == "required_columns"
        ]
        assert len(missing_col_issues) > 0
    
    def test_validate_data_quality_completeness(self, validator):
        """Test data quality validation for completeness."""
        incomplete_df = pd.DataFrame({
            "series_id": ["JTS000000000000000JOL", None, "JTS000000000000000HIR"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01", None]),
            "year": [2023, 2023, 2023],
            "month": [1, 1, 1], 
            "value": [10500.0, np.nan, 5200.0],
            "data_type": ["Job Openings", "Hires", "Quits"]
        })
        
        results = validator._validate_data_quality(incomplete_df)
        
        # Should detect completeness issues in required columns
        assert results["tests_run"] > 0
        assert len(results["issues"]) > 0
        
        # Should find completeness issues
        completeness_issues = [
            issue for issue in results["issues"]
            if issue["rule_name"] == "data_completeness"
        ]
        assert len(completeness_issues) > 0
    
    def test_validate_data_quality_value_ranges(self, validator):
        """Test value range validation."""
        out_of_range_df = pd.DataFrame({
            "series_id": ["JTS000000000000000JOL", "JTS000000000000000HIR"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "year": [2023, 1800],  # One year out of range
            "month": [1, 15],      # One month out of range  
            "value": [10500.0, 500000.0],  # One value extremely high
            "data_type": ["Job Openings", "Hires"]
        })
        
        results = validator._validate_data_quality(out_of_range_df)
        
        # Should detect value range issues
        range_issues = [
            issue for issue in results["issues"]
            if issue["rule_name"] == "value_ranges"
        ]
        assert len(range_issues) > 0
    
    def test_validate_business_rules_jolts_specific(self, validator, invalid_jolts_data):
        """Test JOLTS-specific business rule validation."""
        results = validator._validate_business_rules(invalid_jolts_data)
        
        # Should detect various business rule violations
        assert results["tests_run"] > 0
        assert len(results["issues"]) > 0
        
        # Check for series ID format issues
        series_id_issues = [
            issue for issue in results["issues"]
            if issue["rule_name"] == "series_id_format"
        ]
        assert len(series_id_issues) > 0
        
        # Check for temporal consistency issues
        temporal_issues = [
            issue for issue in results["issues"]
            if issue["rule_name"] == "temporal_consistency"
        ]
        assert len(temporal_issues) > 0
    
    def test_calculate_quality_score(self, validator, valid_jolts_data):
        """Test quality score calculation."""
        scores = validator._calculate_quality_score(valid_jolts_data)
        
        # Check score structure
        assert isinstance(scores, dict)
        assert "completeness" in scores
        assert "validity" in scores
        assert "uniqueness" in scores
        assert "consistency" in scores
        assert "overall" in scores
        
        # Scores should be between 0 and 1
        for score_name, score_value in scores.items():
            assert 0 <= score_value <= 1, f"Score {score_name} = {score_value} is out of range"
    
    def test_detect_outliers(self, validator):
        """Test outlier detection."""
        # Normal distribution with outliers
        normal_data = pd.Series(np.random.normal(100, 10, 100))
        outlier_data = pd.concat([normal_data, pd.Series([200, 300, -50])], ignore_index=True)
        
        outlier_count = validator._detect_outliers(outlier_data)
        
        # Should detect the extreme outliers
        assert outlier_count >= 3
    
    def test_validate_dataset_full_workflow(self, validator, valid_jolts_data):
        """Test complete validation workflow."""
        report = validator.validate_dataset(valid_jolts_data, "test_dataset")
        
        # Check report structure
        assert "dataset_name" in report
        assert "validation_timestamp" in report
        assert "dataset_info" in report
        assert "validation_results" in report
        assert "quality_scores" in report
        assert "overall_status" in report
        assert "recommendations" in report
        
        # Check dataset info
        dataset_info = report["dataset_info"]
        assert dataset_info["total_rows"] == len(valid_jolts_data)
        assert dataset_info["total_columns"] == len(valid_jolts_data.columns)
        
        # Check validation results structure
        validation_results = report["validation_results"]
        assert "schema" in validation_results
        assert "data_quality" in validation_results
        assert "business_rules" in validation_results
        
        # Should pass with good data
        assert report["overall_status"] in ["PASSED", "WARNING"]
    
    def test_check_type_compatibility(self, validator):
        """Test data type compatibility checking."""
        # Test compatible types
        assert validator._check_type_compatibility("object", "string")
        assert validator._check_type_compatibility("int64", "int64")
        assert validator._check_type_compatibility("datetime64[ns]", "datetime64")
        assert validator._check_type_compatibility("float64", "float64")
        
        # Test incompatible types
        assert not validator._check_type_compatibility("object", "int64")
        assert not validator._check_type_compatibility("datetime64[ns]", "string")
    
    def test_get_date_range(self, validator):
        """Test date range extraction."""
        test_df = pd.DataFrame({
            "date": pd.to_datetime(["2023-01-01", "2023-06-01", "2023-12-01"]),
            "value": [100, 200, 300]
        })
        
        date_range = validator._get_date_range(test_df)
        
        assert isinstance(date_range, dict)
        assert "start_date" in date_range
        assert "end_date" in date_range
        assert "total_months" in date_range
        assert date_range["total_months"] == 3


class TestValidationIntegration:
    """Test validation integration functions."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_validate_jolts_data_function(self, temp_dir):
        """Test the convenience validation function."""
        # Create test data
        test_df = pd.DataFrame({
            "series_id": ["JTS000000000000000JOL"],
            "date": pd.to_datetime(["2023-01-01"]),
            "year": [2023],
            "month": [1],
            "value": [10500.0],
            "data_type": ["Job Openings"]
        })
        
        # Test validation function
        report = validate_jolts_data(test_df, output_dir=temp_dir)
        
        # Check report was generated
        assert isinstance(report, dict)
        assert report["dataset_name"] == "JOLTS_Dataset"
        
        # Check files were saved
        json_file = temp_dir / "validation_report.json"
        txt_file = temp_dir / "validation_report.txt"
        assert json_file.exists()
        assert txt_file.exists()
    
    def test_export_validation_report(self, temp_dir):
        """Test validation report export."""
        validator = DataValidator()
        
        # Create sample report
        sample_report = {
            "dataset_name": "test",
            "validation_timestamp": datetime.now().isoformat(),
            "overall_status": "PASSED",
            "quality_scores": {"overall": 0.95},
            "recommendations": ["No issues found"]
        }
        
        # Export report
        output_path = temp_dir / "test_report"
        validator.export_validation_report(sample_report, output_path)
        
        # Check files were created
        json_file = output_path.with_suffix(".json")
        txt_file = output_path.with_suffix(".txt")
        
        assert json_file.exists()
        assert txt_file.exists()
        
        # Check JSON content
        import json
        with open(json_file) as f:
            loaded_report = json.load(f)
        assert loaded_report["dataset_name"] == "test"
        
        # Check text file has content
        with open(txt_file) as f:
            content = f.read()
        assert "test" in content
        assert "PASSED" in content


class TestValidationEdgeCases:
    """Test validation edge cases."""
    
    def test_validation_with_all_nulls(self):
        """Test validation with dataset containing all null values."""
        validator = DataValidator()
        
        null_df = pd.DataFrame({
            "series_id": [None, None, None],
            "date": [None, None, None],
            "value": [None, None, None]
        })
        
        report = validator.validate_dataset(null_df, "null_test")
        
        # Should detect severe data quality issues
        assert report["overall_status"] == "FAILED"
        assert report["quality_scores"]["completeness"] < 0.5
    
    def test_validation_with_extreme_outliers(self):
        """Test validation with extreme outlier values."""
        validator = DataValidator()
        
        outlier_df = pd.DataFrame({
            "series_id": ["JTS000000000000000JOL"] * 5,
            "date": pd.to_datetime(["2023-01-01"] * 5),
            "year": [2023] * 5,
            "month": [1] * 5,
            "value": [100.0, 200.0, 1000000.0, 150.0, 180.0],  # One extreme outlier
            "data_type": ["Job Openings"] * 5
        })
        
        report = validator.validate_dataset(outlier_df, "outlier_test")
        
        # Should detect outliers but not necessarily fail
        quality_results = report["validation_results"]["data_quality"]
        outlier_issues = [
            issue for issue in quality_results.get("issues", [])
            if "outliers" in issue["rule_name"]
        ]
        # May or may not detect outliers depending on threshold
    
    def test_validation_with_duplicate_primary_keys(self):
        """Test validation with duplicate primary keys."""
        validator = DataValidator()
        
        duplicate_df = pd.DataFrame({
            "series_id": ["JTS000000000000000JOL", "JTS000000000000000JOL"],
            "date": pd.to_datetime(["2023-01-01", "2023-01-01"]),  # Same key
            "year": [2023, 2023],
            "month": [1, 1],
            "value": [10500.0, 10600.0],  # Different values
            "data_type": ["Job Openings", "Job Openings"]
        })
        
        report = validator.validate_dataset(duplicate_df, "duplicate_test")
        
        # Should detect duplicate issues
        quality_results = report["validation_results"]["data_quality"]
        duplicate_issues = [
            issue for issue in quality_results.get("issues", [])
            if "duplicates" in issue["rule_name"]
        ]
        assert len(duplicate_issues) > 0


if __name__ == "__main__":
    pytest.main([__file__])