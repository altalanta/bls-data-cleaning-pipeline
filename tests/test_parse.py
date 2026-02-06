"""
Tests for parse module.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
from io import StringIO

from src.bls_data_cleaning.parse import BLSParser, ParseConfig


class TestParseConfig:
    """Test parse configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = ParseConfig()
        
        # Check flat file columns are defined
        assert "data" in config.flat_file_columns
        assert "series" in config.flat_file_columns
        
        # Check period mapping exists
        assert "M01" in config.period_mapping
        assert config.period_mapping["M01"] == "01"
    
    def test_value_patterns(self):
        """Test value cleaning patterns."""
        config = ParseConfig()
        
        # Check patterns are defined
        assert "footnote_markers" in config.value_patterns
        assert "suppressed_values" in config.value_patterns
        assert "thousand_separators" in config.value_patterns


class TestBLSParser:
    """Test BLS data parser."""
    
    @pytest.fixture
    def parser(self):
        """Create parser instance."""
        return BLSParser()
    
    @pytest.fixture
    def sample_flat_file(self):
        """Create sample flat file data."""
        data = "JTS000000000000000JOL\\t2023\\tM01\\t10500\\t\\n"
        data += "JTS000000000000000HIR\\t2023\\tM01\\t5200\\tP\\n"
        return StringIO(data)
    
    def test_initialization(self):
        """Test parser initialization."""
        parser = BLSParser()
        assert isinstance(parser.config, ParseConfig)
    
    def test_clean_numeric_values(self, parser):
        """Test numeric value cleaning."""
        # Test data with various formatting issues
        test_values = pd.Series([
            "10,500",      # Comma separator
            "1234(p)",     # Footnote marker
            "—",           # Suppressed value  
            "5600*",       # Asterisk footnote
            "N.A.",        # Not available
            "12.5",        # Decimal number
            "-",           # Dash suppressed
            "0"            # Zero value
        ])
        
        cleaned = parser._clean_numeric_values(test_values)
        
        # Check results
        assert cleaned.iloc[0] == 10500    # Comma removed
        assert cleaned.iloc[1] == 1234     # Footnote marker removed
        assert pd.isna(cleaned.iloc[2])    # Suppressed to NaN
        assert cleaned.iloc[3] == 5600     # Asterisk removed
        assert pd.isna(cleaned.iloc[4])    # N.A. to NaN
        assert cleaned.iloc[5] == 12.5     # Decimal preserved
        assert pd.isna(cleaned.iloc[6])    # Dash to NaN
        assert cleaned.iloc[7] == 0        # Zero preserved
    
    def test_clean_period_codes(self, parser):
        """Test period code cleaning."""
        test_periods = pd.Series(["M01", "m02", "M13", "A01", "INVALID"])
        
        cleaned = parser._clean_period_codes(test_periods)
        
        assert cleaned.iloc[0] == "01"      # Mapped correctly
        assert cleaned.iloc[1] == "02"      # Case handled
        assert cleaned.iloc[2] == "13"      # Annual average
        assert cleaned.iloc[3] == "Annual"  # Annual mapping
        assert cleaned.iloc[4] == "INVALID" # Unknown preserved
    
    def test_add_date_columns(self, parser):
        """Test date column creation."""
        test_df = pd.DataFrame({
            "year": [2023, 2023, 2023],
            "period": ["M01", "M02", "M13"],
            "value": [100, 200, 300]
        })
        
        result = parser._add_date_columns(test_df)
        
        # Check date column was created
        assert "date" in result.columns
        assert pd.api.types.is_datetime64_any_dtype(result["date"])
        
        # Check date values
        assert result["date"].iloc[0] == pd.Timestamp(2023, 1, 1)
        assert result["date"].iloc[1] == pd.Timestamp(2023, 2, 1)
        assert result["date"].iloc[2] == pd.Timestamp(2023, 12, 31)  # Annual
    
    def test_parse_api_data(self, parser):
        """Test API data parsing."""
        api_data = {
            "series_1": pd.DataFrame({
                "series_id": ["JTS000000000000000JOL"],
                "year": ["2023"],
                "period": ["M01"],
                "value": ["10,500(p)"],
                "footnotes": ["Preliminary"]
            }),
            "series_2": pd.DataFrame({
                "series_id": ["JTS000000000000000HIR"], 
                "year": ["2023"],
                "period": ["M01"],
                "value": ["5,200"],
                "footnotes": [None]
            })
        }
        
        result = parser.parse_api_data(api_data)
        
        # Check consolidation
        assert len(result) == 2
        assert "value" in result.columns
        assert "date" in result.columns
        
        # Check value cleaning
        assert result["value"].iloc[0] == 10500
        assert result["value"].iloc[1] == 5200
    
    @pytest.fixture
    def temp_flat_file(self):
        """Create temporary flat file for testing."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("series_id\\tyear\\tperiod\\tvalue\\tfootnote_codes\\n")
            f.write("JTS000000000000000JOL\\t2023\\tM01\\t10500\\t\\n")
            f.write("JTS000000000000000HIR\\t2023\\tM01\\t5200\\tP\\n")
            f.write("JTS000000000000000QUR\\t2023\\tM02\\t—\\t\\n")
            return Path(f.name)
    
    def test_parse_flat_file(self, parser, temp_flat_file):
        """Test flat file parsing."""
        result = parser.parse_flat_file(temp_flat_file, "data")
        
        # Check basic structure
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert "series_id" in result.columns
        assert "value" in result.columns
        
        # Check data cleaning
        assert result["value"].iloc[0] == 10500
        assert result["value"].iloc[1] == 5200
        assert pd.isna(result["value"].iloc[2])  # Suppressed value
        
        # Clean up temp file
        temp_flat_file.unlink()
    
    def test_parse_flat_file_invalid_type(self, parser, temp_flat_file):
        """Test flat file parsing with invalid type."""
        with pytest.raises(ValueError, match="Unsupported file type"):
            parser.parse_flat_file(temp_flat_file, "invalid_type")
        
        # Clean up temp file
        temp_flat_file.unlink()
    
    def test_parse_flat_file_missing_file(self, parser):
        """Test flat file parsing with missing file."""
        with pytest.raises(FileNotFoundError):
            parser.parse_flat_file("nonexistent_file.txt", "data")
    
    def test_find_data_start_row(self, parser):
        """Test finding data start row in Excel-like data."""
        # Create test DataFrame simulating Excel structure
        test_df = pd.DataFrame([
            ["Bureau of Labor Statistics", "", "", ""],
            ["JOLTS Data", "", "", ""],
            ["", "", "", ""],
            ["Year", "Period", "Value", "Notes"],
            ["2023", "M01", "10500", ""],
            ["2023", "M02", "10600", "P"]
        ])
        
        start_row = parser._find_data_start_row(test_df)
        
        # Should find the first row with year-like data
        assert start_row == 4
    
    def test_create_column_names_from_headers(self, parser):
        """Test column name creation from multi-row headers."""
        header_df = pd.DataFrame([
            ["Total", "Total", "By Industry", "By Industry"],
            ["Job Openings", "Hires", "Construction", "Manufacturing"],
            ["(Thousands)", "(Thousands)", "(Thousands)", "(Thousands)"]
        ])
        
        columns = parser._create_column_names_from_headers(header_df)
        
        # Check column names
        assert len(columns) == 4
        assert "total_job_openings_thousands" in columns[0].lower()
        assert "total_hires_thousands" in columns[1].lower()
        assert "by_industry_construction_thousands" in columns[2].lower()
    
    def test_get_parse_summary(self, parser):
        """Test parse summary generation."""
        test_df = pd.DataFrame({
            "series_id": ["JTS1", "JTS2"],
            "year": [2023, 2023], 
            "value": [100, 200],
            "date": pd.to_datetime(["2023-01-01", "2023-02-01"])
        })
        
        summary = parser.get_parse_summary(test_df, "test_data")
        
        # Check summary structure
        assert isinstance(summary, dict)
        assert summary["source_type"] == "test_data"
        assert summary["total_rows"] == 2
        assert summary["total_columns"] == 4
        
        # Check value statistics
        assert "value_statistics" in summary
        assert summary["value_statistics"]["count"] == 2
        assert summary["value_statistics"]["min"] == 100
        
        # Check year range
        assert "year_range" in summary
        assert summary["year_range"]["min_year"] == 2023


class TestParseEdgeCases:
    """Test edge cases in parsing."""
    
    def test_empty_dataframe_handling(self):
        """Test handling of empty DataFrames."""
        parser = BLSParser()
        
        empty_df = pd.DataFrame()
        result = parser._clean_numeric_values(empty_df.get("value", pd.Series()))
        assert len(result) == 0
        
    def test_all_null_values(self):
        """Test handling of all-null values."""
        parser = BLSParser()
        
        null_series = pd.Series([None, np.nan, "", "—"])
        cleaned = parser._clean_numeric_values(null_series)
        assert cleaned.isnull().all()
    
    def test_mixed_data_types(self):
        """Test handling of mixed data types."""
        parser = BLSParser()
        
        mixed_series = pd.Series([123, "456", 78.9, "—", None])
        cleaned = parser._clean_numeric_values(mixed_series)
        
        # Should convert valid numbers and handle nulls
        assert cleaned.iloc[0] == 123
        assert cleaned.iloc[1] == 456  
        assert cleaned.iloc[2] == 78.9
        assert pd.isna(cleaned.iloc[3])
        assert pd.isna(cleaned.iloc[4])
    
    def test_extreme_values(self):
        """Test handling of extreme values."""
        parser = BLSParser()
        
        extreme_series = pd.Series([
            "999999999",    # Very large
            "0.000001",     # Very small
            "-123",         # Negative
            "1.23e6",       # Scientific notation
        ])
        
        cleaned = parser._clean_numeric_values(extreme_series)
        
        assert cleaned.iloc[0] == 999999999
        assert cleaned.iloc[1] == 0.000001
        assert cleaned.iloc[2] == -123
        assert cleaned.iloc[3] == 1230000


class TestParseConfiguration:
    """Test parse configuration edge cases."""
    
    def test_custom_config(self):
        """Test parser with custom configuration."""
        custom_config = ParseConfig()
        custom_config.period_mapping["CUSTOM"] = "99"
        
        parser = BLSParser(custom_config)
        
        test_periods = pd.Series(["CUSTOM", "M01"])
        cleaned = parser._clean_period_codes(test_periods)
        
        assert cleaned.iloc[0] == "99"
        assert cleaned.iloc[1] == "01"
    
    def test_invalid_patterns(self):
        """Test handling of invalid regex patterns."""
        parser = BLSParser()
        
        # This should not crash even with problematic input
        test_values = pd.Series(["[invalid", "normal123", ""])
        result = parser._clean_numeric_values(test_values)
        
        assert len(result) == len(test_values)


if __name__ == "__main__":
    pytest.main([__file__])