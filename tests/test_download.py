"""
Tests for download module.
"""

import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import tempfile
import json

from src.bls_data_cleaning.download import (
    BLSDownloader, 
    BLSAPIConfig, 
    JOLTSSeriesConfig,
    download_jolts_data
)


class TestBLSAPIConfig:
    """Test BLS API configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = BLSAPIConfig()
        assert config.base_url == "https://api.bls.gov/publicAPI/v2/timeseries/data/"
        assert config.timeout == 30
        assert "User-Agent" in config.headers
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = BLSAPIConfig(timeout=60, rate_limit_delay=1.0)
        assert config.timeout == 60
        assert config.rate_limit_delay == 1.0


class TestJOLTSSeriesConfig:
    """Test JOLTS series configuration."""
    
    def test_default_series_mapping(self):
        """Test default series mapping includes expected series."""
        config = JOLTSSeriesConfig()
        
        # Check key series are present
        assert "job_openings_total" in config.series_mapping
        assert "hires_total" in config.series_mapping
        assert "quits_total" in config.series_mapping
        
        # Check series IDs are valid format
        for series_id in config.series_mapping.values():
            assert series_id.startswith("JT")
            assert len(series_id) >= 18
    
    def test_date_range_validation(self):
        """Test date range is reasonable."""
        config = JOLTSSeriesConfig()
        assert config.start_year >= 2000
        assert config.end_year >= config.start_year
        assert config.end_year <= 2030


class TestBLSDownloader:
    """Test BLS data downloader."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    @pytest.fixture
    def downloader(self, temp_dir):
        """Create downloader instance with temp directory."""
        return BLSDownloader(temp_dir)
    
    def test_initialization(self, temp_dir):
        """Test downloader initialization."""
        downloader = BLSDownloader(temp_dir)
        
        assert downloader.raw_data_path == temp_dir
        assert downloader.raw_data_path.exists()
        assert isinstance(downloader.api_config, BLSAPIConfig)
        assert isinstance(downloader.series_config, JOLTSSeriesConfig)
    
    @patch('requests.post')
    def test_download_api_data_success(self, mock_post, downloader, temp_dir):
        """Test successful API data download."""
        # Mock successful API response
        mock_response = Mock()
        mock_response.json.return_value = {
            "status": "REQUEST_SUCCEEDED",
            "Results": {
                "series": [{
                    "seriesID": "JTS000000000000000JOL",
                    "data": [
                        {
                            "year": "2023",
                            "period": "M01",
                            "periodName": "January",
                            "value": "10500",
                            "footnotes": []
                        }
                    ]
                }]
            }
        }
        mock_post.return_value = mock_response
        
        # Download data
        result = downloader.download_api_data()
        
        # Verify results
        assert isinstance(result, dict)
        assert len(result) > 0
        
        # Check API was called
        mock_post.assert_called()
        
        # Check raw file was saved
        raw_files = list(temp_dir.glob("jolts_api_raw_*.json"))
        assert len(raw_files) == 1
    
    @patch('requests.post')
    def test_download_api_data_failure(self, mock_post, downloader):
        """Test API download failure handling."""
        # Mock failed API response
        mock_response = Mock()
        mock_response.json.return_value = {
            "status": "REQUEST_FAILED",
            "message": "Invalid series ID"
        }
        mock_post.return_value = mock_response
        
        # Download should handle failure gracefully
        result = downloader.download_api_data()
        assert isinstance(result, dict)
    
    @patch('requests.get')
    def test_download_flat_files_success(self, mock_get, downloader, temp_dir):
        """Test successful flat file download."""
        # Mock successful file download
        mock_response = Mock()
        mock_response.content = b"series_id\\tyear\\tperiod\\tvalue\\nJTS000000000000000JOL\\t2023\\tM01\\t10500"
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        # Download files
        result = downloader.download_flat_files()
        
        # Verify results
        assert isinstance(result, dict)
        assert len(result) > 0
        
        # Check files were downloaded
        for file_path in result.values():
            assert file_path.exists()
            assert file_path.stat().st_size > 0
    
    def test_parse_api_response(self, downloader):
        """Test API response parsing."""
        # Sample API response data
        api_data = {
            "Results": {
                "series": [{
                    "seriesID": "JTS000000000000000JOL",
                    "data": [
                        {
                            "year": "2023",
                            "period": "M01", 
                            "periodName": "January",
                            "value": "10500",
                            "footnotes": [{"text": "Preliminary"}]
                        }
                    ]
                }]
            }
        }
        
        # Parse response
        df = downloader._parse_api_response(api_data, "job_openings_total", "JTS000000000000000JOL")
        
        # Verify parsed data
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]["series_id"] == "JTS000000000000000JOL"
        assert df.iloc[0]["year"] == "2023"
        assert df.iloc[0]["value"] == "10500"
        assert "Preliminary" in str(df.iloc[0]["footnotes"])
    
    def test_generate_download_metadata(self, downloader):
        """Test metadata generation."""
        metadata = downloader.generate_download_metadata()
        
        assert isinstance(metadata, dict)
        assert "download_timestamp" in metadata
        assert "bls_api_version" in metadata
        assert "series_config" in metadata
        assert "data_coverage" in metadata


class TestDownloadIntegration:
    """Test download integration functions."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    @patch('src.bls_data_cleaning.download.BLSDownloader')
    def test_download_jolts_data_function(self, mock_downloader_class, temp_dir):
        """Test the convenience download function."""
        # Mock downloader instance
        mock_downloader = Mock()
        mock_downloader.download_api_data.return_value = {"test": pd.DataFrame()}
        mock_downloader.download_flat_files.return_value = {"test": temp_dir / "test.txt"}
        mock_downloader.generate_download_metadata.return_value = {"test": "metadata"}
        mock_downloader_class.return_value = mock_downloader
        
        # Test download function
        result = download_jolts_data(temp_dir, use_api=True, use_flat_files=True)
        
        # Verify function called downloader methods
        mock_downloader.download_api_data.assert_called_once()
        mock_downloader.download_flat_files.assert_called_once()
        
        # Verify results structure
        assert isinstance(result, dict)


class TestDownloadValidation:
    """Test download data validation."""
    
    def test_series_id_validation(self):
        """Test that generated series IDs are valid JOLTS format."""
        config = JOLTSSeriesConfig()
        
        for series_name, series_id in config.series_mapping.items():
            # Should start with JT
            assert series_id.startswith("JT"), f"Series {series_name} ID {series_id} should start with JT"
            
            # Should be proper length
            assert len(series_id) >= 18, f"Series {series_name} ID {series_id} is too short"
            assert len(series_id) <= 20, f"Series {series_name} ID {series_id} is too long"
            
            # Should contain only valid characters
            valid_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            assert set(series_id).issubset(valid_chars), f"Series {series_name} ID {series_id} contains invalid characters"
    
    def test_url_generation(self):
        """Test Excel download URL generation."""
        downloader = BLSDownloader("temp")
        
        series_ids = ["JTS000000000000000JOL", "JTS000000000000000HIR"]
        url = downloader.get_excel_download_url(series_ids)
        
        assert isinstance(url, str)
        assert "api.bls.gov" in url
        assert "excel" in url.lower()


if __name__ == "__main__":
    pytest.main([__file__])