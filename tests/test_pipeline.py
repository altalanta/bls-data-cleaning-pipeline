"""
Tests for pipeline integration and end-to-end functionality.
"""

import pytest
import pandas as pd
from pathlib import Path
import tempfile
import json
from unittest.mock import Mock, patch, MagicMock

from src.bls_data_cleaning.pipeline import (
    PipelineConfig,
    JOLTSPipeline,
    main
)
from src.bls_data_cleaning.download import JOLTSSeriesConfig
from src.bls_data_cleaning.parse import ParseConfig
from src.bls_data_cleaning.clean import CleaningConfig
from src.bls_data_cleaning.tidy import TidyConfig
from src.bls_data_cleaning.validate import ValidationConfig


class TestPipelineConfig:
    """Test pipeline configuration."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_pipeline_config_initialization(self, temp_dir):
        """Test pipeline configuration initialization."""
        config = PipelineConfig(temp_dir)
        
        # Check directory structure
        assert config.data_dir == temp_dir
        assert config.raw_dir == temp_dir / "raw"
        assert config.processed_dir == temp_dir / "processed"
        
        # Check directories are created
        assert config.raw_dir.exists()
        assert config.processed_dir.exists()
        
        # Check component configurations
        assert isinstance(config.series_config, JOLTSSeriesConfig)
        assert isinstance(config.parse_config, ParseConfig)
        assert isinstance(config.cleaning_config, CleaningConfig)
        assert isinstance(config.tidy_config, TidyConfig)
        assert isinstance(config.validation_config, ValidationConfig)
    
    def test_pipeline_config_with_custom_configs(self, temp_dir):
        """Test pipeline configuration with custom component configs."""
        custom_series_config = JOLTSSeriesConfig(start_year=2020, end_year=2023)
        
        config = PipelineConfig(
            temp_dir,
            series_config=custom_series_config
        )
        
        assert config.series_config.start_year == 2020
        assert config.series_config.end_year == 2023


class TestJOLTSPipeline:
    """Test JOLTS pipeline orchestration."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    @pytest.fixture
    def pipeline_config(self, temp_dir):
        """Create pipeline configuration."""
        return PipelineConfig(temp_dir)
    
    @pytest.fixture
    def pipeline(self, pipeline_config):
        """Create pipeline instance."""
        return JOLTSPipeline(pipeline_config)
    
    @pytest.fixture
    def sample_jolts_data(self):
        """Create sample JOLTS data for testing."""
        return pd.DataFrame({
            "series_id": [
                "JTS000000000000000JOL",
                "JTS000000000000000HIR", 
                "JTS000000000000000QUR"
            ],
            "year": [2023, 2023, 2023],
            "period": ["M01", "M01", "M01"],
            "value": ["10,500", "5,200", "3,800"],
            "footnotes": ["", "P", ""],
            "data_source": ["api", "api", "api"]
        })
    
    def test_pipeline_initialization(self, pipeline_config):
        """Test pipeline initialization."""
        pipeline = JOLTSPipeline(pipeline_config)
        
        assert pipeline.config == pipeline_config
        assert isinstance(pipeline.pipeline_log, dict)
        assert "start_time" in pipeline.pipeline_log
        assert "steps_completed" in pipeline.pipeline_log
        assert "errors" in pipeline.pipeline_log
    
    @patch('src.bls_data_cleaning.pipeline.download_jolts_data')
    def test_step_download_success(self, mock_download, pipeline):
        """Test successful download step."""
        # Mock download results
        mock_download.return_value = {
            "api_data": {"series1": pd.DataFrame()},
            "flat_files": {"data": Path("test.txt")}
        }
        
        result = pipeline._step_download(use_api=True, use_flat_files=True)
        
        # Check download was called
        mock_download.assert_called_once()
        
        # Check results
        assert isinstance(result, dict)
        assert len(pipeline.pipeline_log["steps_completed"]) == 1
        assert pipeline.pipeline_log["steps_completed"][0]["step"] == "download"
    
    @patch('src.bls_data_cleaning.pipeline.download_jolts_data')
    def test_step_download_failure(self, mock_download, pipeline):
        """Test download step failure handling."""
        # Mock download failure
        mock_download.side_effect = Exception("Download failed")
        
        with pytest.raises(Exception, match="Download failed"):
            pipeline._step_download(use_api=True, use_flat_files=True)
        
        # Check error was logged
        assert len(pipeline.pipeline_log["errors"]) == 1
        assert pipeline.pipeline_log["errors"][0]["step"] == "download"
    
    def test_step_parse_api_data(self, pipeline, sample_jolts_data):
        """Test parsing step with API data."""
        download_results = {
            "api_data": {"test_series": sample_jolts_data}
        }
        
        result = pipeline._step_parse(download_results)
        
        # Check parsing results
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert "data_source" in result.columns
        assert len(pipeline.pipeline_log["steps_completed"]) == 1
    
    def test_step_parse_empty_data(self, pipeline):
        """Test parsing step with empty data."""
        download_results = {"api_data": {}}
        
        result = pipeline._step_parse(download_results)
        
        # Should return empty DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
    
    def test_step_clean(self, pipeline, sample_jolts_data):
        """Test cleaning step."""
        with patch('src.bls_data_cleaning.pipeline.DataCleaner') as mock_cleaner_class:
            # Mock cleaner
            mock_cleaner = Mock()
            mock_cleaner.clean_dataset.return_value = sample_jolts_data
            mock_cleaner.get_cleaning_summary.return_value = {"total_steps": 5}
            mock_cleaner_class.return_value = mock_cleaner
            
            result = pipeline._step_clean(sample_jolts_data)
            
            # Check cleaning was called
            mock_cleaner.clean_dataset.assert_called_once()
            
            # Check results
            assert isinstance(result, pd.DataFrame)
            assert len(pipeline.pipeline_log["steps_completed"]) == 1
            assert "cleaning" in pipeline.pipeline_log["data_summary"]
    
    def test_step_tidy(self, pipeline, sample_jolts_data):
        """Test tidy transformation step."""
        with patch('src.bls_data_cleaning.pipeline.TidyTransformer') as mock_transformer_class:
            # Mock transformer
            mock_transformer = Mock()
            mock_transformer.transform_to_tidy.return_value = sample_jolts_data
            mock_transformer.get_transformation_summary.return_value = {"total_steps": 3}
            mock_transformer_class.return_value = mock_transformer
            
            result = pipeline._step_tidy(sample_jolts_data)
            
            # Check transformation was called
            mock_transformer.transform_to_tidy.assert_called_once()
            
            # Check results
            assert isinstance(result, pd.DataFrame)
            assert len(pipeline.pipeline_log["steps_completed"]) == 1
    
    def test_step_validate(self, pipeline, sample_jolts_data):
        """Test validation step."""
        with patch('src.bls_data_cleaning.pipeline.validate_jolts_data') as mock_validate:
            # Mock validation
            mock_validate.return_value = {
                "overall_status": "PASSED",
                "quality_scores": {"overall": 0.95}
            }
            
            result = pipeline._step_validate(sample_jolts_data)
            
            # Check validation was called
            mock_validate.assert_called_once()
            
            # Check results
            assert isinstance(result, dict)
            assert result["overall_status"] == "PASSED"
            assert len(pipeline.pipeline_log["steps_completed"]) == 1
    
    def test_step_export(self, pipeline, sample_jolts_data):
        """Test export step."""
        with patch('src.bls_data_cleaning.pipeline.TidyTransformer') as mock_transformer_class:
            # Mock transformer
            mock_transformer = Mock()
            mock_transformer.export_tidy_data.return_value = {
                "parquet": pipeline.config.processed_dir / "test.parquet",
                "csv": pipeline.config.processed_dir / "test.csv"
            }
            mock_transformer_class.return_value = mock_transformer
            
            result = pipeline._step_export(sample_jolts_data)
            
            # Check export was called
            mock_transformer.export_tidy_data.assert_called_once()
            
            # Check results
            assert isinstance(result, dict)
            assert "parquet" in result
            assert "data_dictionary" in result
            assert "schema" in result
            assert len(pipeline.pipeline_log["steps_completed"]) == 1
    
    def test_full_pipeline_mocked(self, pipeline, temp_dir):
        """Test full pipeline with mocked components."""
        sample_data = pd.DataFrame({
            "series_id": ["JTS000000000000000JOL"],
            "date": pd.to_datetime(["2023-01-01"]),
            "value": [10500.0],
            "data_type": ["Job Openings"]
        })
        
        with patch.multiple(
            'src.bls_data_cleaning.pipeline',
            download_jolts_data=Mock(return_value={"test": "data"}),
        ):
            with patch.object(pipeline, '_step_parse', return_value=sample_data):
                with patch.object(pipeline, '_step_clean', return_value=sample_data):
                    with patch.object(pipeline, '_step_tidy', return_value=sample_data):
                        with patch.object(pipeline, '_step_validate', return_value={"overall_status": "PASSED", "quality_scores": {"overall": 0.95}}):
                            with patch.object(pipeline, '_step_export', return_value={"parquet": temp_dir / "test.parquet"}):
                                
                                result = pipeline.run_full_pipeline()
                                
                                # Check all steps completed
                                assert len(pipeline.pipeline_log["steps_completed"]) == 6  # 6 steps total
                                assert pipeline.pipeline_log["status"] == "SUCCESS"
                                assert isinstance(result, dict)
    
    def test_full_pipeline_with_error(self, pipeline):
        """Test full pipeline error handling."""
        with patch('src.bls_data_cleaning.pipeline.download_jolts_data') as mock_download:
            # Mock download failure
            mock_download.side_effect = Exception("Network error")
            
            with pytest.raises(Exception, match="Network error"):
                pipeline.run_full_pipeline()
            
            # Check error was logged
            assert len(pipeline.pipeline_log["errors"]) == 1
            assert "download" in pipeline.pipeline_log["errors"][0]["step"]


class TestPipelineCLI:
    """Test CLI interface."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_main_function_help(self):
        """Test CLI help functionality."""
        from click.testing import CliRunner
        runner = CliRunner()
        
        result = runner.invoke(main, ['--help'])
        assert result.exit_code == 0
        assert "BLS data cleaning pipeline" in result.output
    
    def test_main_function_invalid_table_id(self):
        """Test CLI with invalid table ID."""
        from click.testing import CliRunner
        runner = CliRunner()
        
        result = runner.invoke(main, ['--table-id', 'invalid'])
        assert result.exit_code == 2  # Click BadParameter exit code
        assert "Unsupported table ID" in result.output
    
    @patch('src.bls_data_cleaning.pipeline.JOLTSPipeline')
    def test_main_function_success(self, mock_pipeline_class, temp_dir):
        """Test successful CLI execution."""
        from click.testing import CliRunner
        
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.run_full_pipeline.return_value = {
            "parquet": temp_dir / "test.parquet"
        }
        mock_pipeline_class.return_value = mock_pipeline
        
        # Create mock output file
        output_file = temp_dir / "test.parquet"
        sample_data = pd.DataFrame({"test": [1, 2, 3], "date": pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"])})
        sample_data.to_parquet(output_file)
        
        runner = CliRunner()
        result = runner.invoke(main, [
            '--table-id', 'jolts',
            '--data-dir', str(temp_dir),
            '--no-api',  # Skip API to avoid network calls
            '--skip-download'
        ])
        
        if result.exit_code != 0:
            print(f"CLI output: {result.output}")
            print(f"Exception: {result.exception}")
        
        assert result.exit_code == 0
        assert "Pipeline completed successfully" in result.output
    
    @patch('src.bls_data_cleaning.pipeline.JOLTSPipeline')
    def test_main_function_pipeline_failure(self, mock_pipeline_class):
        """Test CLI handling of pipeline failure."""
        from click.testing import CliRunner
        
        # Mock pipeline failure
        mock_pipeline = Mock()
        mock_pipeline.run_full_pipeline.side_effect = Exception("Pipeline failed")
        mock_pipeline_class.return_value = mock_pipeline
        
        runner = CliRunner()
        result = runner.invoke(main, [
            '--table-id', 'jolts',
            '--skip-download'
        ])
        
        assert result.exit_code == 1
        assert "Pipeline failed" in result.output


class TestPipelineIntegration:
    """Test pipeline integration scenarios."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_pipeline_summary_generation(self, temp_dir):
        """Test pipeline summary generation."""
        config = PipelineConfig(temp_dir)
        pipeline = JOLTSPipeline(config)
        
        # Mock validation report and output files
        validation_report = {
            "overall_status": "PASSED",
            "quality_scores": {"overall": 0.95}
        }
        output_files = {
            "parquet": temp_dir / "test.parquet",
            "csv": temp_dir / "test.csv"
        }
        
        # Generate summary
        pipeline._generate_pipeline_summary(validation_report, output_files)
        
        # Check summary file was created
        summary_file = config.processed_dir / "pipeline_summary.json"
        assert summary_file.exists()
        
        # Check summary content
        with open(summary_file) as f:
            summary = json.load(f)
        
        assert summary["status"] == "SUCCESS"
        assert summary["final_validation"]["status"] == "PASSED"
        assert "start_time" in summary
        assert "end_time" in summary
    
    def test_pipeline_error_logging(self, temp_dir):
        """Test pipeline error logging."""
        config = PipelineConfig(temp_dir)
        pipeline = JOLTSPipeline(config)
        
        # Simulate error during pipeline
        pipeline.pipeline_log["errors"].append({
            "step": "test_step",
            "error": "Test error",
            "timestamp": "2023-01-01T00:00:00"
        })
        
        # Generate summary with errors
        pipeline._generate_pipeline_summary({}, {})
        
        # Check summary reflects errors
        summary_file = config.processed_dir / "pipeline_summary.json"
        with open(summary_file) as f:
            summary = json.load(f)
        
        assert summary["status"] == "COMPLETED_WITH_ERRORS"
        assert len(summary["errors"]) == 1


class TestPipelineValidation:
    """Test pipeline validation and data integrity."""
    
    def test_pipeline_data_flow_integrity(self):
        """Test that data flows correctly through pipeline steps."""
        # This is a conceptual test - would need actual data to fully implement
        
        # Test data should maintain key properties through each step:
        # 1. Download: Data is retrieved and saved
        # 2. Parse: Data structure is maintained
        # 3. Clean: Data quality improves without losing essential data
        # 4. Tidy: Data becomes analysis-ready
        # 5. Validate: Data meets quality standards
        # 6. Export: Data is saved in expected formats
        
        # Each step should log what it did and any issues encountered
        # Pipeline should fail gracefully if critical steps fail
        # Pipeline should continue if non-critical steps fail with warnings
        
        pass  # Placeholder for actual implementation
    
    def test_pipeline_reproducibility(self):
        """Test that pipeline produces consistent results."""
        # Test that running the same pipeline twice produces the same results
        # (given the same input data and configuration)
        
        pass  # Placeholder for actual implementation


if __name__ == "__main__":
    pytest.main([__file__])