"""
Main pipeline orchestration script for BLS JOLTS data cleaning.

This module coordinates the entire data pipeline from download to tidy output,
including all intermediate steps of parsing, cleaning, and validation.
"""

import logging
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import pandas as pd
import click

from .download import download_jolts_data, BLSDownloader, JOLTSSeriesConfig
from .parse import BLSParser, ParseConfig
from .clean import DataCleaner, CleaningConfig
from .tidy import TidyTransformer, TidyConfig
from .validate import DataValidator, ValidationConfig, validate_jolts_data


logger = logging.getLogger(__name__)


class PipelineConfig:
    """Configuration for the entire pipeline."""
    
    def __init__(
        self,
        data_dir: Path,
        series_config: Optional[JOLTSSeriesConfig] = None,
        parse_config: Optional[ParseConfig] = None,
        cleaning_config: Optional[CleaningConfig] = None,
        tidy_config: Optional[TidyConfig] = None,
        validation_config: Optional[ValidationConfig] = None
    ):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Ensure directories exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Component configurations
        self.series_config = series_config or JOLTSSeriesConfig()
        self.parse_config = parse_config or ParseConfig()
        self.cleaning_config = cleaning_config or CleaningConfig()
        self.tidy_config = tidy_config or TidyConfig()
        self.validation_config = validation_config or ValidationConfig()


class JOLTSPipeline:
    """Complete JOLTS data cleaning pipeline."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.pipeline_log: Dict[str, Any] = {
            "start_time": datetime.now().isoformat(),
            "steps_completed": [],
            "errors": [],
            "data_summary": {}
        }
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.processed_dir / "pipeline.log"),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        logger.info("Initialized JOLTS data cleaning pipeline")
    
    def run_full_pipeline(
        self, 
        use_api: bool = True,
        use_flat_files: bool = True,
        skip_download: bool = False
    ) -> Dict[str, Path]:
        """
        Run the complete data cleaning pipeline.
        
        Args:
            use_api: Whether to download data via BLS API
            use_flat_files: Whether to download BLS flat files
            skip_download: Skip download step (use existing files)
            
        Returns:
            Dictionary with paths to output files
        """
        try:
            logger.info("Starting full JOLTS data cleaning pipeline")
            
            # Step 1: Download data
            if not skip_download:
                download_results = self._step_download(use_api, use_flat_files)
            else:
                logger.info("Skipping download step - using existing data")
                download_results = {"skipped": True}
            
            # Step 2: Parse raw data
            parsed_data = self._step_parse(download_results)
            
            # Step 3: Clean data
            cleaned_data = self._step_clean(parsed_data)
            
            # Step 4: Transform to tidy format
            tidy_data = self._step_tidy(cleaned_data)
            
            # Step 5: Validate final dataset
            validation_report = self._step_validate(tidy_data)
            
            # Step 6: Export final datasets
            output_files = self._step_export(tidy_data)
            
            # Step 7: Generate pipeline summary
            self._generate_pipeline_summary(validation_report, output_files)
            
            logger.info("Pipeline completed successfully")
            return output_files
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            self.pipeline_log["errors"].append({
                "step": "pipeline_execution",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            raise
    
    def _step_download(self, use_api: bool, use_flat_files: bool) -> Dict[str, Any]:
        """Download BLS JOLTS data."""
        logger.info("Step 1: Downloading BLS JOLTS data")
        
        try:
            download_results = download_jolts_data(
                output_dir=self.config.raw_dir,
                use_api=use_api,
                use_flat_files=use_flat_files,
                series_config=self.config.series_config
            )
            
            self.pipeline_log["steps_completed"].append({
                "step": "download",
                "timestamp": datetime.now().isoformat(),
                "summary": f"Downloaded {len(download_results)} data sources"
            })
            
            logger.info(f"Download completed: {len(download_results)} sources")
            return download_results
            
        except Exception as e:
            logger.error(f"Download step failed: {e}")
            self.pipeline_log["errors"].append({
                "step": "download",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            raise
    
    def _step_parse(self, download_results: Dict[str, Any]) -> pd.DataFrame:
        """Parse raw BLS data into structured format."""
        logger.info("Step 2: Parsing raw BLS data")
        
        try:
            parser = BLSParser(self.config.parse_config)
            all_parsed_data = []
            
            # Parse API data if available
            if "api_data" in download_results:
                api_data = download_results["api_data"]
                parsed_api = parser.parse_api_data(api_data)
                if not parsed_api.empty:
                    parsed_api["data_source"] = "api"
                    all_parsed_data.append(parsed_api)
                    logger.info(f"Parsed API data: {len(parsed_api):,} rows")
            
            # Parse flat files if available
            if "flat_files" in download_results:
                flat_files = download_results["flat_files"]
                
                # Parse main data file
                if "current_data" in flat_files:
                    data_file = flat_files["current_data"]
                    parsed_data = parser.parse_flat_file(data_file, "data")
                    
                    if not parsed_data.empty:
                        parsed_data["data_source"] = "flat_file"
                        all_parsed_data.append(parsed_data)
                        logger.info(f"Parsed flat file data: {len(parsed_data):,} rows")
                
                # Parse and store lookup tables for later use
                lookup_tables = {}
                for table_type in ["series", "industry", "area", "datatype"]:
                    if table_type in flat_files:
                        try:
                            lookup_df = parser.parse_flat_file(flat_files[table_type], table_type)
                            lookup_tables[table_type] = lookup_df
                            logger.info(f"Parsed {table_type} lookup table: {len(lookup_df):,} rows")
                        except Exception as e:
                            logger.warning(f"Failed to parse {table_type} table: {e}")
                
                # Store lookup tables for use in tidy step
                self.lookup_tables = lookup_tables
            
            # Combine all parsed data
            if all_parsed_data:
                combined_data = pd.concat(all_parsed_data, ignore_index=True)
                
                # Remove duplicates (API and flat file may overlap)
                if "series_id" in combined_data.columns and "date" in combined_data.columns:
                    original_count = len(combined_data)
                    combined_data = combined_data.drop_duplicates(subset=["series_id", "period", "year"], keep="first")
                    duplicates_removed = original_count - len(combined_data)
                    if duplicates_removed > 0:
                        logger.info(f"Removed {duplicates_removed:,} duplicate records")
            else:
                logger.warning("No data was successfully parsed")
                combined_data = pd.DataFrame()
            
            self.pipeline_log["steps_completed"].append({
                "step": "parse", 
                "timestamp": datetime.now().isoformat(),
                "summary": f"Parsed {len(combined_data):,} total rows"
            })
            
            logger.info(f"Parsing completed: {len(combined_data):,} rows")
            return combined_data
            
        except Exception as e:
            logger.error(f"Parse step failed: {e}")
            self.pipeline_log["errors"].append({
                "step": "parse",
                "error": str(e), 
                "timestamp": datetime.now().isoformat()
            })
            raise
    
    def _step_clean(self, parsed_data: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize the parsed data."""
        logger.info("Step 3: Cleaning and standardizing data")
        
        try:
            cleaner = DataCleaner(self.config.cleaning_config)
            cleaned_data = cleaner.clean_dataset(parsed_data, "JOLTS_Parsed")
            
            # Log cleaning summary
            cleaning_summary = cleaner.get_cleaning_summary()
            self.pipeline_log["data_summary"]["cleaning"] = cleaning_summary
            
            self.pipeline_log["steps_completed"].append({
                "step": "clean",
                "timestamp": datetime.now().isoformat(),
                "summary": f"Cleaned dataset: {len(cleaned_data):,} rows, {cleaning_summary['total_steps']} operations"
            })
            
            logger.info(f"Cleaning completed: {len(cleaned_data):,} rows")
            return cleaned_data
            
        except Exception as e:
            logger.error(f"Clean step failed: {e}")
            self.pipeline_log["errors"].append({
                "step": "clean",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            raise
    
    def _step_tidy(self, cleaned_data: pd.DataFrame) -> pd.DataFrame:
        """Transform cleaned data into tidy format."""
        logger.info("Step 4: Transforming to tidy format")
        
        try:
            transformer = TidyTransformer(self.config.tidy_config)
            
            # Add lookup tables if available
            if hasattr(self, 'lookup_tables'):
                for table_name, table_df in self.lookup_tables.items():
                    transformer.add_lookup_table(table_name, table_df)
            
            tidy_data = transformer.transform_to_tidy(
                cleaned_data,
                include_metadata=True,
                validate_output=True
            )
            
            # Log transformation summary
            transformation_summary = transformer.get_transformation_summary()
            self.pipeline_log["data_summary"]["transformation"] = transformation_summary
            
            self.pipeline_log["steps_completed"].append({
                "step": "tidy",
                "timestamp": datetime.now().isoformat(),
                "summary": f"Transformed to tidy format: {len(tidy_data):,} rows, {len(tidy_data.columns)} columns"
            })
            
            logger.info(f"Tidy transformation completed: {len(tidy_data):,} rows")
            return tidy_data
            
        except Exception as e:
            logger.error(f"Tidy step failed: {e}")
            self.pipeline_log["errors"].append({
                "step": "tidy", 
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            raise
    
    def _step_validate(self, tidy_data: pd.DataFrame) -> Dict[str, Any]:
        """Validate the final tidy dataset."""
        logger.info("Step 5: Validating final dataset")
        
        try:
            validation_report = validate_jolts_data(
                tidy_data,
                output_dir=self.config.processed_dir,
                config=self.config.validation_config
            )
            
            self.pipeline_log["data_summary"]["validation"] = validation_report
            
            self.pipeline_log["steps_completed"].append({
                "step": "validate",
                "timestamp": datetime.now().isoformat(),
                "summary": f"Validation {validation_report['overall_status']}: {validation_report['quality_scores'].get('overall', 0):.2%} quality score"
            })
            
            logger.info(f"Validation completed: {validation_report['overall_status']}")
            return validation_report
            
        except Exception as e:
            logger.error(f"Validation step failed: {e}")
            self.pipeline_log["errors"].append({
                "step": "validate",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            raise
    
    def _step_export(self, tidy_data: pd.DataFrame) -> Dict[str, Path]:
        """Export final datasets in multiple formats."""
        logger.info("Step 6: Exporting final datasets")
        
        try:
            transformer = TidyTransformer(self.config.tidy_config)
            
            # Export main tidy dataset
            output_path = self.config.processed_dir / "bls_clean"
            output_files = transformer.export_tidy_data(
                tidy_data,
                output_path,
                formats=["parquet", "csv"]
            )
            
            # Export data dictionary
            data_dict_path = self.config.processed_dir / "data_dictionary.json"
            with open(data_dict_path, 'w') as f:
                json.dump(self.config.tidy_config.tidy_schema, f, indent=2)
            output_files["data_dictionary"] = data_dict_path
            
            # Export schema information
            schema_path = self.config.processed_dir / "schema.json"
            schema_info = {
                "columns": list(tidy_data.columns),
                "dtypes": {col: str(dtype) for col, dtype in tidy_data.dtypes.items()},
                "shape": tidy_data.shape,
                "primary_key": self.config.tidy_config.primary_key,
                "export_timestamp": datetime.now().isoformat()
            }
            with open(schema_path, 'w') as f:
                json.dump(schema_info, f, indent=2)
            output_files["schema"] = schema_path
            
            self.pipeline_log["steps_completed"].append({
                "step": "export",
                "timestamp": datetime.now().isoformat(),
                "summary": f"Exported {len(output_files)} files"
            })
            
            logger.info(f"Export completed: {len(output_files)} files")
            return output_files
            
        except Exception as e:
            logger.error(f"Export step failed: {e}")
            self.pipeline_log["errors"].append({
                "step": "export",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            raise
    
    def _generate_pipeline_summary(
        self, 
        validation_report: Dict[str, Any], 
        output_files: Dict[str, Path]
    ):
        """Generate final pipeline summary."""
        logger.info("Step 7: Generating pipeline summary")
        
        self.pipeline_log["end_time"] = datetime.now().isoformat()
        self.pipeline_log["status"] = "SUCCESS" if not self.pipeline_log["errors"] else "COMPLETED_WITH_ERRORS"
        self.pipeline_log["output_files"] = {name: str(path) for name, path in output_files.items()}
        self.pipeline_log["final_validation"] = {
            "status": validation_report["overall_status"],
            "quality_score": validation_report["quality_scores"].get("overall", 0)
        }
        
        # Save pipeline summary
        summary_path = self.config.processed_dir / "pipeline_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(self.pipeline_log, f, indent=2, default=str)
        
        logger.info(f"Pipeline summary saved to {summary_path}")


@click.command()
@click.option(
    "--table-id", 
    default="jolts",
    help="BLS table identifier (currently only 'jolts' supported)"
)
@click.option(
    "--out",
    default="data/processed/bls_clean.parquet", 
    help="Output file path for cleaned data"
)
@click.option(
    "--data-dir",
    default="data",
    help="Base directory for data storage"
)
@click.option(
    "--use-api/--no-api",
    default=True,
    help="Whether to download data via BLS API"
)
@click.option(
    "--use-flat-files/--no-flat-files", 
    default=True,
    help="Whether to download BLS flat files"
)
@click.option(
    "--skip-download",
    is_flag=True,
    help="Skip download step and use existing data"
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Enable verbose logging"
)
def main(table_id: str, out: str, data_dir: str, use_api: bool, use_flat_files: bool, skip_download: bool, verbose: bool):
    """
    Run the BLS data cleaning pipeline.
    
    This pipeline downloads BLS JOLTS data, cleans it, validates it,
    and outputs a tidy dataset suitable for analysis.
    """
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if table_id != "jolts":
        raise click.BadParameter(f"Unsupported table ID: {table_id}. Only 'jolts' is currently supported.")
    
    try:
        # Initialize pipeline
        config = PipelineConfig(data_dir)
        pipeline = JOLTSPipeline(config)
        
        # Run pipeline
        output_files = pipeline.run_full_pipeline(
            use_api=use_api,
            use_flat_files=use_flat_files,
            skip_download=skip_download
        )
        
        # Report results
        click.echo(f"✅ Pipeline completed successfully!")
        click.echo(f"📊 Cleaned data saved to: {output_files.get('parquet', 'N/A')}")
        click.echo(f"📋 Validation report: {config.processed_dir}/validation_report.json")
        click.echo(f"📖 Pipeline summary: {config.processed_dir}/pipeline_summary.json")
        
        # Show final data info
        if "parquet" in output_files:
            final_df = pd.read_parquet(output_files["parquet"])
            click.echo(f"📈 Final dataset: {len(final_df):,} rows, {len(final_df.columns)} columns")
            
            if "date" in final_df.columns:
                date_range = final_df["date"].agg(["min", "max"])
                click.echo(f"📅 Date range: {date_range['min'].strftime('%Y-%m')} to {date_range['max'].strftime('%Y-%m')}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        click.echo(f"❌ Pipeline failed: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()