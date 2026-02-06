"""
Tidy module for BLS JOLTS data transformation.

This module transforms cleaned BLS data into a standardized "tidy" format
following the principles of tidy data where:
- Each variable forms a column
- Each observation forms a row  
- Each type of observational unit forms a table
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from datetime import datetime
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


class TidyConfig(BaseModel):
    """Configuration for tidy data transformation."""
    
    # Core tidy dataset schema
    tidy_schema: Dict[str, str] = Field(default_factory=lambda: {
        "series_id": "Unique BLS series identifier",
        "date": "Observation date (first day of month)", 
        "year": "Year of observation",
        "month": "Month of observation (1-12, 13 for annual)",
        "period": "BLS period code (M01-M13)",
        "value": "Numeric observation value",
        "data_type": "Type of labor market measure",
        "industry": "Industry classification",
        "area": "Geographic area",
        "size_class": "Establishment size class",
        "seasonal_adjustment": "Seasonal adjustment status",
        "units": "Units of measurement",
        "footnotes": "Data footnotes and qualifiers",
        "is_preliminary": "Whether data is preliminary",
        "is_revised": "Whether data is revised",
        "value_suppressed": "Whether original value was suppressed"
    })
    
    # Primary key columns for uniqueness
    primary_key: List[str] = ["series_id", "date"]
    
    # Required columns that must be present
    required_columns: List[str] = ["series_id", "date", "value", "data_type"]
    
    # Data type mappings for human-readable names
    data_type_names: Dict[str, str] = Field(default_factory=lambda: {
        "JOL": "Job Openings",
        "HIR": "Hires",
        "QUR": "Quits", 
        "LDR": "Layoffs and Discharges",
        "OSR": "Other Separations",
        "TSR": "Total Separations"
    })
    
    # Industry code mappings (subset)
    industry_names: Dict[str, str] = Field(default_factory=lambda: {
        "000000": "Total Nonfarm",
        "100000": "Total Private",
        "200000": "Goods-Producing",
        "300000": "Private Service-Providing",
        "400000": "Government",
        "110000": "Mining and Logging",
        "200000": "Construction",
        "300000": "Manufacturing",
        "400000": "Trade, Transportation, and Utilities",
        "500000": "Information",
        "520000": "Financial Activities", 
        "540000": "Professional and Business Services",
        "600000": "Education and Health Services",
        "700000": "Leisure and Hospitality",
        "800000": "Other Services",
        "900000": "Federal Government",
        "920000": "State Government",
        "930000": "Local Government"
    })
    
    # Geographic area mappings
    area_names: Dict[str, str] = Field(default_factory=lambda: {
        "00000": "United States",
        "10000": "Northeast", 
        "20000": "South",
        "30000": "Midwest", 
        "40000": "West"
    })


class TidyTransformer:
    """Transforms cleaned BLS JOLTS data into tidy format."""
    
    def __init__(
        self, 
        config: Optional[TidyConfig] = None,
        lookup_tables: Optional[Dict[str, pd.DataFrame]] = None
    ):
        self.config = config or TidyConfig()
        self.lookup_tables = lookup_tables or {}
        self.transformation_log: List[Dict] = []
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def transform_to_tidy(
        self, 
        cleaned_data: pd.DataFrame,
        include_metadata: bool = True,
        validate_output: bool = True
    ) -> pd.DataFrame:
        """
        Transform cleaned BLS data into tidy format.
        
        Args:
            cleaned_data: Cleaned DataFrame from the cleaning module
            include_metadata: Whether to include metadata columns
            validate_output: Whether to validate the tidy output
            
        Returns:
            Tidy DataFrame following the specified schema
        """
        if cleaned_data.empty:
            logger.warning("Input data is empty")
            return pd.DataFrame()
        
        logger.info(f"Starting tidy transformation: {len(cleaned_data):,} input rows")
        
        # Start transformation
        tidy_df = cleaned_data.copy()
        
        # Step 1: Ensure required columns exist
        tidy_df = self._ensure_required_columns(tidy_df)
        
        # Step 2: Create standardized date and time columns
        tidy_df = self._standardize_temporal_columns(tidy_df)
        
        # Step 3: Add human-readable categorical variables
        tidy_df = self._add_categorical_variables(tidy_df)
        
        # Step 4: Create data quality flags
        tidy_df = self._add_quality_flags(tidy_df)
        
        # Step 5: Standardize value column and units
        tidy_df = self._standardize_values(tidy_df)
        
        # Step 6: Select and order final columns
        tidy_df = self._finalize_schema(tidy_df, include_metadata)
        
        # Step 7: Validate output if requested
        if validate_output:
            tidy_df = self._validate_tidy_output(tidy_df)
        
        logger.info(f"Completed tidy transformation: {len(tidy_df):,} output rows, {len(tidy_df.columns)} columns")
        
        return tidy_df
    
    def add_lookup_table(self, table_name: str, lookup_df: pd.DataFrame):
        """Add a lookup table for enriching the tidy data."""
        self.lookup_tables[table_name] = lookup_df
        logger.info(f"Added lookup table '{table_name}' with {len(lookup_df)} rows")
    
    def _ensure_required_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure all required columns are present."""
        result = df.copy()
        missing_cols = []
        
        # Check for required columns and create if missing
        if "series_id" not in result.columns and "series_ID" in result.columns:
            result["series_id"] = result["series_ID"]
        
        if "date" not in result.columns and "year" in result.columns and "period" in result.columns:
            result = self._create_date_from_year_period(result)
        
        if "value" not in result.columns:
            # Try to find a numeric column that might be the value
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                result["value"] = result[numeric_cols[0]]
                logger.warning(f"Using column '{numeric_cols[0]}' as value column")
            else:
                missing_cols.append("value")
        
        if "data_type" not in result.columns:
            if "series_id" in result.columns:
                result["data_type"] = self._extract_data_type_from_series_id(result["series_id"])
            else:
                missing_cols.append("data_type")
        
        if missing_cols:
            raise ValueError(f"Required columns missing and cannot be derived: {missing_cols}")
        
        self._log_transformation("ensure_required_columns", len(result), "Ensured required columns exist")
        
        return result
    
    def _standardize_temporal_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create standardized temporal columns."""
        result = df.copy()
        
        # Ensure date column is proper datetime
        if "date" in result.columns:
            result["date"] = pd.to_datetime(result["date"], errors="coerce")
        
        # Extract standard time components from date
        if "date" in result.columns and not result["date"].isnull().all():
            result["year"] = result["date"].dt.year
            result["month"] = result["date"].dt.month
            result["quarter"] = result["date"].dt.quarter
            result["year_month"] = result["date"].dt.strftime("%Y-%m")
            result["year_quarter"] = result["year"].astype(str) + "-Q" + result["quarter"].astype(str)
        
        # Standardize period column
        if "period" in result.columns:
            result["period"] = result["period"].astype(str).str.upper()
            
            # Create standardized period labels
            period_labels = {
                "M01": "January", "M02": "February", "M03": "March", "M04": "April",
                "M05": "May", "M06": "June", "M07": "July", "M08": "August", 
                "M09": "September", "M10": "October", "M11": "November", "M12": "December",
                "M13": "Annual Average", "A01": "Annual"
            }
            result["period_name"] = result["period"].map(period_labels).fillna("Unknown")
        
        self._log_transformation("standardize_temporal", len(result), "Standardized temporal columns")
        
        return result
    
    def _add_categorical_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add human-readable categorical variables."""
        result = df.copy()
        
        # Add data type names
        if "data_type_code" in result.columns:
            result["data_type"] = result["data_type_code"].map(self.config.data_type_names)
        elif "series_id" in result.columns:
            # Extract from series ID if not already done
            result["data_type_code"] = self._extract_data_type_code(result["series_id"])
            result["data_type"] = result["data_type_code"].map(self.config.data_type_names)
        
        # Add industry names
        if "industry_code" in result.columns:
            if "industry" in self.lookup_tables:
                industry_lookup = self.lookup_tables["industry"]
                result = result.merge(
                    industry_lookup[["industry_code", "industry_text"]],
                    on="industry_code", 
                    how="left"
                )
                result["industry"] = result["industry_text"]
            else:
                # Use built-in mappings
                result["industry"] = result["industry_code"].map(self.config.industry_names)
        
        # Add area names
        if "area_code" in result.columns:
            if "area" in self.lookup_tables:
                area_lookup = self.lookup_tables["area"]
                result = result.merge(
                    area_lookup[["area_code", "area_text"]],
                    on="area_code",
                    how="left"
                )
                result["area"] = result["area_text"]
            else:
                result["area"] = result["area_code"].map(self.config.area_names)
        
        # Add size class descriptions
        if "size_class_code" in result.columns:
            size_class_mapping = {
                "0": "All establishment sizes",
                "1": "1 to 9 employees",
                "2": "10 to 49 employees", 
                "3": "50 to 249 employees",
                "4": "250 to 999 employees",
                "5": "1,000 to 4,999 employees",
                "6": "5,000+ employees"
            }
            result["size_class"] = result["size_class_code"].map(size_class_mapping)
        
        # Add seasonal adjustment descriptions
        if "seasonal_code" in result.columns:
            seasonal_mapping = {"S": "Seasonally Adjusted", "U": "Not Seasonally Adjusted"}
            result["seasonal_adjustment"] = result["seasonal_code"].map(seasonal_mapping)
        
        self._log_transformation("add_categorical_vars", len(result), "Added categorical variables")
        
        return result
    
    def _add_quality_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add data quality and status flags."""
        result = df.copy()
        
        # Flag for missing values
        result["value_suppressed"] = result["value"].isnull()
        
        # Flag for zero values (unusual in labor market data)
        result["value_is_zero"] = result["value"] == 0
        
        # Flag for negative values (should be rare in JOLTS data)
        result["value_is_negative"] = result["value"] < 0
        
        # Preliminary data flag (from footnotes)
        if "footnotes" in result.columns:
            footnotes_str = result["footnotes"].astype(str).str.lower()
            result["is_preliminary"] = footnotes_str.str.contains("preliminary|prelim|p\\)", na=False)
            result["is_revised"] = footnotes_str.str.contains("revised|revision|r\\)", na=False)
        else:
            result["is_preliminary"] = False
            result["is_revised"] = False
        
        # Data completeness score (0-1)
        required_cols = ["value", "date", "data_type"]
        completeness_scores = []
        
        for _, row in result.iterrows():
            complete_count = sum(1 for col in required_cols if col in result.columns and pd.notna(row.get(col)))
            completeness_scores.append(complete_count / len(required_cols))
        
        result["data_completeness"] = completeness_scores
        
        self._log_transformation("add_quality_flags", len(result), "Added data quality flags")
        
        return result
    
    def _standardize_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize value column and add units information."""
        result = df.copy()
        
        # Ensure value is numeric
        result["value"] = pd.to_numeric(result["value"], errors="coerce")
        
        # Add units information
        if "units" not in result.columns:
            # JOLTS data is typically in thousands
            result["units"] = "Thousands"
            result["units_short"] = "K"
        
        # Add value in original scale (if units are thousands)
        if result["units"].str.contains("Thousand", na=False).any():
            result["value_full_scale"] = result["value"] * 1000
            result["value_millions"] = result["value"] / 1000
        
        # Add percentage change calculations (month-over-month, year-over-year)
        if "series_id" in result.columns and "date" in result.columns:
            result = self._add_percentage_changes(result)
        
        self._log_transformation("standardize_values", len(result), "Standardized value columns")
        
        return result
    
    def _finalize_schema(self, df: pd.DataFrame, include_metadata: bool) -> pd.DataFrame:
        """Select and order final columns according to tidy schema."""
        
        # Define core columns (always included)
        core_columns = [
            "series_id", "date", "year", "month", "period", "period_name",
            "value", "data_type", "industry", "area", "size_class", 
            "seasonal_adjustment", "units"
        ]
        
        # Define metadata columns (optional)
        metadata_columns = [
            "footnotes", "is_preliminary", "is_revised", "value_suppressed",
            "value_is_zero", "value_is_negative", "data_completeness",
            "data_type_code", "industry_code", "area_code", "size_class_code",
            "seasonal_code", "year_month", "year_quarter", "quarter"
        ]
        
        # Select columns that exist in the DataFrame
        selected_columns = []
        
        for col in core_columns:
            if col in df.columns:
                selected_columns.append(col)
        
        if include_metadata:
            for col in metadata_columns:
                if col in df.columns:
                    selected_columns.append(col)
        
        # Add any additional columns that might be useful
        extra_columns = [col for col in df.columns if col not in selected_columns 
                        and not col.endswith("_raw") and not col.startswith("value_")]
        
        if include_metadata:
            selected_columns.extend(extra_columns)
        
        result = df[selected_columns].copy()
        
        # Sort by logical order (series, then date)
        if "series_id" in result.columns and "date" in result.columns:
            result = result.sort_values(["series_id", "date"])
        
        # Reset index
        result = result.reset_index(drop=True)
        
        self._log_transformation("finalize_schema", len(result), f"Finalized schema with {len(selected_columns)} columns")
        
        return result
    
    def _validate_tidy_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate that the output meets tidy data principles."""
        validation_issues = []
        
        # Check that required columns exist
        missing_required = set(self.config.required_columns) - set(df.columns)
        if missing_required:
            validation_issues.append(f"Missing required columns: {missing_required}")
        
        # Check for duplicate primary keys
        if all(col in df.columns for col in self.config.primary_key):
            duplicates = df.duplicated(subset=self.config.primary_key).sum()
            if duplicates > 0:
                validation_issues.append(f"Found {duplicates} duplicate primary keys")
                # Remove duplicates, keeping first occurrence
                df = df.drop_duplicates(subset=self.config.primary_key, keep="first")
        
        # Check data types
        if "value" in df.columns and not pd.api.types.is_numeric_dtype(df["value"]):
            validation_issues.append("Value column is not numeric")
        
        if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
            validation_issues.append("Date column is not datetime")
        
        # Check for reasonable data ranges
        if "value" in df.columns:
            negative_values = (df["value"] < 0).sum()
            if negative_values > len(df) * 0.01:  # More than 1% negative values is suspicious
                validation_issues.append(f"High number of negative values: {negative_values}")
        
        if "year" in df.columns:
            year_range = df["year"].max() - df["year"].min()
            if year_range > 50:  # Unusually long time series
                validation_issues.append(f"Unusually long time series: {year_range} years")
        
        # Log validation results
        if validation_issues:
            logger.warning(f"Tidy validation issues: {validation_issues}")
        else:
            logger.info("Tidy validation passed")
        
        self._log_transformation("validate_output", len(df), f"Validation completed with {len(validation_issues)} issues")
        
        return df
    
    def _create_date_from_year_period(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create date column from year and period columns."""
        result = df.copy()
        
        def make_date(row):
            try:
                year = int(row["year"])
                period = str(row["period"]).upper()
                
                # Handle period codes
                if period in ["M13", "A01"]:  # Annual data
                    return pd.Timestamp(year, 12, 31)
                elif period.startswith("M") and len(period) == 3:
                    month = int(period[1:])
                    if 1 <= month <= 12:
                        return pd.Timestamp(year, month, 1)
                
                return pd.NaT
            except (ValueError, TypeError):
                return pd.NaT
        
        result["date"] = result.apply(make_date, axis=1)
        
        return result
    
    def _extract_data_type_from_series_id(self, series_ids: pd.Series) -> pd.Series:
        """Extract data type from BLS series ID."""
        def get_data_type(series_id):
            if pd.isna(series_id) or len(str(series_id)) < 20:
                return "Unknown"
            
            # JOLTS series ID: last 3 characters are data type
            data_type_code = str(series_id)[-3:]
            return self.config.data_type_names.get(data_type_code, f"Unknown ({data_type_code})")
        
        return series_ids.apply(get_data_type)
    
    def _extract_data_type_code(self, series_ids: pd.Series) -> pd.Series:
        """Extract data type code from BLS series ID.""" 
        def get_code(series_id):
            if pd.isna(series_id) or len(str(series_id)) < 20:
                return None
            return str(series_id)[-3:]
        
        return series_ids.apply(get_code)
    
    def _add_percentage_changes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add month-over-month and year-over-year percentage changes."""
        result = df.copy()
        
        # Sort by series and date for proper calculations
        result = result.sort_values(["series_id", "date"])
        
        # Calculate changes within each series
        def calculate_changes(group):
            group = group.copy()
            
            # Month-over-month change
            group["value_mom_change"] = group["value"].pct_change() * 100
            
            # Year-over-year change (12 periods)
            group["value_yoy_change"] = group["value"].pct_change(periods=12) * 100
            
            return group
        
        result = result.groupby("series_id").apply(calculate_changes).reset_index(drop=True)
        
        return result
    
    def _log_transformation(self, step_name: str, row_count: int, message: str):
        """Log transformation step."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "step": step_name,
            "row_count": row_count,
            "message": message
        }
        self.transformation_log.append(log_entry)
        logger.info(f"[{step_name}] {message} (rows: {row_count:,})")
    
    def export_tidy_data(
        self, 
        tidy_df: pd.DataFrame, 
        output_path: Union[str, Path],
        formats: List[str] = ["parquet", "csv"]
    ) -> Dict[str, Path]:
        """
        Export tidy data in multiple formats.
        
        Args:
            tidy_df: Tidy DataFrame to export
            output_path: Base output path (without extension)
            formats: List of formats to export ["parquet", "csv", "excel"]
            
        Returns:
            Dictionary mapping formats to file paths
        """
        output_path = Path(output_path)
        exported_files = {}
        
        for format_type in formats:
            if format_type == "parquet":
                file_path = output_path.with_suffix(".parquet")
                tidy_df.to_parquet(file_path, index=False)
                exported_files["parquet"] = file_path
                logger.info(f"Exported parquet: {file_path}")
                
            elif format_type == "csv":
                file_path = output_path.with_suffix(".csv")
                tidy_df.to_csv(file_path, index=False)
                exported_files["csv"] = file_path
                logger.info(f"Exported CSV: {file_path}")
                
            elif format_type == "excel":
                file_path = output_path.with_suffix(".xlsx")
                with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                    tidy_df.to_excel(writer, sheet_name="tidy_data", index=False)
                    
                    # Add data dictionary sheet
                    schema_df = pd.DataFrame([
                        {"column": col, "description": desc} 
                        for col, desc in self.config.tidy_schema.items()
                        if col in tidy_df.columns
                    ])
                    schema_df.to_excel(writer, sheet_name="data_dictionary", index=False)
                    
                exported_files["excel"] = file_path
                logger.info(f"Exported Excel: {file_path}")
        
        return exported_files
    
    def get_transformation_summary(self) -> Dict:
        """Generate summary of transformation operations."""
        return {
            "total_steps": len(self.transformation_log),
            "transformation_log": self.transformation_log,
            "schema_info": {
                "total_columns": len(self.config.tidy_schema),
                "required_columns": self.config.required_columns,
                "primary_key": self.config.primary_key
            }
        }