"""
Clean module for BLS JOLTS data normalization.

This module handles comprehensive data cleaning including column name
standardization, data type coercion, handling missing values, and
resolving inconsistencies in the parsed BLS data.
"""

import logging
import re
from typing import Dict, List, Optional, Set, Tuple, Union
import pandas as pd
import numpy as np
from datetime import datetime
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


class CleaningConfig(BaseModel):
    """Configuration for data cleaning operations."""
    
    # Standard column name mappings
    column_mappings: Dict[str, str] = Field(default_factory=lambda: {
        "series_id": "series_id",
        "seriesID": "series_id", 
        "series_ID": "series_id",
        "year": "year",
        "period": "period",
        "periodName": "period_name",
        "period_name": "period_name",
        "value": "value",
        "footnotes": "footnotes",
        "footnote_codes": "footnote_codes",
        "series_title": "series_title",
        "series_name": "series_name",
        "units": "units",
        "units_short": "units_short",
        "seasonal": "seasonal_adjustment",
        "industry_code": "industry_code",
        "state_code": "state_code",
        "area_code": "area_code",
        "sizeclass_code": "size_class_code",
        "datatype_code": "data_type_code"
    })
    
    # Required columns for tidy dataset
    required_columns: List[str] = [
        "series_id", "year", "period", "value", "date"
    ]
    
    # Data type specifications
    column_dtypes: Dict[str, str] = Field(default_factory=lambda: {
        "series_id": "string",
        "year": "int64",
        "period": "string",
        "period_name": "string", 
        "value": "float64",
        "footnotes": "string",
        "footnote_codes": "string",
        "series_title": "string",
        "series_name": "string",
        "units": "string",
        "units_short": "string",
        "seasonal_adjustment": "string",
        "industry_code": "string",
        "state_code": "string",
        "area_code": "string",
        "size_class_code": "string",
        "data_type_code": "string",
        "date": "datetime64[ns]",
        "year_month": "string"
    })
    
    # Values to treat as missing
    missing_value_indicators: Set[str] = Field(default_factory=lambda: {
        "", " ", "N.A.", "NA", "n.a.", "na", "-", "—", "–", "(S)", 
        "NULL", "null", "None", "none", "NaN", "nan", "#N/A"
    })
    
    # BLS seasonal adjustment codes
    seasonal_adjustment_mapping: Dict[str, str] = Field(default_factory=lambda: {
        "S": "seasonally_adjusted",
        "U": "not_seasonally_adjusted"
    })
    
    # BLS data type codes for JOLTS
    data_type_mapping: Dict[str, str] = Field(default_factory=lambda: {
        "JOL": "job_openings",
        "HIR": "hires", 
        "QUR": "quits",
        "LDR": "layoffs_discharges",
        "OSR": "other_separations",
        "TSR": "total_separations"
    })


class DataCleaner:
    """Comprehensive data cleaner for BLS JOLTS data."""
    
    def __init__(self, config: Optional[CleaningConfig] = None):
        self.config = config or CleaningConfig()
        self.cleaning_log: List[Dict] = []
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def clean_dataset(self, df: pd.DataFrame, dataset_name: str = "unknown") -> pd.DataFrame:
        """
        Perform comprehensive cleaning of a BLS dataset.
        
        Args:
            df: Raw DataFrame to clean
            dataset_name: Name for logging purposes
            
        Returns:
            Cleaned DataFrame with standardized structure
        """
        if df.empty:
            logger.warning(f"Dataset {dataset_name} is empty")
            return df
        
        logger.info(f"Starting comprehensive cleaning of {dataset_name} dataset: {len(df):,} rows")
        
        # Start with a copy
        cleaned = df.copy()
        
        # Track cleaning steps
        original_shape = cleaned.shape
        self._log_step("initial", dataset_name, cleaned.shape, "Starting cleaning process")
        
        # Step 1: Clean column names
        cleaned = self._standardize_column_names(cleaned, dataset_name)
        
        # Step 2: Handle missing values
        cleaned = self._handle_missing_values(cleaned, dataset_name)
        
        # Step 3: Clean and validate data types
        cleaned = self._clean_data_types(cleaned, dataset_name)
        
        # Step 4: Clean specific columns
        cleaned = self._clean_series_identifiers(cleaned, dataset_name)
        cleaned = self._clean_temporal_data(cleaned, dataset_name)
        cleaned = self._clean_numeric_values(cleaned, dataset_name)
        cleaned = self._clean_text_columns(cleaned, dataset_name)
        
        # Step 5: Add derived columns
        cleaned = self._add_derived_columns(cleaned, dataset_name)
        
        # Step 6: Remove duplicates and invalid records
        cleaned = self._remove_duplicates(cleaned, dataset_name)
        cleaned = self._remove_invalid_records(cleaned, dataset_name)
        
        # Step 7: Final validation
        cleaned = self._validate_cleaned_data(cleaned, dataset_name)
        
        final_shape = cleaned.shape
        rows_removed = original_shape[0] - final_shape[0]
        cols_changed = final_shape[1] - original_shape[1]
        
        logger.info(
            f"Completed cleaning {dataset_name}: {final_shape[0]:,} rows ({rows_removed:,} removed), "
            f"{final_shape[1]} columns ({cols_changed:+d} changed)"
        )
        
        return cleaned
    
    def _standardize_column_names(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Standardize column names to snake_case and apply mappings."""
        original_columns = list(df.columns)
        
        # Apply explicit mappings first
        renamed_columns = {}
        for old_col in df.columns:
            if old_col in self.config.column_mappings:
                renamed_columns[old_col] = self.config.column_mappings[old_col]
            else:
                # Convert to snake_case
                new_name = self._to_snake_case(str(old_col))
                renamed_columns[old_col] = new_name
        
        cleaned = df.rename(columns=renamed_columns)
        
        # Log column changes
        changed_cols = [f"{old} -> {new}" for old, new in renamed_columns.items() if old != new]
        if changed_cols:
            self._log_step(
                "column_rename", dataset_name, cleaned.shape,
                f"Renamed {len(changed_cols)} columns: {changed_cols[:5]}"
            )
        
        return cleaned
    
    def _handle_missing_values(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Standardize handling of missing values across all columns."""
        cleaned = df.copy()
        missing_counts = {}
        
        for column in cleaned.columns:
            # Count original missing values
            original_nulls = cleaned[column].isnull().sum()
            
            # Convert string representations of missing to actual NaN
            if cleaned[column].dtype == 'object':
                mask = cleaned[column].astype(str).str.strip().isin(self.config.missing_value_indicators)
                cleaned.loc[mask, column] = np.nan
            
            # Count new missing values
            new_nulls = cleaned[column].isnull().sum()
            if new_nulls != original_nulls:
                missing_counts[column] = {"original": original_nulls, "new": new_nulls}
        
        if missing_counts:
            self._log_step(
                "missing_values", dataset_name, cleaned.shape,
                f"Standardized missing values in {len(missing_counts)} columns"
            )
        
        return cleaned
    
    def _clean_data_types(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Clean and convert data types according to specifications."""
        cleaned = df.copy()
        conversion_log = {}
        
        for column, target_dtype in self.config.column_dtypes.items():
            if column not in cleaned.columns:
                continue
                
            original_dtype = str(cleaned[column].dtype)
            
            try:
                if target_dtype == "string":
                    cleaned[column] = cleaned[column].astype("string")
                elif target_dtype == "int64":
                    # Handle potential float->int conversion
                    cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
                    cleaned[column] = cleaned[column].astype("Int64")  # Nullable integer
                elif target_dtype == "float64":
                    cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
                elif target_dtype == "datetime64[ns]":
                    cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")
                
                new_dtype = str(cleaned[column].dtype)
                if new_dtype != original_dtype:
                    conversion_log[column] = f"{original_dtype} -> {new_dtype}"
                    
            except Exception as e:
                logger.warning(f"Failed to convert {column} to {target_dtype}: {e}")
        
        if conversion_log:
            self._log_step(
                "dtype_conversion", dataset_name, cleaned.shape,
                f"Converted data types for {len(conversion_log)} columns"
            )
        
        return cleaned
    
    def _clean_series_identifiers(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Clean and validate BLS series identifiers."""
        if "series_id" not in df.columns:
            return df
        
        cleaned = df.copy()
        original_count = len(cleaned)
        
        # Clean series IDs (remove whitespace, ensure uppercase)
        cleaned["series_id"] = cleaned["series_id"].astype(str).str.strip().str.upper()
        
        # Validate BLS JOLTS series ID format (starts with JT)
        valid_series_mask = cleaned["series_id"].str.match(r"^JT[S]?[0-9A-Z]{15,20}$", na=False)
        invalid_series = cleaned[~valid_series_mask]["series_id"].unique()
        
        if len(invalid_series) > 0:
            logger.warning(f"Found {len(invalid_series)} invalid series IDs in {dataset_name}")
            # Keep them but flag for review
            cleaned["series_id_valid"] = valid_series_mask
        
        # Extract components from series ID for JOLTS data
        cleaned = self._extract_series_components(cleaned)
        
        self._log_step(
            "series_id_cleaning", dataset_name, cleaned.shape,
            f"Cleaned series identifiers, found {len(invalid_series)} invalid IDs"
        )
        
        return cleaned
    
    def _clean_temporal_data(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Clean year, period, and date columns."""
        cleaned = df.copy()
        
        # Clean year column
        if "year" in cleaned.columns:
            original_years = cleaned["year"].nunique()
            cleaned["year"] = pd.to_numeric(cleaned["year"], errors="coerce")
            
            # Validate reasonable year range (1990-2030)
            year_mask = (cleaned["year"] >= 1990) & (cleaned["year"] <= 2030)
            invalid_years = cleaned[~year_mask]["year"].dropna().unique()
            
            if len(invalid_years) > 0:
                logger.warning(f"Found {len(invalid_years)} invalid years: {invalid_years}")
        
        # Clean period column
        if "period" in cleaned.columns:
            cleaned["period"] = cleaned["period"].astype(str).str.strip().str.upper()
            
            # Standardize period codes
            period_mapping = {
                "M01": "01", "M02": "02", "M03": "03", "M04": "04",
                "M05": "05", "M06": "06", "M07": "07", "M08": "08",
                "M09": "09", "M10": "10", "M11": "11", "M12": "12",
                "M13": "13"  # Annual average
            }
            
            cleaned["period_standardized"] = cleaned["period"].map(period_mapping).fillna(cleaned["period"])
        
        # Create/validate date column
        if "year" in cleaned.columns and "period" in cleaned.columns:
            cleaned = self._create_date_column(cleaned)
        
        self._log_step(
            "temporal_cleaning", dataset_name, cleaned.shape,
            "Cleaned temporal data (year, period, date)"
        )
        
        return cleaned
    
    def _clean_numeric_values(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Clean numeric value columns with BLS-specific formatting."""
        if "value" not in df.columns:
            return df
        
        cleaned = df.copy()
        
        # Store original values for audit trail
        cleaned["value_raw"] = cleaned["value"].astype(str)
        
        # Convert to string for cleaning
        values = cleaned["value"].astype(str)
        
        # Remove footnote markers and formatting
        values = values.str.replace(r"[\\(\\)pPrRfF*]+$", "", regex=True)  # Footnote markers
        values = values.str.replace(",", "")  # Thousand separators
        values = values.str.strip()
        
        # Handle suppressed values (convert to NaN)
        suppressed_patterns = ["-", "—", "–", "(S)", "N.A."]
        for pattern in suppressed_patterns:
            values = values.replace(pattern, np.nan)
        
        # Convert to numeric
        cleaned["value"] = pd.to_numeric(values, errors="coerce")
        
        # Log conversion statistics
        conversion_stats = {
            "total_values": len(cleaned),
            "numeric_values": cleaned["value"].count(),
            "null_values": cleaned["value"].isnull().sum(),
            "zero_values": (cleaned["value"] == 0).sum(),
            "negative_values": (cleaned["value"] < 0).sum()
        }
        
        self._log_step(
            "numeric_cleaning", dataset_name, cleaned.shape,
            f"Cleaned numeric values: {conversion_stats}"
        )
        
        return cleaned
    
    def _clean_text_columns(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Clean text columns (footnotes, titles, descriptions)."""
        cleaned = df.copy()
        text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
        
        for column in text_columns:
            if column in ["value_raw", "series_id"]:  # Skip these special columns
                continue
                
            # Basic text cleaning
            cleaned[column] = cleaned[column].astype(str)
            cleaned[column] = cleaned[column].str.strip()
            
            # Replace empty strings with NaN
            empty_mask = cleaned[column].isin(["", "nan", "None"])
            cleaned.loc[empty_mask, column] = np.nan
            
            # Clean footnotes specifically
            if "footnote" in column.lower():
                cleaned[column] = self._clean_footnotes(cleaned[column])
        
        self._log_step(
            "text_cleaning", dataset_name, cleaned.shape,
            f"Cleaned {len(text_columns)} text columns"
        )
        
        return cleaned
    
    def _add_derived_columns(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Add useful derived columns."""
        cleaned = df.copy()
        added_columns = []
        
        # Add human-readable data type from series ID
        if "series_id" in cleaned.columns:
            cleaned["data_type_name"] = self._extract_data_type_name(cleaned["series_id"])
            added_columns.append("data_type_name")
        
        # Add seasonal adjustment description
        if "seasonal_adjustment" in cleaned.columns:
            cleaned["seasonal_adjustment_name"] = cleaned["seasonal_adjustment"].map(
                self.config.seasonal_adjustment_mapping
            )
            added_columns.append("seasonal_adjustment_name")
        
        # Add value flags
        if "value" in cleaned.columns:
            cleaned["value_is_null"] = cleaned["value"].isnull()
            cleaned["value_is_zero"] = cleaned["value"] == 0
            cleaned["value_is_negative"] = cleaned["value"] < 0
            added_columns.extend(["value_is_null", "value_is_zero", "value_is_negative"])
        
        # Add quarter information if we have dates
        if "date" in cleaned.columns:
            cleaned["quarter"] = cleaned["date"].dt.quarter
            cleaned["year_quarter"] = (
                cleaned["year"].astype(str) + "-Q" + cleaned["quarter"].astype(str)
            )
            added_columns.extend(["quarter", "year_quarter"])
        
        if added_columns:
            self._log_step(
                "derived_columns", dataset_name, cleaned.shape,
                f"Added {len(added_columns)} derived columns: {added_columns}"
            )
        
        return cleaned
    
    def _remove_duplicates(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Remove duplicate records based on key columns."""
        if df.empty:
            return df
        
        cleaned = df.copy()
        original_count = len(cleaned)
        
        # Define key columns for duplicate detection
        key_columns = ["series_id", "year", "period"]
        existing_key_columns = [col for col in key_columns if col in cleaned.columns]
        
        if existing_key_columns:
            # Remove exact duplicates first
            cleaned = cleaned.drop_duplicates()
            exact_dups_removed = original_count - len(cleaned)
            
            # Remove duplicates based on key columns (keep first occurrence)
            before_key_dedup = len(cleaned)
            cleaned = cleaned.drop_duplicates(subset=existing_key_columns, keep="first")
            key_dups_removed = before_key_dedup - len(cleaned)
            
            total_removed = original_count - len(cleaned)
            
            if total_removed > 0:
                self._log_step(
                    "duplicate_removal", dataset_name, cleaned.shape,
                    f"Removed {total_removed} duplicates ({exact_dups_removed} exact, {key_dups_removed} key-based)"
                )
        
        return cleaned
    
    def _remove_invalid_records(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Remove records that fail basic validation checks."""
        if df.empty:
            return df
        
        cleaned = df.copy()
        original_count = len(cleaned)
        removal_reasons = {}
        
        # Remove records with invalid required columns
        for req_col in self.config.required_columns:
            if req_col in cleaned.columns:
                null_mask = cleaned[req_col].isnull()
                if null_mask.any():
                    removal_reasons[f"missing_{req_col}"] = null_mask.sum()
                    cleaned = cleaned[~null_mask]
        
        # Remove records with invalid years
        if "year" in cleaned.columns:
            invalid_year_mask = (cleaned["year"] < 1990) | (cleaned["year"] > 2030)
            if invalid_year_mask.any():
                removal_reasons["invalid_year"] = invalid_year_mask.sum()
                cleaned = cleaned[~invalid_year_mask]
        
        total_removed = original_count - len(cleaned)
        
        if total_removed > 0:
            self._log_step(
                "invalid_removal", dataset_name, cleaned.shape,
                f"Removed {total_removed} invalid records: {removal_reasons}"
            )
        
        return cleaned
    
    def _validate_cleaned_data(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Perform final validation of cleaned data."""
        validation_issues = []
        
        # Check required columns
        missing_required = set(self.config.required_columns) - set(df.columns)
        if missing_required:
            validation_issues.append(f"Missing required columns: {missing_required}")
        
        # Check data completeness
        if "value" in df.columns:
            null_percentage = (df["value"].isnull().sum() / len(df)) * 100
            if null_percentage > 50:
                validation_issues.append(f"High null percentage in values: {null_percentage:.1f}%")
        
        # Check temporal coverage
        if "year" in df.columns and len(df) > 0:
            year_range = df["year"].max() - df["year"].min()
            if pd.notna(year_range) and year_range < 2:
                validation_issues.append(f"Limited temporal coverage: {year_range} years")
        
        if validation_issues:
            logger.warning(f"Validation issues in {dataset_name}: {validation_issues}")
        else:
            logger.info(f"Data validation passed for {dataset_name}")
        
        self._log_step(
            "validation", dataset_name, df.shape,
            f"Validation completed: {len(validation_issues)} issues found"
        )
        
        return df
    
    def _to_snake_case(self, text: str) -> str:
        """Convert text to snake_case."""
        # Replace spaces and special characters with underscores
        text = re.sub(r"[\\s\\-\\.]+", "_", text)
        
        # Insert underscore before uppercase letters (camelCase -> snake_case)
        text = re.sub(r"(?<!^)(?=[A-Z])", "_", text)
        
        # Convert to lowercase and clean up
        text = text.lower()
        text = re.sub(r"_+", "_", text)  # Multiple underscores -> single
        text = text.strip("_")  # Remove leading/trailing underscores
        
        return text
    
    def _extract_series_components(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract components from BLS JOLTS series IDs."""
        if "series_id" not in df.columns:
            return df
        
        cleaned = df.copy()
        
        # JOLTS series ID format: JTSSSSSSSSSSSSSSSDD
        # JT + seasonal(1) + industry(6) + state(2) + area(5) + sizeclass(1) + datatype(3)
        
        def extract_components(series_id):
            if pd.isna(series_id) or len(str(series_id)) < 18:
                return pd.Series({
                    "seasonal_code": None,
                    "industry_code": None,
                    "state_code": None,
                    "area_code": None,
                    "size_class_code": None,
                    "data_type_code": None
                })
            
            s = str(series_id)
            return pd.Series({
                "seasonal_code": s[2:3],
                "industry_code": s[3:9],
                "state_code": s[9:11],
                "area_code": s[11:16],
                "size_class_code": s[16:17],
                "data_type_code": s[17:20]
            })
        
        components = cleaned["series_id"].apply(extract_components)
        cleaned = pd.concat([cleaned, components], axis=1)
        
        return cleaned
    
    def _create_date_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create standardized date column from year and period."""
        cleaned = df.copy()
        
        def make_date(row):
            try:
                year = int(row["year"])
                period = str(row.get("period_standardized", row.get("period", "")))
                
                if period == "13":  # Annual average
                    return pd.Timestamp(year, 12, 31)
                elif period.isdigit() and 1 <= int(period) <= 12:
                    return pd.Timestamp(year, int(period), 1)
                else:
                    return pd.NaT
            except (ValueError, TypeError):
                return pd.NaT
        
        cleaned["date"] = cleaned.apply(make_date, axis=1)
        cleaned["year_month"] = cleaned["date"].dt.strftime("%Y-%m")
        
        return cleaned
    
    def _clean_footnotes(self, series: pd.Series) -> pd.Series:
        """Clean footnote text."""
        if series.empty:
            return series
        
        cleaned = series.astype(str)
        
        # Remove common footnote prefixes
        cleaned = cleaned.str.replace(r"^[\\(\\)\\[\\]\\d+\\.\\s]*", "", regex=True)
        
        # Standardize common footnote text
        footnote_mappings = {
            "preliminary": "Preliminary data",
            "revised": "Revised data", 
            "not available": "Not available",
            "suppressed": "Data suppressed"
        }
        
        for old, new in footnote_mappings.items():
            cleaned = cleaned.str.replace(old, new, case=False)
        
        return cleaned
    
    def _extract_data_type_name(self, series_ids: pd.Series) -> pd.Series:
        """Extract human-readable data type names from series IDs."""
        def get_data_type_name(series_id):
            if pd.isna(series_id) or len(str(series_id)) < 20:
                return "Unknown"
            
            data_type_code = str(series_id)[17:20]
            return self.config.data_type_mapping.get(data_type_code, f"Unknown ({data_type_code})")
        
        return series_ids.apply(get_data_type_name)
    
    def _log_step(self, step_name: str, dataset_name: str, shape: Tuple[int, int], message: str):
        """Log a cleaning step for audit trail."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "step": step_name,
            "dataset": dataset_name,
            "rows": shape[0],
            "columns": shape[1],
            "message": message
        }
        self.cleaning_log.append(log_entry)
        logger.info(f"[{step_name}] {dataset_name}: {message}")
    
    def get_cleaning_summary(self) -> Dict:
        """Generate summary of all cleaning operations."""
        if not self.cleaning_log:
            return {"message": "No cleaning operations logged"}
        
        summary = {
            "total_steps": len(self.cleaning_log),
            "datasets_processed": list(set(entry["dataset"] for entry in self.cleaning_log)),
            "cleaning_steps": list(set(entry["step"] for entry in self.cleaning_log)),
            "log_entries": self.cleaning_log
        }
        
        return summary