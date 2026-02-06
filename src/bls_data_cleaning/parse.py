"""
Parse module for BLS JOLTS data.

This module handles parsing of raw BLS data from various sources including
flat files, API responses, and Excel downloads. It deals with complex
formatting issues like multi-row headers, footnotes, and inconsistent
data representations.
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
from datetime import datetime
from pydantic import BaseModel


logger = logging.getLogger(__name__)


class ParseConfig(BaseModel):
    """Configuration for parsing operations."""
    
    # Column mapping for flat files
    flat_file_columns: Dict[str, List[str]] = {
        "data": ["series_id", "year", "period", "value", "footnote_codes"],
        "series": ["series_id", "seasonal", "industry_code", "state_code", 
                  "area_code", "sizeclass_code", "datatype_code", "series_title", 
                  "footnote_codes", "begin_year", "begin_period", "end_year", "end_period"],
        "industry": ["industry_code", "industry_text", "display_level", "selectable", "sort_sequence"],
        "datatype": ["datatype_code", "datatype_text"],
        "area": ["area_code", "area_text"],
        "state": ["state_code", "state_text"],
        "sizeclass": ["sizeclass_code", "sizeclass_text", "footnote_codes"]
    }
    
    # Patterns for cleaning data values
    value_patterns: Dict[str, str] = {
        "footnote_markers": r"[\(\)pPrRfF*]+$",  # Remove footnote markers like (p), (r), *, etc.
        "suppressed_values": r"^[—–\-]*$",  # Match various dash characters for suppressed data
        "non_numeric": r"[^\d.,\-+eE]",  # Remove non-numeric characters except basic math
        "thousand_separators": r"(?<!\d),(?=\d{3})"  # Comma thousands separators
    }
    
    # Period mapping for month codes
    period_mapping: Dict[str, str] = {
        "M01": "01", "M02": "02", "M03": "03", "M04": "04", 
        "M05": "05", "M06": "06", "M07": "07", "M08": "08",
        "M09": "09", "M10": "10", "M11": "11", "M12": "12",
        "M13": "13",  # Annual average
        "A01": "Annual"
    }


class BLSParser:
    """Parser for BLS JOLTS data from multiple source formats."""
    
    def __init__(self, config: Optional[ParseConfig] = None):
        self.config = config or ParseConfig()
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def parse_flat_file(
        self, 
        file_path: Union[str, Path], 
        file_type: str,
        encoding: str = "utf-8"
    ) -> pd.DataFrame:
        """
        Parse BLS flat file format into structured DataFrame.
        
        BLS flat files are tab-delimited with specific column structures
        that vary by file type. They often contain footnote codes and
        special formatting that needs cleaning.
        
        Args:
            file_path: Path to the flat file
            file_type: Type of file (data, series, industry, etc.)
            encoding: File encoding
            
        Returns:
            Parsed DataFrame with cleaned columns
            
        Raises:
            ValueError: If file_type is not supported
            FileNotFoundError: If file doesn't exist
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if file_type not in self.config.flat_file_columns:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        logger.info(f"Parsing {file_type} flat file: {file_path}")
        
        try:
            # Read tab-delimited file
            # BLS files sometimes have inconsistent delimiters and whitespace
            df = pd.read_csv(
                file_path,
                sep="\\t",
                header=None,
                encoding=encoding,
                dtype=str,  # Keep as strings initially for cleaning
                na_values=["", " ", "NA", "N.A.", "-", "—", "–"],
                keep_default_na=False
            )
            
            # Assign column names
            expected_cols = self.config.flat_file_columns[file_type]
            
            if len(df.columns) != len(expected_cols):
                logger.warning(
                    f"Column count mismatch for {file_type}: "
                    f"expected {len(expected_cols)}, got {len(df.columns)}"
                )
                # Adjust columns as needed
                if len(df.columns) < len(expected_cols):
                    # Add missing columns as NaN
                    for i in range(len(df.columns), len(expected_cols)):
                        df[i] = np.nan
                elif len(df.columns) > len(expected_cols):
                    # Drop extra columns
                    df = df.iloc[:, :len(expected_cols)]
            
            df.columns = expected_cols
            
            # Clean whitespace
            for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype(str).str.strip()
            
            # Apply specific cleaning based on file type
            if file_type == "data":
                df = self._clean_data_file(df)
            elif file_type == "series":
                df = self._clean_series_file(df)
            
            logger.info(f"Successfully parsed {file_type} file: {len(df):,} rows, {len(df.columns)} columns")
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to parse {file_type} file {file_path}: {e}")
            raise
    
    def parse_api_data(self, api_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Parse and consolidate API data from multiple series.
        
        Args:
            api_data: Dictionary mapping series names to DataFrames
            
        Returns:
            Consolidated DataFrame with all series data
        """
        logger.info("Parsing API data from multiple series...")
        
        consolidated_dfs = []
        
        for series_name, df in api_data.items():
            if df.empty:
                logger.warning(f"Skipping empty series: {series_name}")
                continue
                
            # Clean the DataFrame
            cleaned_df = df.copy()
            
            # Clean value column
            if "value" in cleaned_df.columns:
                cleaned_df["value_raw"] = cleaned_df["value"].copy()
                cleaned_df["value"] = self._clean_numeric_values(cleaned_df["value"])
            
            # Clean period information
            if "period" in cleaned_df.columns:
                cleaned_df["period_clean"] = self._clean_period_codes(cleaned_df["period"])
            
            # Add date columns
            if "year" in cleaned_df.columns and "period" in cleaned_df.columns:
                cleaned_df = self._add_date_columns(cleaned_df)
            
            consolidated_dfs.append(cleaned_df)
            logger.info(f"Cleaned {series_name}: {len(cleaned_df)} records")
        
        if not consolidated_dfs:
            logger.warning("No valid API data to consolidate")
            return pd.DataFrame()
        
        # Combine all series
        result = pd.concat(consolidated_dfs, ignore_index=True)
        logger.info(f"Consolidated API data: {len(result):,} total records")
        
        return result
    
    def parse_excel_file(self, file_path: Union[str, Path]) -> Dict[str, pd.DataFrame]:
        """
        Parse Excel file downloaded from BLS.
        
        BLS Excel files often have complex formatting with:
        - Multiple worksheets
        - Multi-row headers
        - Merged cells
        - Footnotes embedded in data
        
        Args:
            file_path: Path to Excel file
            
        Returns:
            Dictionary mapping sheet names to cleaned DataFrames
        """
        file_path = Path(file_path)
        logger.info(f"Parsing Excel file: {file_path}")
        
        if not file_path.exists():
            raise FileNotFoundError(f"Excel file not found: {file_path}")
        
        try:
            # Read all sheets
            excel_data = pd.read_excel(file_path, sheet_name=None, header=None)
            
            parsed_sheets = {}
            
            for sheet_name, df in excel_data.items():
                logger.info(f"Processing sheet: {sheet_name}")
                
                # Clean sheet data
                cleaned_df = self._clean_excel_sheet(df, sheet_name)
                
                if not cleaned_df.empty:
                    parsed_sheets[sheet_name] = cleaned_df
                    logger.info(f"Parsed sheet {sheet_name}: {len(cleaned_df)} rows")
                else:
                    logger.warning(f"Sheet {sheet_name} is empty or could not be parsed")
            
            return parsed_sheets
            
        except Exception as e:
            logger.error(f"Failed to parse Excel file {file_path}: {e}")
            raise
    
    def _clean_data_file(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean the main JOLTS data file."""
        cleaned = df.copy()
        
        # Clean value column
        if "value" in cleaned.columns:
            cleaned["value_raw"] = cleaned["value"].copy()
            cleaned["value"] = self._clean_numeric_values(cleaned["value"])
        
        # Clean year column
        if "year" in cleaned.columns:
            cleaned["year"] = pd.to_numeric(cleaned["year"], errors="coerce")
        
        # Clean period codes
        if "period" in cleaned.columns:
            cleaned["period_clean"] = self._clean_period_codes(cleaned["period"])
        
        # Add date columns
        cleaned = self._add_date_columns(cleaned)
        
        return cleaned
    
    def _clean_series_file(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean the series metadata file."""
        cleaned = df.copy()
        
        # Clean year columns
        for year_col in ["begin_year", "end_year"]:
            if year_col in cleaned.columns:
                cleaned[year_col] = pd.to_numeric(cleaned[year_col], errors="coerce")
        
        # Clean period columns
        for period_col in ["begin_period", "end_period"]:
            if period_col in cleaned.columns:
                cleaned[f"{period_col}_clean"] = self._clean_period_codes(cleaned[period_col])
        
        return cleaned
    
    def _clean_excel_sheet(self, df: pd.DataFrame, sheet_name: str) -> pd.DataFrame:
        """
        Clean an individual Excel sheet with BLS formatting.
        
        This handles common BLS Excel formatting issues:
        - Multi-row headers
        - Merged cells
        - Footnotes in data
        """
        if df.empty:
            return df
        
        # Convert to string for initial processing
        df = df.astype(str)
        
        # Find the actual data start (skip title rows)
        data_start_row = self._find_data_start_row(df)
        
        if data_start_row is None:
            logger.warning(f"Could not find data start in sheet {sheet_name}")
            return pd.DataFrame()
        
        # Extract data portion
        data_df = df.iloc[data_start_row:].copy()
        
        # Create column names from header rows
        if data_start_row > 0:
            header_rows = df.iloc[:data_start_row]
            columns = self._create_column_names_from_headers(header_rows)
            if len(columns) == len(data_df.columns):
                data_df.columns = columns
        
        # Clean the data
        for col in data_df.columns:
            if col and not col.startswith("Unnamed"):
                data_df[col] = self._clean_excel_column(data_df[col])
        
        # Remove empty rows
        data_df = data_df.dropna(how="all")
        
        return data_df
    
    def _clean_numeric_values(self, series: pd.Series) -> pd.Series:
        """
        Clean numeric values with various BLS formatting issues.
        
        Handles:
        - Footnote markers: (p), (r), *, etc.
        - Suppressed values: -, —, (S)
        - Thousand separators: commas
        - Leading/trailing whitespace
        """
        if series.empty:
            return series
        
        cleaned = series.astype(str).copy()
        
        # Remove footnote markers
        cleaned = cleaned.str.replace(
            self.config.value_patterns["footnote_markers"], "", regex=True
        )
        
        # Handle suppressed values (convert to NaN)
        suppressed_mask = cleaned.str.match(
            self.config.value_patterns["suppressed_values"], na=False
        )
        cleaned.loc[suppressed_mask] = np.nan
        
        # Remove thousand separators
        cleaned = cleaned.str.replace(",", "")
        
        # Remove any remaining non-numeric characters (except decimal point, minus)
        cleaned = cleaned.str.replace(
            self.config.value_patterns["non_numeric"], "", regex=True
        )
        
        # Convert to numeric
        result = pd.to_numeric(cleaned, errors="coerce")
        
        return result
    
    def _clean_period_codes(self, series: pd.Series) -> pd.Series:
        """Clean BLS period codes (M01, M02, etc.) to standard format."""
        if series.empty:
            return series
        
        cleaned = series.astype(str).str.upper().str.strip()
        
        # Map known period codes
        mapped = cleaned.map(self.config.period_mapping)
        
        # Keep original if no mapping found
        result = mapped.fillna(cleaned)
        
        return result
    
    def _add_date_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add standardized date columns based on year and period."""
        if "year" not in df.columns or "period" not in df.columns:
            return df
        
        result = df.copy()
        
        # Create period_clean if it doesn't exist
        if "period_clean" not in result.columns:
            result["period_clean"] = self._clean_period_codes(result["period"])
        
        # Create date column for monthly data
        def create_date(row):
            try:
                year = int(row["year"])
                period = str(row["period_clean"])
                
                if period in ["13", "Annual"]:
                    # Annual data - use December 31
                    return pd.Timestamp(year, 12, 31)
                elif period.isdigit() and 1 <= int(period) <= 12:
                    # Monthly data
                    return pd.Timestamp(year, int(period), 1)
                else:
                    return pd.NaT
            except (ValueError, TypeError):
                return pd.NaT
        
        result["date"] = result.apply(create_date, axis=1)
        
        # Add year-month string for easier grouping
        result["year_month"] = result["date"].dt.strftime("%Y-%m")
        
        return result
    
    def _find_data_start_row(self, df: pd.DataFrame) -> Optional[int]:
        """Find the row where actual data starts in Excel sheet."""
        # Look for patterns that indicate data rows
        # Usually after headers containing terms like "Year", "Month", etc.
        
        for idx, row in df.iterrows():
            row_str = " ".join(row.astype(str).str.lower())
            
            # Skip obvious title/header rows
            if any(term in row_str for term in ["bureau", "labor", "statistics", "table", "note"]):
                continue
                
            # Look for year-like data in first few columns
            first_vals = row.iloc[:3].astype(str)
            if any(val.isdigit() and 1990 <= int(val) <= 2030 for val in first_vals if val.isdigit()):
                return idx
        
        # Fallback - assume data starts after row 5
        return min(5, len(df) - 1) if len(df) > 5 else 0
    
    def _create_column_names_from_headers(self, header_rows: pd.DataFrame) -> List[str]:
        """Create meaningful column names from multi-row headers."""
        if header_rows.empty:
            return []
        
        columns = []
        
        for col_idx in range(len(header_rows.columns)):
            # Combine non-empty values from all header rows for this column
            col_parts = []
            for row_idx in range(len(header_rows)):
                val = str(header_rows.iloc[row_idx, col_idx])
                if val and val not in ["nan", "None", ""]:
                    col_parts.append(val)
            
            # Create column name
            if col_parts:
                col_name = "_".join(col_parts).lower()
                # Clean up the name
                col_name = re.sub(r"[^a-zA-Z0-9_]", "_", col_name)
                col_name = re.sub(r"_+", "_", col_name).strip("_")
                columns.append(col_name)
            else:
                columns.append(f"column_{col_idx}")
        
        return columns
    
    def _clean_excel_column(self, series: pd.Series) -> pd.Series:
        """Clean a single Excel column."""
        if series.empty:
            return series
        
        cleaned = series.astype(str)
        
        # Try to detect if it's numeric data
        sample_vals = cleaned.dropna().head(10)
        is_numeric = sample_vals.str.contains(r"^[\\d.,\\-+()\s*pPrRfF]+$", na=False).any()
        
        if is_numeric:
            return self._clean_numeric_values(cleaned)
        else:
            # Text column - just clean whitespace
            return cleaned.str.strip()
    
    def get_parse_summary(self, df: pd.DataFrame, source_type: str) -> Dict:
        """Generate summary statistics for parsed data."""
        summary = {
            "source_type": source_type,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": list(df.columns),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
            "parse_timestamp": datetime.now().isoformat()
        }
        
        # Add column-specific info
        if "value" in df.columns:
            value_col = df["value"]
            summary["value_statistics"] = {
                "count": value_col.count(),
                "null_count": value_col.isnull().sum(),
                "min": value_col.min() if value_col.count() > 0 else None,
                "max": value_col.max() if value_col.count() > 0 else None,
                "mean": value_col.mean() if value_col.count() > 0 else None
            }
        
        if "year" in df.columns:
            years = df["year"].dropna().unique()
            summary["year_range"] = {
                "min_year": int(min(years)) if len(years) > 0 else None,
                "max_year": int(max(years)) if len(years) > 0 else None,
                "year_count": len(years)
            }
        
        return summary