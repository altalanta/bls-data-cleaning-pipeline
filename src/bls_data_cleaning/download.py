"""
Download module for BLS JOLTS data.

This module handles programmatic downloading of Bureau of Labor Statistics
Job Openings and Labor Turnover Survey (JOLTS) data from the BLS API and
flat file downloads.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union
import requests
import pandas as pd
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


class BLSAPIConfig(BaseModel):
    """Configuration for BLS API requests."""
    
    base_url: str = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
    headers: Dict[str, str] = Field(default_factory=lambda: {
        "User-Agent": "BLS-Data-Cleaning-Pipeline/1.0",
        "Accept": "application/json"
    })
    timeout: int = 30
    rate_limit_delay: float = 0.5


class JOLTSSeriesConfig(BaseModel):
    """Configuration for JOLTS data series selection."""
    
    # Key JOLTS series IDs for different data elements
    series_mapping: Dict[str, str] = Field(default_factory=lambda: {
        "job_openings_total": "JTS00000000000000JOL",
        "hires_total": "JTS00000000000000HIR", 
        "quits_total": "JTS00000000000000QUR",
        "layoffs_total": "JTS00000000000000LDR",
        "other_separations_total": "JTS00000000000000OSR",
        "total_separations": "JTS00000000000000TSR",
        # Industry breakdowns - Construction
        "job_openings_construction": "JTS23000000000000JOL",
        "hires_construction": "JTS23000000000000HIR",
        # Industry breakdowns - Professional and business services  
        "job_openings_prof_business": "JTS54000000000000JOL",
        "hires_prof_business": "JTS54000000000000HIR",
        # Size class breakdowns - Small establishments
        "job_openings_small": "JTS00000000000010JOL",
        "hires_small": "JTS00000000000010HIR",
    })
    
    start_year: int = 2019
    end_year: int = 2024


class BLSDownloader:
    """Downloads and manages BLS JOLTS data from multiple sources."""
    
    def __init__(
        self, 
        raw_data_path: Union[str, Path], 
        api_config: Optional[BLSAPIConfig] = None,
        series_config: Optional[JOLTSSeriesConfig] = None
    ):
        self.raw_data_path = Path(raw_data_path)
        self.raw_data_path.mkdir(parents=True, exist_ok=True)
        self.api_config = api_config or BLSAPIConfig()
        self.series_config = series_config or JOLTSSeriesConfig()
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
    def download_api_data(self, save_raw: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Download JOLTS data via BLS API for selected series.
        
        Args:
            save_raw: Whether to save raw JSON responses to disk
            
        Returns:
            Dictionary mapping series names to DataFrames
            
        Raises:
            requests.RequestException: If API request fails
        """
        logger.info("Starting BLS API data download...")
        
        all_data = {}
        raw_responses = {}
        
        for series_name, series_id in self.series_config.series_mapping.items():
            logger.info(f"Downloading {series_name} (series: {series_id})")
            
            try:
                # Construct API request
                payload = {
                    "seriesid": [series_id],
                    "startyear": str(self.series_config.start_year),
                    "endyear": str(self.series_config.end_year),
                    "registrationkey": "",  # Using public API without key
                    "catalog": True,
                    "calculations": True,
                    "annualaverage": True
                }
                
                response = requests.post(
                    self.api_config.base_url,
                    json=payload,
                    headers=self.api_config.headers,
                    timeout=self.api_config.timeout
                )
                response.raise_for_status()
                
                # Parse JSON response
                data = response.json()
                raw_responses[series_name] = data
                
                # Convert to DataFrame
                if data.get("status") == "REQUEST_SUCCEEDED":
                    df = self._parse_api_response(data, series_name, series_id)
                    all_data[series_name] = df
                    logger.info(f"Successfully downloaded {len(df)} records for {series_name}")
                else:
                    logger.warning(f"API request failed for {series_name}: {data.get('message', 'Unknown error')}")
                
                # Rate limiting
                time.sleep(self.api_config.rate_limit_delay)
                
            except requests.RequestException as e:
                logger.error(f"Failed to download {series_name}: {e}")
                raise
        
        # Save raw responses if requested
        if save_raw:
            raw_file = self.raw_data_path / f"jolts_api_raw_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(raw_file, 'w') as f:
                json.dump(raw_responses, f, indent=2)
            logger.info(f"Saved raw API responses to {raw_file}")
        
        return all_data
    
    def download_flat_files(self) -> Dict[str, Path]:
        """
        Download BLS flat files for JOLTS data.
        
        These files contain the complete dataset with all series and are
        updated monthly. They provide a good alternative to API data.
        
        Returns:
            Dictionary mapping file types to downloaded file paths
        """
        logger.info("Downloading BLS JOLTS flat files...")
        
        # BLS flat file URLs for JOLTS
        flat_file_urls = {
            "current_data": "https://download.bls.gov/pub/time.series/jt/jt.data.0.Current",
            "all_data": "https://download.bls.gov/pub/time.series/jt/jt.data.1.AllItems", 
            "series_info": "https://download.bls.gov/pub/time.series/jt/jt.series",
            "area_codes": "https://download.bls.gov/pub/time.series/jt/jt.area",
            "data_type_codes": "https://download.bls.gov/pub/time.series/jt/jt.datatype",
            "industry_codes": "https://download.bls.gov/pub/time.series/jt/jt.industry",
            "size_codes": "https://download.bls.gov/pub/time.series/jt/jt.sizeclass",
            "state_codes": "https://download.bls.gov/pub/time.series/jt/jt.state"
        }
        
        downloaded_files = {}
        
        for file_type, url in flat_file_urls.items():
            try:
                logger.info(f"Downloading {file_type} from {url}")
                
                response = requests.get(
                    url, 
                    headers=self.api_config.headers,
                    timeout=self.api_config.timeout
                )
                response.raise_for_status()
                
                # Save file
                filename = f"jolts_{file_type}_{datetime.now().strftime('%Y%m%d')}.txt"
                file_path = self.raw_data_path / filename
                
                with open(file_path, 'wb') as f:
                    f.write(response.content)
                
                downloaded_files[file_type] = file_path
                logger.info(f"Downloaded {file_type} to {file_path} ({len(response.content):,} bytes)")
                
                time.sleep(self.api_config.rate_limit_delay)
                
            except requests.RequestException as e:
                logger.error(f"Failed to download {file_type}: {e}")
                # Continue with other downloads
                continue
        
        return downloaded_files
    
    def _parse_api_response(self, data: Dict, series_name: str, series_id: str) -> pd.DataFrame:
        """
        Parse BLS API JSON response into a pandas DataFrame.
        
        Args:
            data: JSON response from BLS API
            series_name: Human-readable series name
            series_id: BLS series ID
            
        Returns:
            Parsed DataFrame with standardized columns
        """
        records = []
        
        for series_data in data.get("Results", {}).get("series", []):
            if series_data.get("seriesID") == series_id:
                for item in series_data.get("data", []):
                    record = {
                        "series_id": series_id,
                        "series_name": series_name,
                        "year": item.get("year"),
                        "period": item.get("period"), 
                        "period_name": item.get("periodName"),
                        "value": item.get("value"),
                        "footnotes": "; ".join([f.get("text", "") for f in item.get("footnotes", [])]) or None
                    }
                    records.append(record)
        
        df = pd.DataFrame(records)
        
        # Add metadata if available
        catalog_data = data.get("Results", {}).get("series", [{}])[0].get("catalog", {})
        if catalog_data:
            df["series_title"] = catalog_data.get("series_title")
            df["units"] = catalog_data.get("units")
            df["units_short"] = catalog_data.get("units_short")
        
        return df
    
    def get_excel_download_url(self, series_ids: List[str]) -> str:
        """
        Generate BLS Excel download URL for specified series.
        
        Args:
            series_ids: List of BLS series IDs to include in Excel download
            
        Returns:
            URL for Excel download
        """
        base_excel_url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
        
        # Create payload for Excel export
        payload = {
            "seriesid": series_ids,
            "startyear": str(self.series_config.start_year),
            "endyear": str(self.series_config.end_year),
            "output_type": "excel"
        }
        
        # Note: This would typically require a POST request to get the actual Excel file
        # This method returns the URL pattern for documentation purposes
        return f"{base_excel_url}?format=excel&series={','.join(series_ids)}"
    
    def generate_download_metadata(self) -> Dict:
        """
        Generate metadata about the download operation.
        
        Returns:
            Dictionary with download metadata
        """
        return {
            "download_timestamp": datetime.now().isoformat(),
            "bls_api_version": "2.0",
            "series_config": self.series_config.model_dump(),
            "api_config": {
                "base_url": self.api_config.base_url,
                "timeout": self.api_config.timeout
            },
            "data_coverage": {
                "start_year": self.series_config.start_year,
                "end_year": self.series_config.end_year,
                "series_count": len(self.series_config.series_mapping)
            }
        }


def download_jolts_data(
    output_dir: Union[str, Path],
    use_api: bool = True,
    use_flat_files: bool = True,
    series_config: Optional[JOLTSSeriesConfig] = None
) -> Dict[str, Union[pd.DataFrame, Path]]:
    """
    Convenience function to download JOLTS data using both API and flat files.
    
    Args:
        output_dir: Directory to save downloaded data
        use_api: Whether to download via API
        use_flat_files: Whether to download flat files
        series_config: Configuration for series selection
        
    Returns:
        Dictionary with downloaded data and file paths
    """
    downloader = BLSDownloader(output_dir, series_config=series_config)
    results = {}
    
    if use_api:
        try:
            api_data = downloader.download_api_data()
            results["api_data"] = api_data
        except Exception as e:
            logger.error(f"API download failed: {e}")
    
    if use_flat_files:
        try:
            flat_files = downloader.download_flat_files()
            results["flat_files"] = flat_files
        except Exception as e:
            logger.error(f"Flat file download failed: {e}")
    
    # Save metadata
    metadata = downloader.generate_download_metadata()
    metadata_file = Path(output_dir) / f"download_metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    results["metadata_file"] = metadata_file
    
    return results