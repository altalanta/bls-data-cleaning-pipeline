# Data Dictionary

## Overview

This document provides comprehensive definitions for all columns in the cleaned BLS JOLTS (Job Openings and Labor Turnover Survey) dataset. The final tidy dataset contains standardized, analysis-ready data with consistent naming conventions and data types.

**Dataset**: Bureau of Labor Statistics Job Openings and Labor Turnover Survey (JOLTS)  
**Format**: Tidy data (long format)  
**Primary Key**: `(series_id, date)`  
**Update Frequency**: Monthly  
**Geographic Coverage**: United States  

## Core Identification Columns

### series_id
- **Type**: `string`
- **Description**: Unique Bureau of Labor Statistics series identifier for JOLTS data
- **Format**: 20-character alphanumeric code (e.g., "JTS000000000000000JOL")
- **Structure**: `JT` + `S` + `IIIIII` + `SS` + `AAAAA` + `Z` + `DDD`
  - `JT`: Survey identifier (Job openings and labor Turnover)
  - `S`: Seasonal adjustment (S=Seasonally Adjusted, U=Not Seasonally Adjusted)
  - `IIIIII`: Industry code (6 digits, NAICS-based)
  - `SS`: State code (00=National)
  - `AAAAA`: Area code (00000=All areas)
  - `Z`: Size class code (0=All sizes, 1=Small, etc.)
  - `DDD`: Data type code (JOL=Job Openings, HIR=Hires, etc.)
- **Examples**: 
  - `JTS000000000000000JOL`: Total nonfarm job openings, seasonally adjusted
  - `JTS540000000000000HIR`: Professional and business services hires, seasonally adjusted
- **Usage**: Primary key component, use for joining with BLS metadata tables

### date
- **Type**: `datetime64[ns]`
- **Description**: Observation date normalized to first day of the reference month
- **Format**: YYYY-MM-DD (always first of month)
- **Range**: 2019-01-01 to 2024-12-01 (configurable)
- **Special Cases**: 
  - Annual data uses December 31st of reference year
  - No missing dates in final dataset
- **Examples**: 
  - `2023-01-01`: January 2023 data
  - `2023-12-31`: 2023 annual average data
- **Usage**: Time series analysis, filtering, aggregation

## Temporal Columns

### year
- **Type**: `int64`
- **Description**: Four-digit year of observation
- **Range**: 2019-2024
- **Derived From**: `date` column
- **Usage**: Annual aggregations, year-over-year comparisons

### month  
- **Type**: `int64`
- **Description**: Month of observation
- **Range**: 1-13
- **Special Values**:
  - 1-12: Standard calendar months
  - 13: Annual average (BLS convention)
- **Derived From**: `date` column and original period codes
- **Usage**: Seasonal analysis, monthly comparisons

### period
- **Type**: `string` 
- **Description**: Original BLS period code, standardized
- **Values**:
  - `"01"` through `"12"`: January through December
  - `"13"`: Annual average
- **Original Format**: M01, M02, ..., M13 (converted to 01, 02, ..., 13)
- **Usage**: Maintaining BLS period conventions, debugging

### period_name
- **Type**: `string`
- **Description**: Human-readable month names
- **Values**: "January", "February", ..., "December", "Annual Average"
- **Usage**: Display, reporting, documentation

## Measurement Columns

### value
- **Type**: `float64`
- **Description**: Primary numeric observation value
- **Units**: Thousands (e.g., 10500 = 10.5 million job openings)
- **Missing Values**: `NaN` for suppressed or unavailable data
- **Range**: 0 to ~50,000 (varies by data type and scope)
- **Data Quality**: 
  - Footnote markers removed (e.g., "(p)" for preliminary)
  - Thousands separators removed
  - Suppressed values ("—", "N.A.") converted to NaN
- **Examples**:
  - 10500.0: 10.5 million job openings
  - 5200.0: 5.2 million hires
- **Usage**: Primary analysis variable

### units
- **Type**: `string`
- **Description**: Units of measurement for value column
- **Values**: "Thousands" (consistent across all JOLTS data)
- **Usage**: Documentation, axis labels, data interpretation

### units_short
- **Type**: `string`  
- **Description**: Abbreviated units notation
- **Values**: "K" (thousands)
- **Usage**: Compact display, chart annotations

## Categorical Dimensions

### data_type
- **Type**: `string`
- **Description**: Type of labor market measurement
- **Values**:
  - `"Job Openings"`: Number of job openings on the last business day of the month
  - `"Hires"`: Total number of hires during the month
  - `"Quits"`: Employees who quit during the month
  - `"Layoffs and Discharges"`: Involuntary separations during the month
  - `"Other Separations"`: Other types of separations (retirement, death, etc.)
  - `"Total Separations"`: Sum of quits, layoffs, and other separations
- **Source**: Derived from 3-character data type codes in series_id
- **Usage**: Primary analysis dimension, filtering, visualization

### industry
- **Type**: `string`
- **Description**: Industry classification based on NAICS
- **Examples**:
  - `"Total Nonfarm"`: All private sector industries
  - `"Construction"`: Construction industry (NAICS 23)
  - `"Professional and Business Services"`: NAICS 54-56
  - `"Manufacturing"`: Manufacturing sector (NAICS 31-33)
- **Hierarchy**: Ranges from total economy to detailed industry levels
- **Source**: Derived from 6-digit industry codes in series_id
- **Usage**: Industry analysis, sectoral comparisons

### area
- **Type**: `string`
- **Description**: Geographic area of data collection
- **Values**:
  - `"United States"`: National total
  - `"Northeast"`: Census region
  - `"South"`: Census region  
  - `"Midwest"`: Census region
  - `"West"`: Census region
- **Scope**: Currently limited to national and regional data
- **Source**: Derived from state and area codes in series_id
- **Usage**: Geographic analysis, regional comparisons

### size_class
- **Type**: `string`
- **Description**: Establishment size classification by number of employees
- **Values**:
  - `"All establishment sizes"`: Total across all sizes
  - `"1 to 9 employees"`: Very small establishments
  - `"10 to 49 employees"`: Small establishments
  - `"50 to 249 employees"`: Medium establishments  
  - `"250 to 999 employees"`: Large establishments
  - `"1,000 to 4,999 employees"`: Very large establishments
  - `"5,000+ employees"`: Largest establishments
- **Source**: Derived from size class codes in series_id
- **Usage**: Size-based analysis, small business vs. large enterprise comparisons

### seasonal_adjustment
- **Type**: `string`
- **Description**: Whether data has been seasonally adjusted by BLS
- **Values**:
  - `"Seasonally Adjusted"`: Data adjusted for seasonal patterns
  - `"Not Seasonally Adjusted"`: Raw data without seasonal adjustment
- **Default**: Most series are seasonally adjusted
- **Source**: Derived from seasonal adjustment code in series_id
- **Usage**: Choosing appropriate series for trend analysis

## Data Quality and Metadata Columns

### footnotes
- **Type**: `string`
- **Description**: Additional notes and qualifiers from BLS
- **Common Values**:
  - `"Preliminary data"`: Subject to revision
  - `"Revised data"`: Previously published data that has been updated
  - `null`: No special footnotes
- **Source**: BLS footnote fields, cleaned and standardized
- **Usage**: Data interpretation, quality assessment

### value_suppressed
- **Type**: `bool`
- **Description**: Indicates if original value was suppressed by BLS
- **Values**: 
  - `True`: Original data was "—", "N.A.", "(S)", or similar
  - `False`: Original data contained numeric value
- **Purpose**: BLS suppresses data that doesn't meet publication standards
- **Usage**: Data quality analysis, missingness investigation

### is_preliminary
- **Type**: `bool`
- **Description**: Indicates preliminary data subject to revision
- **Values**:
  - `True`: Data marked as preliminary
  - `False`: Final or not marked as preliminary
- **Source**: Extracted from footnote text and markers
- **Usage**: Data reliability assessment, revision tracking

### is_revised  
- **Type**: `bool`
- **Description**: Indicates data has been revised from initial publication
- **Values**:
  - `True`: Data marked as revised
  - `False`: Original data or not marked as revised
- **Source**: Extracted from footnote text and markers
- **Usage**: Understanding data revision patterns

### data_completeness
- **Type**: `float64`
- **Description**: Row-level data completeness score
- **Range**: 0.0 to 1.0
- **Calculation**: (Number of non-null values) / (Total number of fields)
- **Usage**: Quality filtering, identifying incomplete records

## Derived Analysis Columns

### quarter
- **Type**: `int64`
- **Description**: Calendar quarter (1-4)
- **Derivation**: Calculated from month
  - Q1: January-March (months 1-3)
  - Q2: April-June (months 4-6)  
  - Q3: July-September (months 7-9)
  - Q4: October-December (months 10-12)
- **Usage**: Quarterly analysis, seasonal patterns

### year_month
- **Type**: `string`
- **Description**: Year-month string for grouping
- **Format**: "YYYY-MM" (e.g., "2023-01")
- **Usage**: Time series grouping, axis labels

### year_quarter
- **Type**: `string`
- **Description**: Year-quarter string for quarterly analysis
- **Format**: "YYYY-QN" (e.g., "2023-Q1")
- **Usage**: Quarterly reporting, seasonal analysis

## Technical Metadata

### series_id_valid
- **Type**: `bool` (optional)
- **Description**: Indicates if series_id follows valid BLS JOLTS format
- **Validation**: Checks 20-character format starting with "JT"
- **Usage**: Data quality assessment, debugging

### data_source
- **Type**: `string` (optional)
- **Description**: Source of the original data
- **Values**: "api", "flat_file", "excel"
- **Usage**: Audit trail, source comparison

## Code Values and Mappings

### Data Type Codes
| Code | Description |
|------|-------------|
| JOL | Job Openings |
| HIR | Hires |
| QUR | Quits |
| LDR | Layoffs and Discharges |  
| OSR | Other Separations |
| TSR | Total Separations |

### Industry Codes (Selected)
| Code | Description |
|------|-------------|
| 000000 | Total Nonfarm |
| 100000 | Total Private |
| 230000 | Construction |
| 300000 | Manufacturing |
| 540000 | Professional and Business Services |
| 620000 | Education and Health Services |

### Size Class Codes
| Code | Description |
|------|-------------|
| 0 | All establishment sizes |
| 1 | 1 to 9 employees |
| 2 | 10 to 49 employees |
| 3 | 50 to 249 employees |
| 4 | 250 to 999 employees |
| 5 | 1,000 to 4,999 employees |
| 6 | 5,000+ employees |

## Usage Examples

### Basic Filtering
```python
# Get job openings data only
job_openings = df[df['data_type'] == 'Job Openings']

# Get recent data (2023 onwards)
recent_data = df[df['year'] >= 2023]

# Get seasonally adjusted series only
sa_data = df[df['seasonal_adjustment'] == 'Seasonally Adjusted']
```

### Time Series Analysis
```python
# Monthly trend for total nonfarm job openings
jolts_total = df[
    (df['data_type'] == 'Job Openings') & 
    (df['industry'] == 'Total Nonfarm') &
    (df['month'] != 13)  # Exclude annual averages
]

# Year-over-year growth rate
jolts_total['yoy_growth'] = jolts_total.groupby('series_id')['value'].pct_change(periods=12)
```

### Cross-Sectional Analysis
```python
# Compare industries for latest month
latest_month = df['date'].max()
industry_comparison = df[
    (df['date'] == latest_month) &
    (df['data_type'] == 'Job Openings') &
    (df['area'] == 'United States')
].groupby('industry')['value'].sum()
```

## Data Quality Notes

1. **Missing Values**: Represented as `NaN`, typically due to BLS suppression for confidentiality
2. **Revisions**: Recent months subject to revision; use `is_preliminary` flag
3. **Seasonality**: Use seasonally adjusted data for trend analysis
4. **Aggregation**: Values are additive within consistent dimensions
5. **Comparability**: Methodology changes rare but documented in footnotes

## Change Log

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2024-01 | Initial data dictionary |
| 1.1 | 2024-02 | Added derived analysis columns |
| 1.2 | 2024-03 | Enhanced data quality flags |

---

*This data dictionary is automatically generated and maintained as part of the BLS data cleaning pipeline. For questions or clarifications, refer to the pipeline documentation or BLS methodology guides.*