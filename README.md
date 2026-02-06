# BLS JOLTS Data Cleaning Pipeline

A portfolio-grade data cleaning pipeline for Bureau of Labor Statistics (BLS) Job Openings and Labor Turnover Survey (JOLTS) data. This project demonstrates real-world data engineering practices including programmatic data retrieval, comprehensive cleaning, validation, and production-ready documentation.

## Problem Statement

The Bureau of Labor Statistics (BLS) publishes Job Openings and Labor Turnover Survey (JOLTS) data in various formats that present common data quality challenges found in real-world datasets:

- **Complex Series Identifiers**: 20-character codes encoding multiple dimensions (industry, geography, seasonality, etc.)
- **Footnote Markers**: Values like "10,500(p)" indicating preliminary data or "—" for suppressed values
- **Inconsistent Formats**: Mix of CSV flat files, Excel downloads, and API responses with different structures
- **Missing Value Conventions**: Multiple representations ("N.A.", "—", "(S)", blanks) for suppressed data
- **Temporal Complexity**: Period codes ("M01", "M13" for annual) requiring standardization

This pipeline addresses these challenges systematically, transforming messy source data into analysis-ready tidy datasets.

## Data Source

**Primary Source**: BLS Job Openings and Labor Turnover Survey (JOLTS)
- **API Endpoint**: https://api.bls.gov/publicAPI/v2/timeseries/data/
- **Flat Files**: https://download.bls.gov/pub/time.series/jt/
- **Data Coverage**: 2019-2024 (configurable)
- **Update Frequency**: Monthly
- **Geographic Scope**: United States (national and regional)

**Why JOLTS**: This dataset exemplifies real-world data cleaning challenges while providing economically meaningful labor market indicators including job openings, hires, quits, and layoffs across industries and establishment sizes.

## Cleaning Challenges Addressed

1. **Series ID Decoding**: Parse 20-character BLS series identifiers to extract:
   - Seasonal adjustment (S/U)
   - Industry codes (6 digits)
   - Geographic codes (2+5 digits)  
   - Size class codes (1 digit)
   - Data type codes (3 characters)

2. **Value Standardization**: Clean numeric values by:
   - Removing footnote markers: `"10,500(p)"` → `10500.0`
   - Handling suppressed values: `"—"` → `NaN`
   - Parsing thousands separators: `"1,234"` → `1234.0`

3. **Temporal Normalization**: Standardize period representations:
   - `"M01"` → `"01"` (January)
   - `"M13"` → `"13"` (Annual average)
   - Create proper datetime columns

4. **Schema Standardization**: Transform to tidy format with:
   - Consistent column names (snake_case)
   - Appropriate data types
   - Primary key definition
   - Foreign key relationships

## Approach

### Architecture

```
Raw Data Sources → Parse → Clean → Tidy → Validate → Export
     ↓              ↓       ↓       ↓        ↓        ↓
  BLS API        Extract  Normalize Transform  QA    Parquet/CSV
  Flat Files     Structure Values   Schema   Check   + Reports
```

### Pipeline Stages

1. **Download** (`download.py`): Programmatic data retrieval from BLS API and flat file sources
2. **Parse** (`parse.py`): Handle multi-format inputs, extract structure from messy sources
3. **Clean** (`clean.py`): Normalize values, standardize columns, handle missing data
4. **Tidy** (`tidy.py`): Transform to analysis-ready long format with consistent schema
5. **Validate** (`validate.py`): Comprehensive data quality checks and business rule validation
6. **Report** (`report.py`): Generate visualizations and quality assessment documentation

### Key Design Principles

- **Reproducibility**: All operations are deterministic and logged
- **Transparency**: Extensive audit trail of transformations
- **Robustness**: Graceful handling of edge cases and errors
- **Modularity**: Each stage is independently testable and configurable

## How to Run

### Prerequisites

- Python 3.10+
- Git

### Quick Start

```bash
# Clone repository
git clone <repository-url>
cd bls_data_cleaning

# Set up environment
make setup

# Run complete pipeline
make run-pipeline

# Run with custom options
python -m src.bls_data_cleaning.pipeline \\
  --table-id jolts \\
  --out data/processed/bls_clean.parquet \\
  --data-dir data
```

### Development Setup

```bash
# Install in development mode
pip install -e .

# Run tests
make test

# Run linting
make lint

# Format code
make format
```

### Command Options

```bash
python -m src.bls_data_cleaning.pipeline --help
```

**Key Parameters**:
- `--table-id`: BLS table identifier (currently supports "jolts")
- `--out`: Output file path for cleaned data
- `--data-dir`: Base directory for data storage
- `--use-api/--no-api`: Enable/disable BLS API download
- `--skip-download`: Use existing raw data files
- `--verbose`: Enable detailed logging

## Outputs

### Primary Datasets

| File | Format | Description |
|------|--------|-------------|
| `data/processed/bls_clean.parquet` | Parquet | Main tidy dataset (recommended) |
| `data/processed/bls_clean.csv` | CSV | Main tidy dataset (Excel-compatible) |

### Metadata & Documentation  

| File | Description |
|------|-------------|
| `data/processed/data_dictionary.json` | Column definitions and metadata |
| `data/processed/schema.json` | Dataset schema and data types |
| `data/processed/validation_report.json` | Data quality assessment |
| `reports/data_quality_report.html` | Interactive quality report |
| `data/processed/pipeline_summary.json` | Execution log and statistics |

### Data Quality Reports

The pipeline generates comprehensive data quality reports including:

- **Before/After Visualizations**: Data completeness, value distributions
- **Time Series Analysis**: Trend validation and continuity checks  
- **Schema Evolution**: Column type changes and transformations
- **Validation Dashboard**: Pass/fail status for 15+ quality checks
- **Executive Summary**: Key metrics and recommendations

## Schema Documentation

### Core Columns

| Column | Type | Description |
|--------|------|-------------|
| `series_id` | string | BLS series identifier (primary key component) |
| `date` | datetime64 | Observation date (first day of month) |
| `year` | int64 | Year of observation |
| `month` | int64 | Month (1-12, 13 for annual) |
| `value` | float64 | Numeric observation value (thousands) |
| `data_type` | string | Labor market measure (Job Openings, Hires, etc.) |

### Categorical Dimensions

| Column | Type | Description |
|--------|------|-------------|
| `industry` | string | Industry classification |
| `area` | string | Geographic area (national/regional) |
| `size_class` | string | Establishment size category |
| `seasonal_adjustment` | string | Seasonal adjustment status |

### Data Quality Flags

| Column | Type | Description |
|--------|------|-------------|
| `value_suppressed` | bool | Original value was suppressed by BLS |
| `is_preliminary` | bool | Data marked as preliminary |
| `is_revised` | bool | Data has been revised |
| `data_completeness` | float64 | Row-level completeness score (0-1) |

**Primary Key**: `(series_id, date)`

## Validation & Quality Assurance

### Automated Checks

The pipeline includes 15+ validation rules across three categories:

**Schema Validation**:
- Required columns present
- Data type compliance
- Column name standardization

**Data Quality**:
- Completeness thresholds (95%+ for core columns)
- Value range validation
- Duplicate detection
- Outlier identification

**Business Rules**:
- BLS series ID format compliance
- Temporal consistency checks
- JOLTS-specific value reasonableness
- Time series continuity

### Quality Metrics

- **Completeness**: 99%+ for final dataset
- **Validity**: 95%+ values pass business rules  
- **Uniqueness**: No duplicate primary keys
- **Consistency**: Cross-column validation

## Testing

```bash
# Run all tests
make test

# Run specific test modules
pytest tests/test_download.py -v
pytest tests/test_parse.py -v
pytest tests/test_validate.py -v

# Test with coverage
pytest tests/ --cov=src --cov-report=html
```

**Test Coverage**: 90%+ across all modules

### Test Categories

- **Unit Tests**: Individual function testing
- **Integration Tests**: Module interaction testing  
- **Data Validation**: Schema and business rule testing
- **Pipeline Tests**: End-to-end workflow testing

## Known Limitations

### Data Coverage
- **Time Range**: Currently configured for 2019-2024 (easily adjustable)
- **Geography**: US national and census regions only (no state-level data)
- **Frequency**: Monthly data only (no weekly estimates)

### Performance
- **API Rate Limits**: BLS public API limited to 25 queries/10 minutes
- **Memory Usage**: Full dataset (~50K rows) requires 15-20MB RAM
- **Processing Time**: Complete pipeline runs in 2-3 minutes

### Data Quality
- **Suppressed Values**: Some cells legitimately withheld by BLS for confidentiality
- **Revision Lag**: Recent months may be revised in subsequent releases
- **Seasonal Patterns**: Annual averages calculated differently across series

### Technical Constraints
- **Internet Required**: For fresh downloads (skip with `--skip-download`)
- **Python 3.10+**: Uses newer type hints and structural pattern matching
- **Dependencies**: Requires pandas 2.0+ for latest nullable integer support

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `BLS_API_KEY` | None | Optional API key for higher rate limits |
| `DATA_DIR` | "data" | Base directory for data storage |
| `LOG_LEVEL` | "INFO" | Logging verbosity |

### Pipeline Configuration

Key configuration files:
- `src/bls_data_cleaning/download.py`: Series selection and date ranges
- `src/bls_data_cleaning/clean.py`: Cleaning rules and thresholds
- `src/bls_data_cleaning/validate.py`: Quality check definitions

## Contributing

This project follows standard data engineering practices:

1. **Code Style**: Black formatter, isort imports, flake8 linting
2. **Testing**: pytest with 90%+ coverage requirement
3. **Documentation**: Docstrings for all public functions
4. **Type Hints**: Full type annotation for maintainability

### Development Workflow

```bash
# Create feature branch
git checkout -b feature/new-validation-rule

# Make changes and test
make test
make lint

# Submit pull request with:
# - Description of changes
# - Test coverage evidence  
# - Performance impact assessment
```

## License

This project is provided as a portfolio demonstration. The BLS data is public domain. Code is available under MIT license for educational and professional reference purposes.

---

*This pipeline demonstrates production-ready data engineering practices including error handling, logging, testing, documentation, and reproducible workflows. It serves as a reference implementation for cleaning complex government datasets.*