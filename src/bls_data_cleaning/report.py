"""
Data quality report generation with visualizations.

This module creates comprehensive data quality reports including
before/after comparisons, visualizations, and summary statistics.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class DataQualityReporter:
    """Generates comprehensive data quality reports with visualizations."""
    
    def __init__(self, output_dir: Union[str, Path]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def generate_full_report(
        self,
        raw_data: Optional[pd.DataFrame] = None,
        cleaned_data: Optional[pd.DataFrame] = None,
        tidy_data: pd.DataFrame = None,
        validation_report: Optional[Dict] = None,
        pipeline_log: Optional[Dict] = None
    ) -> Dict[str, Path]:
        """
        Generate a comprehensive data quality report.
        
        Args:
            raw_data: Original raw dataset (before cleaning)
            cleaned_data: Dataset after cleaning but before tidy transformation
            tidy_data: Final tidy dataset
            validation_report: Validation results
            pipeline_log: Pipeline execution log
            
        Returns:
            Dictionary mapping report types to file paths
        """
        logger.info("Generating comprehensive data quality report")
        
        report_files = {}
        
        # Generate visualizations
        if tidy_data is not None:
            viz_files = self._generate_visualizations(
                raw_data, cleaned_data, tidy_data
            )
            report_files.update(viz_files)
        
        # Generate summary statistics
        if tidy_data is not None:
            stats_file = self._generate_summary_statistics(
                raw_data, cleaned_data, tidy_data
            )
            report_files["summary_statistics"] = stats_file
        
        # Generate before/after comparison
        if raw_data is not None and tidy_data is not None:
            comparison_file = self._generate_before_after_comparison(
                raw_data, tidy_data
            )
            report_files["before_after_comparison"] = comparison_file
        
        # Generate HTML report
        html_file = self._generate_html_report(
            raw_data, cleaned_data, tidy_data, validation_report, pipeline_log
        )
        report_files["html_report"] = html_file
        
        # Generate markdown summary
        md_file = self._generate_markdown_summary(
            raw_data, cleaned_data, tidy_data, validation_report
        )
        report_files["markdown_summary"] = md_file
        
        logger.info(f"Generated {len(report_files)} report files")
        return report_files
    
    def _generate_visualizations(
        self, 
        raw_data: Optional[pd.DataFrame],
        cleaned_data: Optional[pd.DataFrame], 
        tidy_data: pd.DataFrame
    ) -> Dict[str, Path]:
        """Generate visualization plots."""
        logger.info("Generating data visualizations")
        
        viz_files = {}
        
        # 1. Data completeness heatmap
        if "value" in tidy_data.columns:
            completeness_file = self._plot_data_completeness(tidy_data)
            viz_files["completeness_heatmap"] = completeness_file
        
        # 2. Time series overview
        if "date" in tidy_data.columns and "value" in tidy_data.columns:
            timeseries_file = self._plot_time_series_overview(tidy_data)
            viz_files["time_series_overview"] = timeseries_file
        
        # 3. Data type distribution
        if "data_type" in tidy_data.columns:
            distribution_file = self._plot_data_type_distribution(tidy_data)
            viz_files["data_type_distribution"] = distribution_file
        
        # 4. Value distribution by data type
        if "value" in tidy_data.columns and "data_type" in tidy_data.columns:
            value_dist_file = self._plot_value_distributions(tidy_data)
            viz_files["value_distributions"] = value_dist_file
        
        # 5. Data quality metrics
        quality_file = self._plot_data_quality_metrics(raw_data, cleaned_data, tidy_data)
        viz_files["quality_metrics"] = quality_file
        
        # 6. Missing data patterns
        if raw_data is not None:
            missing_file = self._plot_missing_data_patterns(raw_data, tidy_data)
            viz_files["missing_data_patterns"] = missing_file
        
        return viz_files
    
    def _plot_data_completeness(self, df: pd.DataFrame) -> Path:
        """Plot data completeness heatmap."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Overall completeness by column
        completeness = (1 - df.isnull().mean()).sort_values()
        completeness.plot(kind='barh', ax=ax1, color='skyblue')
        ax1.set_title('Data Completeness by Column')
        ax1.set_xlabel('Completeness Rate')
        ax1.grid(True, alpha=0.3)
        
        # Monthly completeness for time series data
        if 'date' in df.columns and 'value' in df.columns:
            monthly_completeness = df.groupby(df['date'].dt.to_period('M'))['value'].count()
            monthly_completeness.plot(ax=ax2, color='lightcoral')
            ax2.set_title('Data Availability Over Time')
            ax2.set_ylabel('Number of Observations')
            ax2.grid(True, alpha=0.3)
        else:
            # Alternative: completeness by data type if available
            if 'data_type' in df.columns:
                type_completeness = df.groupby('data_type')['value'].count()
                type_completeness.plot(kind='bar', ax=ax2, color='lightgreen')
                ax2.set_title('Observations by Data Type')
                ax2.set_ylabel('Number of Observations')
                plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        output_file = self.output_dir / "data_completeness.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return output_file
    
    def _plot_time_series_overview(self, df: pd.DataFrame) -> Path:
        """Plot time series overview."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('JOLTS Time Series Overview', fontsize=16, fontweight='bold')
        
        # Filter to key data types for visualization
        key_types = ['Job Openings', 'Hires', 'Quits', 'Layoffs and Discharges']
        available_types = [t for t in key_types if t in df['data_type'].values]
        
        if len(available_types) == 0:
            # Fallback to available data types
            available_types = df['data_type'].value_counts().head(4).index.tolist()
        
        # Plot each data type
        for i, data_type in enumerate(available_types[:4]):
            row, col = i // 2, i % 2
            ax = axes[row, col]
            
            # Filter data for this type
            type_data = df[df['data_type'] == data_type].copy()
            
            if len(type_data) > 0:
                # Aggregate by date if multiple series
                if 'series_id' in type_data.columns and type_data['series_id'].nunique() > 1:
                    # Sum across series for total
                    agg_data = type_data.groupby('date')['value'].sum().reset_index()
                else:
                    agg_data = type_data[['date', 'value']].drop_duplicates()
                
                agg_data = agg_data.sort_values('date')
                ax.plot(agg_data['date'], agg_data['value'], marker='o', markersize=3, linewidth=2)
                ax.set_title(f'{data_type} Over Time')
                ax.set_ylabel('Value (Thousands)')
                ax.grid(True, alpha=0.3)
                
                # Format x-axis
                ax.tick_params(axis='x', rotation=45)
            else:
                ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{data_type} - No Data')
        
        plt.tight_layout()
        
        output_file = self.output_dir / "time_series_overview.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return output_file
    
    def _plot_data_type_distribution(self, df: pd.DataFrame) -> Path:
        """Plot distribution of data types."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Count of observations by data type
        type_counts = df['data_type'].value_counts()
        type_counts.plot(kind='bar', ax=ax1, color='lightblue')
        ax1.set_title('Number of Observations by Data Type')
        ax1.set_ylabel('Count')
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Pie chart of data type distribution
        type_counts.plot(kind='pie', ax=ax2, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Data Type Distribution')
        ax2.set_ylabel('')  # Remove default ylabel for pie chart
        
        plt.tight_layout()
        
        output_file = self.output_dir / "data_type_distribution.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return output_file
    
    def _plot_value_distributions(self, df: pd.DataFrame) -> Path:
        """Plot value distributions by data type."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Value Distributions by Data Type', fontsize=16, fontweight='bold')
        
        # Get top 4 data types by count
        top_types = df['data_type'].value_counts().head(4).index.tolist()
        
        for i, data_type in enumerate(top_types):
            row, col = i // 2, i % 2
            ax = axes[row, col]
            
            # Filter data for this type
            type_data = df[df['data_type'] == data_type]['value'].dropna()
            
            if len(type_data) > 0:
                # Histogram
                type_data.hist(bins=30, ax=ax, alpha=0.7, color='skyblue', edgecolor='black')
                ax.set_title(f'{data_type}\\nMean: {type_data.mean():.1f}, Std: {type_data.std():.1f}')
                ax.set_xlabel('Value (Thousands)')
                ax.set_ylabel('Frequency')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{data_type} - No Data')
        
        plt.tight_layout()
        
        output_file = self.output_dir / "value_distributions.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return output_file
    
    def _plot_data_quality_metrics(
        self, 
        raw_data: Optional[pd.DataFrame],
        cleaned_data: Optional[pd.DataFrame],
        tidy_data: pd.DataFrame
    ) -> Path:
        """Plot data quality metrics across pipeline stages."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Data Quality Metrics Across Pipeline Stages', fontsize=16, fontweight='bold')
        
        # Data preparation
        stages = []
        datasets = []
        
        if raw_data is not None:
            stages.append('Raw')
            datasets.append(raw_data)
        if cleaned_data is not None:
            stages.append('Cleaned')
            datasets.append(cleaned_data)
        if tidy_data is not None:
            stages.append('Tidy')
            datasets.append(tidy_data)
        
        # 1. Row and Column counts
        row_counts = [len(df) for df in datasets]
        col_counts = [len(df.columns) for df in datasets]
        
        x_pos = np.arange(len(stages))
        width = 0.35
        
        ax1.bar(x_pos - width/2, row_counts, width, label='Rows', alpha=0.7, color='lightblue')
        ax1_twin = ax1.twinx()
        ax1_twin.bar(x_pos + width/2, col_counts, width, label='Columns', alpha=0.7, color='lightcoral')
        
        ax1.set_xlabel('Pipeline Stage')
        ax1.set_ylabel('Number of Rows', color='lightblue')
        ax1_twin.set_ylabel('Number of Columns', color='lightcoral')
        ax1.set_title('Dataset Size Across Pipeline')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(stages)
        ax1.grid(True, alpha=0.3)
        
        # 2. Completeness rates
        completeness_rates = []
        for df in datasets:
            total_cells = df.size
            null_cells = df.isnull().sum().sum()
            completeness = 1 - (null_cells / total_cells) if total_cells > 0 else 0
            completeness_rates.append(completeness * 100)
        
        ax2.plot(stages, completeness_rates, marker='o', linewidth=3, markersize=8, color='green')
        ax2.set_title('Data Completeness Rate')
        ax2.set_ylabel('Completeness (%)')
        ax2.set_ylim(0, 105)
        ax2.grid(True, alpha=0.3)
        
        # 3. Memory usage
        memory_usage = [df.memory_usage(deep=True).sum() / (1024*1024) for df in datasets]
        ax3.bar(stages, memory_usage, color='orange', alpha=0.7)
        ax3.set_title('Memory Usage')
        ax3.set_ylabel('Memory (MB)')
        ax3.grid(True, alpha=0.3)
        
        # 4. Data types distribution
        if len(datasets) > 0:
            # Show data type distribution for the final dataset
            final_df = datasets[-1]
            dtype_counts = final_df.dtypes.value_counts()
            
            dtype_counts.plot(kind='pie', ax=ax4, autopct='%1.1f%%', startangle=90)
            ax4.set_title(f'Data Types Distribution ({stages[-1]} Data)')
            ax4.set_ylabel('')
        
        plt.tight_layout()
        
        output_file = self.output_dir / "quality_metrics.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return output_file
    
    def _plot_missing_data_patterns(
        self, 
        raw_data: pd.DataFrame, 
        tidy_data: pd.DataFrame
    ) -> Path:
        """Plot missing data patterns before and after cleaning."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Missing Data Patterns: Before vs After Cleaning', fontsize=16, fontweight='bold')
        
        # Before cleaning (raw data)
        if len(raw_data) > 0:
            missing_raw = raw_data.isnull().sum().sort_values(ascending=True)
            missing_pct_raw = (missing_raw / len(raw_data) * 100)
            
            missing_pct_raw.plot(kind='barh', ax=ax1, color='lightcoral')
            ax1.set_title(f'Missing Data - Raw Data\\n({len(raw_data):,} rows)')
            ax1.set_xlabel('Missing Percentage (%)')
            ax1.grid(True, alpha=0.3)
        
        # After cleaning (tidy data)
        if len(tidy_data) > 0:
            missing_tidy = tidy_data.isnull().sum().sort_values(ascending=True)
            missing_pct_tidy = (missing_tidy / len(tidy_data) * 100)
            
            missing_pct_tidy.plot(kind='barh', ax=ax2, color='lightgreen')
            ax2.set_title(f'Missing Data - Tidy Data\\n({len(tidy_data):,} rows)')
            ax2.set_xlabel('Missing Percentage (%)')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_file = self.output_dir / "missing_data_patterns.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        return output_file
    
    def _generate_summary_statistics(
        self,
        raw_data: Optional[pd.DataFrame],
        cleaned_data: Optional[pd.DataFrame],
        tidy_data: pd.DataFrame
    ) -> Path:
        """Generate summary statistics file."""
        logger.info("Generating summary statistics")
        
        stats = {
            "generation_timestamp": datetime.now().isoformat(),
            "pipeline_stages": {}
        }
        
        # Raw data statistics
        if raw_data is not None:
            stats["pipeline_stages"]["raw"] = self._calculate_dataset_stats(raw_data, "Raw Data")
        
        # Cleaned data statistics
        if cleaned_data is not None:
            stats["pipeline_stages"]["cleaned"] = self._calculate_dataset_stats(cleaned_data, "Cleaned Data")
        
        # Tidy data statistics
        if tidy_data is not None:
            stats["pipeline_stages"]["tidy"] = self._calculate_dataset_stats(tidy_data, "Tidy Data")
        
        # Summary comparisons
        if raw_data is not None and tidy_data is not None:
            stats["improvements"] = {
                "rows_change": len(tidy_data) - len(raw_data),
                "columns_change": len(tidy_data.columns) - len(raw_data.columns),
                "completeness_improvement": self._calculate_completeness(tidy_data) - self._calculate_completeness(raw_data)
            }
        
        # Save statistics
        output_file = self.output_dir / "summary_statistics.json"
        with open(output_file, 'w') as f:
            json.dump(stats, f, indent=2, default=str)
        
        return output_file
    
    def _generate_before_after_comparison(
        self, 
        raw_data: pd.DataFrame, 
        tidy_data: pd.DataFrame
    ) -> Path:
        """Generate before/after comparison report."""
        logger.info("Generating before/after comparison")
        
        comparison = {
            "comparison_timestamp": datetime.now().isoformat(),
            "raw_data_summary": self._calculate_dataset_stats(raw_data, "Raw Data"),
            "tidy_data_summary": self._calculate_dataset_stats(tidy_data, "Tidy Data"),
            "transformations": {
                "data_shape_change": {
                    "raw_shape": raw_data.shape,
                    "tidy_shape": tidy_data.shape,
                    "rows_change": tidy_data.shape[0] - raw_data.shape[0],
                    "columns_change": tidy_data.shape[1] - raw_data.shape[1]
                },
                "completeness_improvement": {
                    "raw_completeness": self._calculate_completeness(raw_data),
                    "tidy_completeness": self._calculate_completeness(tidy_data),
                    "improvement": self._calculate_completeness(tidy_data) - self._calculate_completeness(raw_data)
                }
            }
        }
        
        # Column-level changes
        if "value" in raw_data.columns and "value" in tidy_data.columns:
            raw_values = pd.to_numeric(raw_data["value"], errors="coerce")
            tidy_values = tidy_data["value"]
            
            comparison["value_column_improvements"] = {
                "raw_numeric_rate": raw_values.count() / len(raw_data),
                "tidy_numeric_rate": tidy_values.count() / len(tidy_data),
                "raw_null_count": raw_values.isnull().sum(),
                "tidy_null_count": tidy_values.isnull().sum()
            }
        
        # Save comparison
        output_file = self.output_dir / "before_after_comparison.json"
        with open(output_file, 'w') as f:
            json.dump(comparison, f, indent=2, default=str)
        
        return output_file
    
    def _generate_html_report(
        self,
        raw_data: Optional[pd.DataFrame],
        cleaned_data: Optional[pd.DataFrame],
        tidy_data: Optional[pd.DataFrame],
        validation_report: Optional[Dict],
        pipeline_log: Optional[Dict]
    ) -> Path:
        """Generate comprehensive HTML report."""
        logger.info("Generating HTML report")
        
        html_content = self._create_html_template()
        
        # Insert content sections
        html_content = html_content.replace("{{TITLE}}", "BLS JOLTS Data Cleaning Report")
        html_content = html_content.replace("{{GENERATION_TIME}}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        # Executive summary
        summary_section = self._create_executive_summary_html(raw_data, tidy_data, validation_report)
        html_content = html_content.replace("{{EXECUTIVE_SUMMARY}}", summary_section)
        
        # Data overview
        overview_section = self._create_data_overview_html(raw_data, cleaned_data, tidy_data)
        html_content = html_content.replace("{{DATA_OVERVIEW}}", overview_section)
        
        # Visualizations
        viz_section = self._create_visualizations_html()
        html_content = html_content.replace("{{VISUALIZATIONS}}", viz_section)
        
        # Validation results
        if validation_report:
            validation_section = self._create_validation_html(validation_report)
            html_content = html_content.replace("{{VALIDATION_RESULTS}}", validation_section)
        else:
            html_content = html_content.replace("{{VALIDATION_RESULTS}}", "<p>No validation results available.</p>")
        
        # Pipeline log
        if pipeline_log:
            pipeline_section = self._create_pipeline_log_html(pipeline_log)
            html_content = html_content.replace("{{PIPELINE_LOG}}", pipeline_section)
        else:
            html_content = html_content.replace("{{PIPELINE_LOG}}", "<p>No pipeline log available.</p>")
        
        # Save HTML report
        output_file = self.output_dir / "data_quality_report.html"
        with open(output_file, 'w') as f:
            f.write(html_content)
        
        return output_file
    
    def _generate_markdown_summary(
        self,
        raw_data: Optional[pd.DataFrame],
        cleaned_data: Optional[pd.DataFrame], 
        tidy_data: Optional[pd.DataFrame],
        validation_report: Optional[Dict]
    ) -> Path:
        """Generate markdown summary report."""
        logger.info("Generating markdown summary")
        
        md_content = []
        md_content.append("# BLS JOLTS Data Cleaning Report")
        md_content.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        md_content.append("")
        
        # Executive Summary
        md_content.append("## Executive Summary")
        if raw_data is not None and tidy_data is not None:
            md_content.append(f"- **Input Data**: {len(raw_data):,} rows, {len(raw_data.columns)} columns")
            md_content.append(f"- **Output Data**: {len(tidy_data):,} rows, {len(tidy_data.columns)} columns")
            md_content.append(f"- **Data Quality**: {self._calculate_completeness(tidy_data):.1%} complete")
            
            if validation_report:
                status = validation_report.get("overall_status", "Unknown")
                score = validation_report.get("quality_scores", {}).get("overall", 0)
                md_content.append(f"- **Validation Status**: {status} (Quality Score: {score:.1%})")
        md_content.append("")
        
        # Data Overview
        md_content.append("## Data Overview")
        if tidy_data is not None:
            md_content.append("### Final Dataset Characteristics")
            md_content.append(f"- **Rows**: {len(tidy_data):,}")
            md_content.append(f"- **Columns**: {len(tidy_data.columns)}")
            md_content.append(f"- **Memory Usage**: {tidy_data.memory_usage(deep=True).sum() / (1024*1024):.1f} MB")
            
            if "date" in tidy_data.columns:
                date_range = tidy_data["date"].agg(["min", "max"])
                md_content.append(f"- **Date Range**: {date_range['min'].strftime('%Y-%m')} to {date_range['max'].strftime('%Y-%m')}")
            
            if "data_type" in tidy_data.columns:
                unique_types = tidy_data["data_type"].nunique()
                md_content.append(f"- **Data Types**: {unique_types} unique types")
        md_content.append("")
        
        # Key Improvements
        if raw_data is not None and tidy_data is not None:
            md_content.append("## Key Improvements")
            
            raw_completeness = self._calculate_completeness(raw_data)
            tidy_completeness = self._calculate_completeness(tidy_data)
            improvement = tidy_completeness - raw_completeness
            
            if improvement > 0:
                md_content.append(f"- **Data Completeness**: Improved by {improvement:.1%}")
            
            # Check for value column improvements
            if "value" in raw_data.columns and "value" in tidy_data.columns:
                raw_numeric = pd.to_numeric(raw_data["value"], errors="coerce").count()
                tidy_numeric = tidy_data["value"].count()
                
                if tidy_numeric > raw_numeric:
                    md_content.append(f"- **Numeric Values**: Increased from {raw_numeric:,} to {tidy_numeric:,}")
        md_content.append("")
        
        # Validation Results Summary
        if validation_report:
            md_content.append("## Validation Results")
            status = validation_report.get("overall_status", "Unknown")
            md_content.append(f"- **Overall Status**: {status}")
            
            scores = validation_report.get("quality_scores", {})
            for metric, score in scores.items():
                md_content.append(f"- **{metric.title()}**: {score:.1%}")
            
            recommendations = validation_report.get("recommendations", [])
            if recommendations:
                md_content.append("")
                md_content.append("### Recommendations")
                for rec in recommendations:
                    md_content.append(f"- {rec}")
        md_content.append("")
        
        # File Outputs
        md_content.append("## Output Files")
        md_content.append("- `bls_clean.parquet` - Main cleaned dataset (Parquet format)")
        md_content.append("- `bls_clean.csv` - Main cleaned dataset (CSV format)")
        md_content.append("- `data_dictionary.json` - Column definitions and metadata")
        md_content.append("- `schema.json` - Dataset schema information")
        md_content.append("- `validation_report.json` - Detailed validation results")
        md_content.append("- `data_quality_report.html` - Interactive HTML report")
        
        # Save markdown
        output_file = self.output_dir / "README.md"
        with open(output_file, 'w') as f:
            f.write("\\n".join(md_content))
        
        return output_file
    
    def _calculate_dataset_stats(self, df: pd.DataFrame, name: str) -> Dict:
        """Calculate comprehensive statistics for a dataset."""
        stats = {
            "name": name,
            "shape": df.shape,
            "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024*1024),
            "completeness_rate": self._calculate_completeness(df),
            "column_types": df.dtypes.value_counts().to_dict(),
            "numeric_columns": len(df.select_dtypes(include=[np.number]).columns),
            "text_columns": len(df.select_dtypes(include=["object", "string"]).columns),
            "datetime_columns": len(df.select_dtypes(include=["datetime64"]).columns)
        }
        
        # Add value column statistics if available
        if "value" in df.columns:
            value_col = pd.to_numeric(df["value"], errors="coerce")
            stats["value_statistics"] = {
                "count": value_col.count(),
                "null_count": value_col.isnull().sum(),
                "mean": value_col.mean(),
                "std": value_col.std(),
                "min": value_col.min(),
                "max": value_col.max()
            }
        
        return stats
    
    def _calculate_completeness(self, df: pd.DataFrame) -> float:
        """Calculate overall data completeness rate."""
        total_cells = df.size
        null_cells = df.isnull().sum().sum()
        return 1 - (null_cells / total_cells) if total_cells > 0 else 0
    
    def _create_html_template(self) -> str:
        """Create HTML template for the report."""
        return """
<!DOCTYPE html>
<html>
<head>
    <title>{{TITLE}}</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
        h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
        h2 { color: #34495e; margin-top: 30px; }
        h3 { color: #7f8c8d; }
        .summary-box { background-color: #ecf0f1; padding: 20px; border-radius: 5px; margin: 20px 0; }
        .metric { display: inline-block; margin: 10px 20px; }
        .metric-value { font-size: 24px; font-weight: bold; color: #2980b9; }
        .metric-label { font-size: 12px; color: #7f8c8d; text-transform: uppercase; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background-color: #f8f9fa; font-weight: bold; }
        .status-passed { color: #27ae60; font-weight: bold; }
        .status-warning { color: #f39c12; font-weight: bold; }
        .status-failed { color: #e74c3c; font-weight: bold; }
        .visualization { margin: 20px 0; text-align: center; }
        .visualization img { max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>{{TITLE}}</h1>
        <p><em>Generated: {{GENERATION_TIME}}</em></p>
        
        <div class="summary-box">
            {{EXECUTIVE_SUMMARY}}
        </div>
        
        <h2>Data Overview</h2>
        {{DATA_OVERVIEW}}
        
        <h2>Visualizations</h2>
        {{VISUALIZATIONS}}
        
        <h2>Validation Results</h2>
        {{VALIDATION_RESULTS}}
        
        <h2>Pipeline Log</h2>
        {{PIPELINE_LOG}}
    </div>
</body>
</html>
        """
    
    def _create_executive_summary_html(
        self, 
        raw_data: Optional[pd.DataFrame], 
        tidy_data: Optional[pd.DataFrame],
        validation_report: Optional[Dict]
    ) -> str:
        """Create executive summary HTML section."""
        html = ["<h3>Executive Summary</h3>"]
        
        if raw_data is not None and tidy_data is not None:
            html.append('<div class="metric">')
            html.append(f'<div class="metric-value">{len(tidy_data):,}</div>')
            html.append('<div class="metric-label">Final Records</div>')
            html.append('</div>')
            
            html.append('<div class="metric">')
            html.append(f'<div class="metric-value">{len(tidy_data.columns)}</div>')
            html.append('<div class="metric-label">Columns</div>')
            html.append('</div>')
            
            completeness = self._calculate_completeness(tidy_data)
            html.append('<div class="metric">')
            html.append(f'<div class="metric-value">{completeness:.1%}</div>')
            html.append('<div class="metric-label">Data Completeness</div>')
            html.append('</div>')
        
        if validation_report:
            status = validation_report.get("overall_status", "Unknown")
            status_class = f"status-{status.lower()}" if status.lower() in ["passed", "warning", "failed"] else ""
            
            html.append('<div class="metric">')
            html.append(f'<div class="metric-value {status_class}">{status}</div>')
            html.append('<div class="metric-label">Validation Status</div>')
            html.append('</div>')
        
        return "\\n".join(html)
    
    def _create_data_overview_html(
        self, 
        raw_data: Optional[pd.DataFrame],
        cleaned_data: Optional[pd.DataFrame],
        tidy_data: Optional[pd.DataFrame]
    ) -> str:
        """Create data overview HTML section."""
        html = []
        
        # Create comparison table
        html.append('<table>')
        html.append('<tr><th>Stage</th><th>Rows</th><th>Columns</th><th>Memory (MB)</th><th>Completeness</th></tr>')
        
        stages = []
        if raw_data is not None:
            stages.append(("Raw Data", raw_data))
        if cleaned_data is not None:
            stages.append(("Cleaned Data", cleaned_data))
        if tidy_data is not None:
            stages.append(("Tidy Data", tidy_data))
        
        for stage_name, df in stages:
            memory_mb = df.memory_usage(deep=True).sum() / (1024*1024)
            completeness = self._calculate_completeness(df)
            
            html.append(f'<tr>')
            html.append(f'<td><strong>{stage_name}</strong></td>')
            html.append(f'<td>{len(df):,}</td>')
            html.append(f'<td>{len(df.columns)}</td>')
            html.append(f'<td>{memory_mb:.1f}</td>')
            html.append(f'<td>{completeness:.1%}</td>')
            html.append(f'</tr>')
        
        html.append('</table>')
        
        return "\\n".join(html)
    
    def _create_visualizations_html(self) -> str:
        """Create visualizations HTML section."""
        viz_files = [
            ("data_completeness.png", "Data Completeness Analysis"),
            ("time_series_overview.png", "Time Series Overview"),
            ("data_type_distribution.png", "Data Type Distribution"),
            ("value_distributions.png", "Value Distributions"),
            ("quality_metrics.png", "Quality Metrics"),
            ("missing_data_patterns.png", "Missing Data Patterns")
        ]
        
        html = []
        for filename, title in viz_files:
            file_path = self.output_dir / filename
            if file_path.exists():
                html.append(f'<div class="visualization">')
                html.append(f'<h4>{title}</h4>')
                html.append(f'<img src="{filename}" alt="{title}">')
                html.append(f'</div>')
        
        return "\\n".join(html)
    
    def _create_validation_html(self, validation_report: Dict) -> str:
        """Create validation results HTML section."""
        html = []
        
        # Overall status
        status = validation_report.get("overall_status", "Unknown")
        status_class = f"status-{status.lower()}" if status.lower() in ["passed", "warning", "failed"] else ""
        html.append(f'<p><strong>Overall Status:</strong> <span class="{status_class}">{status}</span></p>')
        
        # Quality scores
        scores = validation_report.get("quality_scores", {})
        if scores:
            html.append('<h4>Quality Scores</h4>')
            html.append('<table>')
            html.append('<tr><th>Metric</th><th>Score</th></tr>')
            for metric, score in scores.items():
                html.append(f'<tr><td>{metric.title()}</td><td>{score:.1%}</td></tr>')
            html.append('</table>')
        
        # Recommendations
        recommendations = validation_report.get("recommendations", [])
        if recommendations:
            html.append('<h4>Recommendations</h4>')
            html.append('<ul>')
            for rec in recommendations:
                html.append(f'<li>{rec}</li>')
            html.append('</ul>')
        
        return "\\n".join(html)
    
    def _create_pipeline_log_html(self, pipeline_log: Dict) -> str:
        """Create pipeline log HTML section."""
        html = []
        
        # Pipeline status
        status = pipeline_log.get("status", "Unknown")
        html.append(f'<p><strong>Pipeline Status:</strong> {status}</p>')
        
        # Steps completed
        steps = pipeline_log.get("steps_completed", [])
        if steps:
            html.append('<h4>Completed Steps</h4>')
            html.append('<table>')
            html.append('<tr><th>Step</th><th>Summary</th><th>Timestamp</th></tr>')
            for step in steps:
                html.append(f'<tr>')
                html.append(f'<td>{step.get("step", "Unknown")}</td>')
                html.append(f'<td>{step.get("summary", "No summary")}</td>')
                html.append(f'<td>{step.get("timestamp", "Unknown")}</td>')
                html.append(f'</tr>')
            html.append('</table>')
        
        # Errors (if any)
        errors = pipeline_log.get("errors", [])
        if errors:
            html.append('<h4>Errors</h4>')
            html.append('<table>')
            html.append('<tr><th>Step</th><th>Error</th><th>Timestamp</th></tr>')
            for error in errors:
                html.append(f'<tr>')
                html.append(f'<td>{error.get("step", "Unknown")}</td>')
                html.append(f'<td>{error.get("error", "Unknown error")}</td>')
                html.append(f'<td>{error.get("timestamp", "Unknown")}</td>')
                html.append(f'</tr>')
            html.append('</table>')
        
        return "\\n".join(html)


def generate_data_quality_report(
    output_dir: Union[str, Path],
    tidy_data: pd.DataFrame,
    raw_data: Optional[pd.DataFrame] = None,
    cleaned_data: Optional[pd.DataFrame] = None,
    validation_report: Optional[Dict] = None,
    pipeline_log: Optional[Dict] = None
) -> Dict[str, Path]:
    """
    Convenience function to generate a complete data quality report.
    
    Args:
        output_dir: Directory to save report files
        tidy_data: Final tidy dataset
        raw_data: Original raw dataset (optional)
        cleaned_data: Intermediate cleaned dataset (optional)
        validation_report: Validation results (optional)
        pipeline_log: Pipeline execution log (optional)
        
    Returns:
        Dictionary mapping report types to file paths
    """
    reporter = DataQualityReporter(output_dir)
    
    return reporter.generate_full_report(
        raw_data=raw_data,
        cleaned_data=cleaned_data,
        tidy_data=tidy_data,
        validation_report=validation_report,
        pipeline_log=pipeline_log
    )