import pandas as pd
import numpy as np
import json
from typing import Dict, Any, List
import streamlit as st

class DataProcessor:
    """Handles dataset processing and metadata extraction"""
    
    def process_file(self, uploaded_file) -> Dict[str, Any]:
        """Process uploaded file and extract metadata"""
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        # Read file based on extension
        if file_extension == 'csv':
            df = pd.read_csv(uploaded_file)
        elif file_extension in ['xlsx', 'xls']:
            df = pd.read_excel(uploaded_file)
        elif file_extension == 'json':
            df = pd.read_json(uploaded_file)
        elif file_extension == 'parquet':
            df = pd.read_parquet(uploaded_file)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        # Extract metadata
        metadata = self._extract_metadata(df)
        metadata['dataframe'] = df
        metadata['filename'] = uploaded_file.name
        
        return metadata
    
    def _extract_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Extract comprehensive metadata from dataframe"""
        
        # Basic shape information
        rows, cols = df.shape
        
        # Column information
        columns_info = []
        for col in df.columns:
            col_info = {
                'name': col,
                'dtype': str(df[col].dtype),
                'non_null_count': df[col].count(),
                'null_count': df[col].isnull().sum(),
                'unique_count': df[col].nunique(),
                'is_numeric': pd.api.types.is_numeric_dtype(df[col]),
                'is_datetime': pd.api.types.is_datetime64_any_dtype(df[col])
            }
            
            # Add sample values for non-numeric columns
            if not col_info['is_numeric']:
                sample_values = df[col].dropna().unique()[:5].tolist()
                col_info['sample_values'] = [str(val) for val in sample_values]
            
            columns_info.append(col_info)
        
        # Missing values summary
        missing_summary = {
            'total_missing': df.isnull().sum().sum(),
            'columns_with_missing': df.columns[df.isnull().any()].tolist(),
            'missing_percentage': (df.isnull().sum().sum() / (rows * cols)) * 100
        }
        
        # Sample data (first 5 rows)
        sample_data = df.head(5).to_dict('records')
        
        # Statistical summary for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        stats_summary = {}
        if len(numeric_cols) > 0:
            stats_summary = df[numeric_cols].describe().to_dict()
        
        return {
            'shape': (rows, cols),
            'columns_info': columns_info,
            'missing_summary': missing_summary,
            'missing_count': missing_summary['total_missing'],
            'sample_data': sample_data,
            'stats_summary': stats_summary,
            'numeric_columns': numeric_cols.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist()
        }
    
    def format_dataset_summary(self, metadata: Dict[str, Any]) -> str:
        """Format dataset summary for AI prompt"""
        
        # Format columns info
        columns_info_str = []
        for col in metadata['columns_info'][:15]:  # Limit to first 15 columns
            info = f"{col['name']} ({col['dtype']}) - {col['non_null_count']} non-null"
            if 'sample_values' in col:
                info += f", samples: {col['sample_values'][:3]}"
            columns_info_str.append(info)
        
        if len(metadata['columns_info']) > 15:
            columns_info_str.append(f"... and {len(metadata['columns_info']) - 15} more columns")
        
        # Format missing values
        missing_info = f"{metadata['missing_count']} total missing values ({metadata['missing_summary']['missing_percentage']:.1f}%)"
        if metadata['missing_summary']['columns_with_missing']:
            missing_info += f" in columns: {', '.join(metadata['missing_summary']['columns_with_missing'][:5])}"
        
        # Format sample data
        sample_data_str = json.dumps(metadata['sample_data'][:3], indent=2, default=str)
        
        # Format stats summary
        stats_str = ""
        if metadata['stats_summary']:
            stats_items = []
            for col, stats in list(metadata['stats_summary'].items())[:5]:
                stats_items.append(f"{col}: mean={stats.get('mean', 'N/A'):.2f}, std={stats.get('std', 'N/A'):.2f}")
            stats_str = "\n".join(stats_items)
        
        summary = f"""
- **Shape** → {metadata['shape'][0]} rows × {metadata['shape'][1]} columns
- **Columns & Data Types** → {'; '.join(columns_info_str)}
- **Missing Values** → {missing_info}
- **Sample Rows** → {sample_data_str}
- **Statistical Summary** → {stats_str}
- **Goal** → Generate best visualizations, top insights, and business recommendations.
"""
        
        return summary
