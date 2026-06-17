import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import Optional

class VisualizationGenerator:
    """Generates interactive visualizations using Plotly"""
    
    def create_visualization(self, df: pd.DataFrame, graph_type: str, 
                           x_axis: Optional[str], y_axis: Optional[str], title: str):
        """Create visualization based on specified parameters"""
        
        try:
            if graph_type.lower() == 'bar':
                return self._create_bar_chart(df, x_axis, y_axis, title)
            elif graph_type.lower() == 'line':
                return self._create_line_chart(df, x_axis, y_axis, title)
            elif graph_type.lower() == 'scatter':
                return self._create_scatter_plot(df, x_axis, y_axis, title)
            elif graph_type.lower() == 'histogram':
                return self._create_histogram(df, x_axis, title)
            elif graph_type.lower() == 'heatmap':
                return self._create_heatmap(df, title)
            elif graph_type.lower() == 'box':
                return self._create_box_plot(df, x_axis, y_axis, title)
            elif graph_type.lower() == 'pie':
                return self._create_pie_chart(df, x_axis, title)
            else:
                # Default to bar chart if type not recognized
                return self._create_bar_chart(df, x_axis, y_axis, title)
                
        except Exception as e:
            # Return a simple error visualization
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error creating visualization: {str(e)}",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            fig.update_layout(title=title)
            return fig
    
    def _create_bar_chart(self, df: pd.DataFrame, x_col: Optional[str], y_col: Optional[str], title: str):
        """Create bar chart"""
        if not x_col or x_col not in df.columns:
            x_col = str(df.columns[0])
        if not y_col or y_col not in df.columns:
            # Find a numeric column or use the second column
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            y_col = str(numeric_cols[0]) if len(numeric_cols) > 0 else str(df.columns[1])
        
        # Aggregate data if needed
        if df[x_col].dtype == 'object':
            # Group by categorical variable
            agg_df = df.groupby(x_col)[y_col].sum().reset_index()
            # Limit to top 15 categories
            agg_df = agg_df.nlargest(15, y_col)
        else:
            agg_df = df.head(50)  # Limit rows for performance
        
        fig = px.bar(agg_df, x=x_col, y=y_col, title=title)
        fig.update_layout(xaxis_tickangle=-45)
        return fig
    
    def _create_line_chart(self, df: pd.DataFrame, x_col: Optional[str], y_col: Optional[str], title: str):
        """Create line chart"""
        if not x_col or x_col not in df.columns:
            x_col = str(df.columns[0])
        if not y_col or y_col not in df.columns:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            y_col = str(numeric_cols[0]) if len(numeric_cols) > 0 else str(df.columns[1])
        
        # Sort by x-axis for proper line chart
        plot_df = df.sort_values(x_col).head(1000)  # Limit for performance
        
        fig = px.line(plot_df, x=x_col, y=y_col, title=title)
        return fig
    
    def _create_scatter_plot(self, df: pd.DataFrame, x_col: Optional[str], y_col: Optional[str], title: str):
        """Create scatter plot"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if not x_col or x_col not in df.columns or x_col not in numeric_cols:
            x_col = str(numeric_cols[0]) if len(numeric_cols) > 0 else str(df.columns[0])
        if not y_col or y_col not in df.columns or y_col not in numeric_cols:
            y_col = str(numeric_cols[1]) if len(numeric_cols) > 1 else str(numeric_cols[0])
        
        # Sample data for performance
        plot_df = df.sample(min(1000, len(df)))
        
        fig = px.scatter(plot_df, x=x_col, y=y_col, title=title)
        return fig
    
    def _create_histogram(self, df: pd.DataFrame, x_col: Optional[str], title: str):
        """Create histogram"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if not x_col or x_col not in df.columns or x_col not in numeric_cols:
            x_col = str(numeric_cols[0]) if len(numeric_cols) > 0 else str(df.columns[0])
        
        fig = px.histogram(df, x=x_col, title=title, nbins=30)
        return fig
    
    def _create_heatmap(self, df: pd.DataFrame, title: str):
        """Create correlation heatmap"""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            # No numeric columns, create a placeholder
            fig = go.Figure()
            fig.add_annotation(
                text="No numeric columns available for correlation heatmap",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            fig.update_layout(title=title)
            return fig
        
        # Calculate correlation matrix
        corr_matrix = numeric_df.corr()
        
        fig = px.imshow(
            corr_matrix,
            title=title,
            color_continuous_scale='RdBu_r',
            aspect='auto'
        )
        return fig
    
    def _create_box_plot(self, df: pd.DataFrame, x_col: Optional[str], y_col: Optional[str], title: str):
        """Create box plot"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if not y_col or y_col not in df.columns or y_col not in numeric_cols:
            y_col = str(numeric_cols[0]) if len(numeric_cols) > 0 else str(df.columns[0])
        
        if x_col and x_col in df.columns:
            fig = px.box(df, x=x_col, y=y_col, title=title)
        else:
            fig = px.box(df, y=y_col, title=title)
        
        return fig
    
    def _create_pie_chart(self, df: pd.DataFrame, col: Optional[str], title: str):
        """Create pie chart"""
        if not col or col not in df.columns:
            col = str(df.columns[0])
        
        # Get value counts and limit to top 10
        value_counts = df[col].value_counts().head(10)
        
        fig = px.pie(
            values=value_counts.values,
            names=value_counts.index,
            title=title
        )
        return fig
