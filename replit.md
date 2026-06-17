# Overview

AI-Powered Data Analytics Dashboard is a Streamlit-based web application that provides intelligent data analysis and visualization capabilities. The application allows users to upload datasets in various formats (CSV, Excel, JSON, Parquet) and automatically generates insights, visualizations, and business recommendations using OpenAI's GPT-4o model. The system acts as an AI-powered data scientist that can analyze datasets, identify patterns, suggest optimal visualizations, and provide actionable business insights.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit web framework for rapid prototyping and deployment
- **Layout**: Wide layout with expandable sidebar for file upload controls
- **State Management**: Session state management for maintaining dataset, analysis results, and chat history across user interactions
- **User Interface**: Clean, modern interface with file upload, analysis triggers, and results display

## Backend Architecture
- **Modular Design**: Component-based architecture with separate classes for distinct responsibilities
- **Data Processing Layer**: `DataProcessor` class handles file parsing, metadata extraction, and dataset summarization
- **AI Analysis Layer**: `AIAnalyzer` class integrates with OpenAI GPT-4o for intelligent data analysis and insight generation
- **Visualization Layer**: `VisualizationGenerator` class creates interactive charts using Plotly
- **Error Handling**: Comprehensive exception handling with graceful fallbacks for visualization generation

## Data Flow
1. File upload and format detection (CSV, Excel, JSON, Parquet)
2. Metadata extraction including column types, null values, and statistical summaries
3. AI-powered analysis using structured prompts to GPT-4o
4. Dynamic visualization generation based on AI recommendations
5. Results presentation with insights, recommendations, and interactive charts

## AI Integration Strategy
- **Prompt Engineering**: Master prompt system with structured JSON output requirements
- **Context Injection**: Dynamic dataset summary injection into AI prompts
- **Analysis Framework**: Standardized analysis covering column relevance, visualization planning, insights generation, statistical summaries, and business recommendations
- **Response Structure**: JSON-formatted responses for programmatic consumption

# External Dependencies

## AI Services
- **OpenAI GPT-4o**: Primary AI engine for data analysis and insight generation via OpenAI API
- **Authentication**: Environment variable-based API key management

## Data Processing Libraries
- **Pandas**: Core data manipulation and analysis library
- **NumPy**: Numerical computing support for statistical operations

## Visualization Framework
- **Plotly Express & Graph Objects**: Interactive charting library for dynamic visualizations
- **Chart Types**: Support for bar charts, line plots, scatter plots, histograms, heatmaps, box plots, and pie charts

## Web Framework
- **Streamlit**: Primary web application framework for UI and deployment
- **File Upload**: Multi-format file upload support with type validation

## Data Format Support
- **CSV Files**: Comma-separated values via pandas
- **Excel Files**: XLSX/XLS format support via pandas
- **JSON Files**: JSON data parsing via pandas
- **Parquet Files**: Columnar storage format support via pandas

## Environment Configuration
- **Environment Variables**: API key management through environment variables
- **Configuration**: Streamlit page configuration for layout and branding