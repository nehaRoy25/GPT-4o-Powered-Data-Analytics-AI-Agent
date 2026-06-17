import streamlit as st
import pandas as pd
import json
from data_processor import DataProcessor
openai_api_key = st.secrets["OPENAI_API_KEY"]
import os
os.environ["OPENAI_API_KEY"] = openai_api_key
from ai_analyzer import AIAnalyzer
from visualization_generator import VisualizationGenerator

# Configure page
st.set_page_config(
    page_title="AI Data Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

def main():
    st.title("🔥 AI-Powered Data Analytics Dashboard")
    st.markdown("Upload your dataset and get intelligent insights, visualizations, and business recommendations powered by AI")
    
    # Sidebar for file upload and controls
    with st.sidebar:
        st.header("📁 Dataset Upload")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'xls', 'json', 'parquet'],
            help="Supported formats: CSV, Excel, JSON, Parquet"
        )
        
        if uploaded_file is not None:
            try:
                # Process the uploaded file
                processor = DataProcessor()
                dataset_info = processor.process_file(uploaded_file)
                st.session_state.dataset = dataset_info
                
                st.success(f"✅ File uploaded successfully!")
                st.write(f"**Shape:** {dataset_info['shape'][0]} rows × {dataset_info['shape'][1]} columns")
                
                # Analyze button
                if st.button("🚀 Analyze Dataset", type="primary"):
                    with st.spinner("Analyzing dataset with AI..."):
                        analyzer = AIAnalyzer()
                        results = analyzer.analyze_dataset(dataset_info)
                        st.session_state.analysis_results = results
                        st.rerun()
                        
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
        
        # Dataset info section
        if st.session_state.dataset:
            st.header("📋 Dataset Info")
            dataset = st.session_state.dataset
            st.write(f"**Rows:** {dataset['shape'][0]:,}")
            st.write(f"**Columns:** {dataset['shape'][1]:,}")
            st.write(f"**Missing Values:** {dataset['missing_count']:,}")
            
            with st.expander("Column Details"):
                for col_info in dataset['columns_info'][:10]:  # Show first 10 columns
                    st.write(f"• **{col_info['name']}**: {col_info['dtype']}")
                if len(dataset['columns_info']) > 10:
                    st.write(f"... and {len(dataset['columns_info']) - 10} more columns")

    # Main content area
    if st.session_state.analysis_results:
        display_analysis_results()
    elif st.session_state.dataset:
        display_dataset_preview()
    else:
        display_welcome_screen()

def display_welcome_screen():
    st.markdown("""
    ## 🎯 How it works:
    
    1. **Upload your dataset** (CSV, Excel, JSON, or Parquet)
    2. **Click "Analyze Dataset"** to generate AI insights
    3. **Explore visualizations** and business recommendations
    4. **Ask follow-up questions** using natural language
    
    ### ✨ What you'll get:
    - 📊 **Smart Visualizations** - Automatically suggested charts based on your data
    - 🔍 **Key Insights** - AI-discovered patterns, trends, and anomalies
    - 📈 **Statistical Analysis** - Mean, median, correlations, and more
    - 💡 **Business Recommendations** - Actionable suggestions based on findings
    - 💬 **Natural Language Q&A** - Ask questions about your data in plain English
    """)

def display_dataset_preview():
    st.header("📊 Dataset Preview")
    
    dataset = st.session_state.dataset
    df = dataset['dataframe']
    
    # Display basic stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Rows", f"{dataset['shape'][0]:,}")
    with col2:
        st.metric("Total Columns", f"{dataset['shape'][1]:,}")
    with col3:
        st.metric("Missing Values", f"{dataset['missing_count']:,}")
    with col4:
        st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    # Sample data
    st.subheader("🔍 Sample Data")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Column information
    st.subheader("📋 Column Information")
    col_df = pd.DataFrame(dataset['columns_info'])
    st.dataframe(col_df, use_container_width=True)

def display_analysis_results():
    results = st.session_state.analysis_results
    
    # Dashboard headline
    st.header(results.get('dashboard_headline', 'Data Analysis Results'))
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Visualizations", 
        "🔍 Key Insights", 
        "📈 Statistics", 
        "💡 Recommendations",
        "💬 Ask Questions"
    ])
    
    with tab1:
        display_visualizations(results)
    
    with tab2:
        display_insights(results)
    
    with tab3:
        display_statistics(results)
    
    with tab4:
        display_recommendations(results)
        
    with tab5:
        display_qa_interface()

def display_visualizations(results):
    st.subheader("📊 Recommended Visualizations")
    
    viz_generator = VisualizationGenerator()
    dataset = st.session_state.dataset
    
    for i, viz in enumerate(results.get('recommended_visualizations', [])):
        st.markdown(f"### {viz['title']}")
        st.write(f"**Purpose:** {viz['purpose']}")
        
        try:
            fig = viz_generator.create_visualization(
                dataset['dataframe'], 
                viz['graph_type'],
                viz.get('x_axis'),
                viz.get('y_axis'),
                viz['title']
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating visualization: {str(e)}")

def display_insights(results):
    st.subheader("🔍 Key Insights")
    
    insights = results.get('key_insights', [])
    for i, insight in enumerate(insights, 1):
        st.markdown(f"**{i}.** {insight}")
    
    # Important columns
    st.subheader("🎯 Most Important Columns")
    important_cols = results.get('important_columns', [])
    for col in important_cols:
        st.markdown(f"**{col['column']}**: {col['reason']}")
    
    # Correlation analysis
    if results.get('correlation_analysis'):
        st.subheader("🔗 Correlation Analysis")
        for corr in results['correlation_analysis']:
            st.markdown(f"**{' vs '.join(corr['columns'])}** (r={corr['correlation_coefficient']:.2f}): {corr['insight']}")

def display_statistics(results):
    st.subheader("📈 Statistical Summary")
    
    stats = results.get('stats_summary', [])
    if stats:
        stats_df = pd.DataFrame(stats)
        st.dataframe(stats_df, use_container_width=True)
    else:
        st.info("No statistical summaries available for this dataset.")

def display_recommendations(results):
    st.subheader("💡 Business Recommendations")
    
    recommendations = results.get('business_recommendations', [])
    for i, rec in enumerate(recommendations, 1):
        st.markdown(f"**{i}.** {rec}")

def display_qa_interface():
    st.subheader("💬 Ask Questions About Your Data")
    
    # Display chat history
    for i, (question, answer) in enumerate(st.session_state.chat_history):
        with st.container():
            st.markdown(f"**Q{i+1}:** {question}")
            st.markdown(f"**A{i+1}:** {answer}")
            st.divider()
    
    # Question input
    question = st.text_input("Ask a question about your dataset:", placeholder="e.g., What are the top 3 regions by sales?")
    
    if st.button("Ask Question") and question:
        with st.spinner("Thinking..."):
            try:
                analyzer = AIAnalyzer()
                answer = analyzer.answer_question(st.session_state.dataset, question)
                st.session_state.chat_history.append((question, answer))
                st.rerun()
            except Exception as e:
                st.error(f"Error answering question: {str(e)}")

if __name__ == "__main__":
    main()
