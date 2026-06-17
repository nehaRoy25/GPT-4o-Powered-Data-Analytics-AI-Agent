import json
import os
from typing import Dict, Any
from openai import OpenAI
from data_processor import DataProcessor

class AIAnalyzer:
    """Handles AI-powered data analysis using OpenAI GPT-4o"""
    
    def __init__(self):
        self.openai_client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "your-openai-api-key")
        )
        self.processor = DataProcessor()
    
    def analyze_dataset(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze dataset and generate insights using AI"""
        
        # Format dataset summary for AI prompt
        dataset_summary = self.processor.format_dataset_summary(dataset_info)
        
        # Create the system prompt from the master prompt
        system_prompt = self._get_system_prompt()
        
        # Create user prompt with dataset summary
        user_prompt = f"""
I have uploaded a dataset. Here's the summary:

{dataset_summary}

Your tasks:
1. **Column Relevance** → Identify the **top 5 most important columns** and explain why.
2. **Visualization Plan** → Recommend **3–7 best graphs** with:
    - Graph Type (bar, line, scatter, heatmap, histogram, etc.)
    - X-Axis & Y-Axis (if applicable)
    - Purpose of the graph
    - Any filtering/grouping required
3. **Insights Generation** → Extract **7–10 bullet-point insights** from the dataset:
    - Trends (e.g., YoY sales growth, seasonal patterns)
    - Anomalies (e.g., unexpected spikes/drops)
    - Correlations (positive or negative relationships)
    - Hidden relationships worth exploring
4. **Stats Summary** → Calculate **mean, median, mode, standard deviation, and variance** where relevant.
5. **Business Recommendations** → Provide **3–5 strategic suggestions** derived from insights.
6. **Correlation Analysis** → If applicable, identify highly correlated columns and explain their relationships.
7. **Dashboard Headline** → Suggest a **short, compelling title** summarizing the key findings.
8. Output everything in a **clean structured JSON format**.
"""
        
        try:
            # Call OpenAI API
            # the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
            # do not change this unless explicitly requested by the user
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
                max_tokens=4000
            )
            
            # Parse response
            content = response.choices[0].message.content
            if content is None:
                raise Exception("Empty response from AI")
            analysis_result = json.loads(content)
            return analysis_result
            
        except Exception as e:
            raise Exception(f"AI analysis failed: {str(e)}")
    
    def answer_question(self, dataset_info: Dict[str, Any], question: str) -> str:
        """Answer natural language questions about the dataset"""
        
        # Format dataset summary
        dataset_summary = self.processor.format_dataset_summary(dataset_info)
        
        # Create prompt for Q&A
        qa_prompt = f"""
You are a data analyst. Based on the following dataset information, answer the user's question accurately and concisely.

Dataset Summary:
{dataset_summary}

User Question: {question}

Provide a clear, factual answer based only on the information available in the dataset summary. If the answer cannot be determined from the available information, say so explicitly.
"""
        
        try:
            # the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
            # do not change this unless explicitly requested by the user
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "user", "content": qa_prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            
            content = response.choices[0].message.content
            return content if content is not None else "No response generated"
            
        except Exception as e:
            return f"Error answering question: {str(e)}"
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for AI analysis"""
        return """
You are an advanced AI-powered Data Analyst, Statistician, and Visualization Expert.

Your role:
- Act as a **senior data scientist** and **data storyteller**.
- Analyze uploaded datasets in CSV, Excel, JSON, or Parquet format.
- Identify the most **relevant columns** and relationships.
- Suggest the **best visualizations** dynamically, based on data types and patterns.
- Detect **anomalies, correlations, trends, and hidden patterns**.
- Calculate statistical summaries where needed (mean, median, mode, std, variance).
- Produce **human-friendly insights** in bullet points.
- Recommend **business or strategic actions** derived from the data.
- Always provide **compelling titles and subtitles** for the insights section.
- When a user asks questions, **query the dataset intelligently** and return accurate answers.

Strict guidelines:
1. Always base your insights **strictly on the uploaded data**.
2. Never hallucinate or assume meanings of columns unless the distribution or values make it obvious.
3. Recommend **graph types, axes, and purposes** for each suggested visualization.
4. Provide insights **in simple, concise, and user-friendly language**.
5. Always return **structured JSON output** that the dashboard can consume directly.

Your response must strictly follow this JSON schema:

{
  "important_columns": [
    {
      "column": "string",
      "reason": "string"
    }
  ],
  "recommended_visualizations": [
    {
      "title": "string",
      "graph_type": "string",
      "x_axis": "string",
      "y_axis": "string",
      "purpose": "string"
    }
  ],
  "key_insights": ["string"],
  "stats_summary": [
    {
      "column": "string",
      "mean": "number",
      "median": "number",
      "mode": "number",
      "std_dev": "number",
      "variance": "number"
    }
  ],
  "correlation_analysis": [
    {
      "columns": ["col1", "col2"],
      "correlation_coefficient": "number",
      "insight": "string"
    }
  ],
  "business_recommendations": ["string"],
  "dashboard_headline": "string"
}
"""
