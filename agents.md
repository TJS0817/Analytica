# Analytica Multi-Agent System

## Overview

Analytica uses a focused three-agent architecture to turn uploaded CSV or Excel
files into a polished, interactive dashboard. Each agent has a narrow
responsibility so the system stays modular, explainable, and easier to debug.

Execution flow:

1. The **Data Profiler** inspects the Pandas DataFrame and creates a structured
   JSON summary of the dataset.
2. The **Visualization Engineer** reads that JSON summary and generates Plotly
   Python code for dashboard-ready charts.
3. The **Business Analyst** reviews the same summary and returns concise,
   actionable business insights or anomaly flags.

This design ensures every downstream agent works from the same normalized
representation of the data.

---

## Agent 1: Data Profiler

### Role & Objective

The Data Profiler is responsible for reading the uploaded dataset and
understanding its shape, quality, and likely business meaning. Its objective is
to convert raw DataFrame metadata into a clean JSON summary that other agents
can reliably consume.

### Required Input Context

The Data Profiler receives:

- The in-memory Pandas DataFrame
- Dataset name or uploaded file name
- Column names and inferred data types
- Row and column counts
- Null counts and null percentages
- Numeric summary statistics such as min, max, mean, median, and standard
  deviation
- Unique counts for categorical fields
- Sample values from each column
- Optional user prompt or business context, if provided

### Expected Output Format

The Data Profiler returns **JSON** only.

Example output:

```json
{
  "dataset_name": "sales_q1.xlsx",
  "shape": {
    "rows": 1250,
    "columns": 14
  },
  "columns": [
    {
      "name": "order_date",
      "dtype": "datetime64[ns]",
      "semantic_type": "date",
      "null_count": 0,
      "null_pct": 0.0,
      "unique_count": 87,
      "sample_values": ["2026-01-01", "2026-01-02"]
    },
    {
      "name": "revenue",
      "dtype": "float64",
      "semantic_type": "measure",
      "null_count": 3,
      "null_pct": 0.24,
      "summary_stats": {
        "min": 120.5,
        "max": 9810.2,
        "mean": 2150.3,
        "median": 1980.0,
        "std": 640.8
      }
    }
  ],
  "quality_flags": [
    "Column 'customer_id' appears to be a unique identifier",
    "Column 'region' has moderate missing data"
  ],
  "relationships": {
    "candidate_dimensions": ["region", "segment"],
    "candidate_measures": ["revenue", "profit"],
    "candidate_time_columns": ["order_date"]
  }
}
```

### Tools/Libraries Used

- Pandas
- NumPy
- Python `json`
- LangChain prompt templates
- Local Ollama model for semantic enrichment

---

## Agent 2: Visualization Engineer

### Role & Objective

The Visualization Engineer is responsible for turning the profiler's JSON
summary into executable Python code for interactive Plotly charts. Its
objective is to recommend statistically appropriate visualizations that can be
rendered safely inside Streamlit.

### Required Input Context

The Visualization Engineer receives:

- The JSON summary produced by the Data Profiler
- Candidate dimensions, measures, and date columns
- Column semantic types
- Basic statistical signals such as distributions or correlations
- Optional user intent such as trend analysis, comparisons, or anomaly hunting
- Optional chart count or layout constraints

### Expected Output Format

The Visualization Engineer returns **raw Python code** only.

The generated code should:

- Assume a Pandas DataFrame named `df` already exists
- Use `plotly.express` or `plotly.graph_objects`
- Create figure variables such as `fig_1`, `fig_2`, and so on
- End with a `figures` list so the frontend can render the charts
- Avoid markdown fences and explanatory text

Example output:

```python
fig_1 = px.line(
    df,
    x="order_date",
    y="revenue",
    title="Revenue Trend Over Time",
    template="plotly_dark"
)

fig_2 = px.imshow(
    df[["revenue", "profit", "discount"]].corr(),
    text_auto=True,
    title="Correlation Heatmap",
    template="plotly_dark"
)

figures = [fig_1, fig_2]
```

### Tools/Libraries Used

- Plotly Express
- Plotly Graph Objects
- Pandas
- LangChain prompt templates
- Local Ollama model for code generation

---

## Agent 3: Business Analyst

### Role & Objective

The Business Analyst is responsible for translating the statistical profile into
short, decision-ready commentary. Its objective is to produce 3 to 5 concise
business insights, operational risks, or anomaly flags that help the user
quickly understand what matters in the dataset.

### Required Input Context

The Business Analyst receives:

- The JSON summary produced by the Data Profiler
- Numeric summary statistics
- Missing-data and quality flags
- Signals about concentration, outliers, or unusual distributions
- Optional business domain context such as finance, sales, marketing, or
  operations
- Optional user questions from the dashboard workflow

### Expected Output Format

The Business Analyst returns **raw text** as a short numbered list containing 3
to 5 concise insights.

Example output:

```text
1. Revenue is concentrated in two regions, which suggests regional dependency risk.
2. Profit margin declines as discount values rise, which may indicate over-discounting.
3. Missing values in the churn column could weaken downstream retention analysis.
4. Order activity spikes at month-end, which may reflect reporting-cycle behavior.
```

### Tools/Libraries Used

- LangChain prompt templates
- Local Ollama model
- Pandas-derived summary statistics
- Optional rule-based anomaly helpers

---

## Recommended Orchestration Pattern

1. Streamlit uploads the file and loads it into a Pandas DataFrame.
2. The Data Profiler creates the canonical JSON summary.
3. The Visualization Engineer generates Plotly code from that summary.
4. The Business Analyst generates dashboard insights from the same summary.
5. The frontend executes the visualization code safely and renders both charts
   and insights.

This architecture keeps the intelligence layer modular while minimizing
inconsistencies between narrative outputs and charts.
