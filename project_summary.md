# Analytica Project Summary

Analytica is an AI-powered data science dashboard application built with
Streamlit, Pandas, Plotly, and LangChain. It allows a user to upload CSV or
Excel datasets, automatically profile the data, generate interactive charts,
surface business insights, and produce a narrative data story plus a
manager-ready report.

The app uses a multi-agent architecture with separate roles for data profiling,
visualization generation, business insight generation, storytelling, and
reporting. It currently supports local open-source AI models through Ollama,
offers dashboard presets such as Executive, Exploration, and Anomaly Hunting,
and includes exports for JSON, text insights, Markdown reports, PDF, DOCX, and
generated Plotly code.

The project also includes safety features such as guarded execution of
AI-generated Python chart code, deterministic fallback visualizations, unit
tests for execution safety, and a setup script for local installation and
dependency management.
