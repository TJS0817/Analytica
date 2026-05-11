"""Streamlit frontend for the Analytica dashboard application."""

from __future__ import annotations

import html
import json
import os
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from analytica_engine import AnalyticaEngine
from utils import generate_report_docx, generate_report_pdf, safe_execute

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


if load_dotenv is not None:
    load_dotenv()

st.set_page_config(
    page_title="Analytica",
    page_icon="A",
    layout="wide",
)


def inject_styles() -> None:
    """Apply a modern dark visual treatment to the Streamlit app."""
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #07111f;
            --bg-panel: #0d1728;
            --bg-card: rgba(16, 27, 45, 0.92);
            --border: rgba(120, 180, 255, 0.18);
            --text-main: #eff6ff;
            --text-soft: #9fb5d1;
            --accent: #38bdf8;
            --accent-2: #22c55e;
            --shadow: 0 20px 45px rgba(0, 0, 0, 0.30);
        }

        .stApp,
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(
                    circle at top left,
                    rgba(56, 189, 248, 0.12),
                    transparent 30%
                ),
                radial-gradient(
                    circle at top right,
                    rgba(34, 197, 94, 0.10),
                    transparent 28%
                ),
                linear-gradient(180deg, #06101d 0%, #07111f 100%);
            color: var(--text-main);
            font-family: "Space Grotesk", "Segoe UI", sans-serif;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0a1423 0%, #0b1320 100%);
            border-right: 1px solid var(--border);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        .hero-panel,
        .insight-card,
        .section-shell {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 20px;
            box-shadow: var(--shadow);
        }

        .hero-panel {
            padding: 1.5rem;
            margin-bottom: 1.25rem;
        }

        .hero-brand {
            display: flex;
            align-items: center;
            gap: 1.2rem;
        }

        .brand-mark {
            width: 92px;
            height: 92px;
            border-radius: 24px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2.4rem;
            font-weight: 900;
            color: #03111f;
            background: linear-gradient(145deg, #38bdf8 0%, #34d399 100%);
            box-shadow: 0 18px 36px rgba(24, 185, 156, 0.22);
            flex-shrink: 0;
        }

        .brand-copy {
            flex: 1;
        }

        .hero-eyebrow {
            color: var(--accent);
            font-size: 0.82rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            margin-bottom: 0.4rem;
            font-weight: 700;
        }

        .hero-title {
            font-size: 2.2rem;
            font-weight: 800;
            margin: 0;
            color: var(--text-main);
        }

        .hero-copy {
            color: var(--text-soft);
            margin-top: 0.5rem;
            margin-bottom: 0;
            font-size: 1rem;
        }

        .insight-card {
            padding: 1rem 1.1rem;
            min-height: 150px;
            margin-bottom: 1rem;
        }

        .story-card {
            background: linear-gradient(
                180deg,
                rgba(12, 23, 40, 0.95) 0%,
                rgba(8, 18, 32, 0.92) 100%
            );
            border: 1px solid var(--border);
            border-radius: 20px;
            box-shadow: var(--shadow);
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }

        .insight-label {
            color: var(--accent);
            font-size: 0.8rem;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            margin-bottom: 0.6rem;
            font-weight: 700;
        }

        .insight-value {
            color: var(--text-main);
            font-size: 1rem;
            line-height: 1.6;
        }

        .section-shell {
            padding: 1rem;
        }

        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-main);
            margin-bottom: 0.85rem;
        }

        .caption-text {
            color: var(--text-soft);
            font-size: 0.92rem;
        }

        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #38bdf8 0%, #34d399 100%);
            color: #04111d;
            border: 0;
            border-radius: 12px;
            font-weight: 800;
            padding: 0.75rem 1rem;
        }

        .stButton > button:hover {
            color: #04111d;
            filter: brightness(1.05);
        }

        [data-testid="stFileUploader"] {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 0.35rem;
        }

        [data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid var(--border);
            padding: 0.8rem;
            border-radius: 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_uploaded_data(uploaded_file: Any) -> pd.DataFrame:
    """Load CSV or Excel content into a DataFrame."""
    file_name = uploaded_file.name.lower()
    file_bytes = BytesIO(uploaded_file.getvalue())

    if file_name.endswith(".csv"):
        return pd.read_csv(file_bytes)

    if file_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_bytes)

    raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


def render_insights(insights: list[str]) -> None:
    """Render AI insights as dark KPI-style cards."""
    if not insights:
        st.info("No business insights were generated.")
        return

    columns = st.columns(min(3, len(insights)))
    for index, insight in enumerate(insights, start=1):
        target_column = columns[(index - 1) % len(columns)]
        safe_insight = html.escape(insight)
        target_column.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-label">Insight {index}</div>
                <div class="insight-value">{safe_insight}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_charts(figures: list[Any]) -> None:
    """Display Plotly figures in a responsive two-column grid."""
    if not figures:
        st.info("No charts were generated for this dataset.")
        return

    for start_index in range(0, len(figures), 2):
        chart_columns = st.columns(2)
        for column_offset, figure in enumerate(figures[start_index : start_index + 2]):
            chart_columns[column_offset].plotly_chart(
                figure,
                use_container_width=True,
            )


def render_profile_snapshot(profile: dict[str, Any]) -> None:
    """Show a few helpful summary metrics from the generated profile."""
    shape = profile.get("shape", {})
    quality_flags = profile.get("quality_flags", [])
    relationships = profile.get("relationships", {})

    st.subheader("Dataset Snapshot")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Rows", f"{shape.get('rows', 0):,}")
    metric_columns[1].metric("Columns", f"{shape.get('columns', 0):,}")
    metric_columns[2].metric(
        "Measures",
        f"{len(relationships.get('candidate_measures', []))}",
    )
    metric_columns[3].metric("Quality Flags", f"{len(quality_flags)}")


def render_data_story(data_story: str) -> None:
    """Render the data storytelling narrative."""
    if not data_story.strip():
        st.info("No story was generated for this dataset.")
        return

    st.subheader("Data Story")
    story_container = st.container(border=True)
    with story_container:
        st.markdown(data_story)


def render_manager_report(manager_report: str) -> None:
    """Render the full professional report for manager submission."""
    if not manager_report.strip():
        st.info("No manager report was generated for this dataset.")
        return

    st.subheader("Manager Report")
    report_container = st.container(border=True)
    with report_container:
        st.markdown(manager_report)


def render_exports(
    profile: dict[str, Any],
    insights: list[str],
    data_story: str,
    manager_report: str,
    visualization_code: str,
    dataset_name: str,
) -> None:
    """Render download buttons for generated artifacts."""
    safe_name = os.path.splitext(dataset_name)[0] if dataset_name else "analytica"
    profile_json = json.dumps(profile, indent=2)
    insights_text = "\n".join(
        f"{index}. {insight}" for index, insight in enumerate(insights, start=1)
    )
    report_title = f"Analytica Manager Report - {safe_name}"

    pdf_bytes: bytes | None = None
    docx_bytes: bytes | None = None
    export_error: str | None = None

    try:
        pdf_bytes = generate_report_pdf(
            report_markdown=manager_report,
            title=report_title,
            dataset_name=dataset_name,
        )
        docx_bytes = generate_report_docx(
            report_markdown=manager_report,
            title=report_title,
            dataset_name=dataset_name,
        )
    except Exception as exc:
        export_error = str(exc)

    st.subheader("Exports")
    top_row = st.columns(4)
    top_row[0].download_button(
        label="Download Profile JSON",
        data=profile_json,
        file_name=f"{safe_name}_profile.json",
        mime="application/json",
        use_container_width=True,
    )
    top_row[1].download_button(
        label="Download Insights TXT",
        data=insights_text,
        file_name=f"{safe_name}_insights.txt",
        mime="text/plain",
        use_container_width=True,
    )
    top_row[2].download_button(
        label="Download Story MD",
        data=data_story,
        file_name=f"{safe_name}_story.md",
        mime="text/markdown",
        use_container_width=True,
    )
    top_row[3].download_button(
        label="Download Report MD",
        data=manager_report,
        file_name=f"{safe_name}_manager_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

    bottom_row = st.columns(3)
    if pdf_bytes is not None:
        bottom_row[0].download_button(
            label="Download Report PDF",
            data=pdf_bytes,
            file_name=f"{safe_name}_manager_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        bottom_row[0].button(
            "Report PDF Unavailable",
            disabled=True,
            use_container_width=True,
        )

    if docx_bytes is not None:
        bottom_row[1].download_button(
            label="Download Report DOCX",
            data=docx_bytes,
            file_name=f"{safe_name}_manager_report.docx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
            use_container_width=True,
        )
    else:
        bottom_row[1].button(
            "Report DOCX Unavailable",
            disabled=True,
            use_container_width=True,
        )

    bottom_row[2].download_button(
        label="Download Plotly Code",
        data=visualization_code,
        file_name=f"{safe_name}_charts.py",
        mime="text/x-python",
        use_container_width=True,
    )

    if export_error:
        st.warning(
            "PDF/DOCX export is unavailable until the report export dependencies "
            f"are installed correctly. Details: {export_error}"
        )


def main() -> None:
    """Render the main Streamlit application."""
    inject_styles()

    st.markdown(
        """
        <div class="hero-panel">
            <div class="hero-brand">
                <div class="brand-mark">A</div>
                <div class="brand-copy">
                    <div class="hero-eyebrow">Analytica</div>
                    <h1 class="hero-title">AI-Powered Data Science Dashboard</h1>
                    <p class="hero-copy">
                        Upload a CSV or Excel file and let a multi-agent pipeline
                        profile the data, generate visuals, and tell the story
                        behind the numbers.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Workspace")
        ollama_base_url = st.text_input(
            "Ollama Base URL",
            value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            help="Default Ollama local server URL.",
        )
        ollama_model = st.text_input(
            "Ollama Model",
            value=os.getenv("OLLAMA_MODEL", "gemma3:4b"),
            help="Example: gemma3:4b, llama3.1:8b, qwen2.5:7b.",
        )
        graph_options = {
            "Time Series": "time_series",
            "Bar": "bar",
            "Correlation Heatmap": "heatmap",
            "Histogram": "histogram",
            "Scatter": "scatter",
            "Box": "box",
            "Area": "area",
            "Treemap": "treemap",
        }
        preset_options = {
            "Executive": {
                "graph_labels": [
                    "Time Series",
                    "Bar",
                    "Correlation Heatmap",
                    "Treemap",
                ],
                "max_charts": 4,
            },
            "Exploration": {
                "graph_labels": list(graph_options.keys()),
                "max_charts": 6,
            },
            "Anomaly Hunting": {
                "graph_labels": [
                    "Scatter",
                    "Box",
                    "Histogram",
                    "Correlation Heatmap",
                    "Time Series",
                ],
                "max_charts": 5,
            },
        }
        selected_preset = st.selectbox(
            "Dashboard Preset",
            options=list(preset_options.keys()),
            index=0,
            help="One-click layout presets that tune the chart mix.",
        )
        preset_config = preset_options[selected_preset]
        selected_graph_labels = st.multiselect(
            "Preferred Graph Types",
            options=list(graph_options.keys()),
            default=preset_config["graph_labels"],
        )
        max_charts = st.slider(
            "Maximum Charts",
            min_value=2,
            max_value=8,
            value=preset_config["max_charts"],
        )
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx", "xls"],
        )
        run_clicked = st.button("Run Analytica", use_container_width=True)
        st.caption("Install Ollama and pull a model locally to use the AI layer.")

    if uploaded_file is not None:
        try:
            preview_df = load_uploaded_data(uploaded_file)
            st.markdown(
                '<div class="section-shell"><div class="section-title">'
                "Data Preview</div></div>",
                unsafe_allow_html=True,
            )
            st.dataframe(preview_df.head(20), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not read the uploaded file: {exc}")
            return

    if run_clicked:
        if uploaded_file is None:
            st.warning("Please upload a CSV or Excel file before running Analytica.")
            return

        try:
            dataframe = load_uploaded_data(uploaded_file)
            graph_labels = (
                selected_graph_labels or preset_config["graph_labels"]
            )
            viz_preferences = {
                "graph_types": [graph_options[label] for label in graph_labels],
                "max_charts": max_charts,
                "preset": selected_preset,
            }
            engine = AnalyticaEngine(
                model=ollama_model,
                base_url=ollama_base_url,
            )

            with st.spinner("Profiling your dataset and building the dashboard..."):
                result = engine.analyze_dataset(
                    df=dataframe,
                    dataset_name=uploaded_file.name,
                    viz_preferences=viz_preferences,
                )
                execution = safe_execute(
                    code=result["visualization_code"],
                    df=dataframe,
                )
                if not execution.get("success") or not execution.get("figures"):
                    fallback_code = engine.generate_fallback_visualization_code(
                        profile=result["profile"],
                        viz_preferences=viz_preferences,
                    )
                    fallback_execution = safe_execute(
                        code=fallback_code,
                        df=dataframe,
                    )
                    if fallback_execution.get("success"):
                        execution = fallback_execution
                        result["visualization_code"] = fallback_code
                        result["used_fallback_code"] = True

            st.session_state["analytica_result"] = result
            st.session_state["analytica_execution"] = execution
            st.session_state["uploaded_name"] = uploaded_file.name
        except Exception as exc:
            st.error(f"Analytica could not complete the run: {exc}")
            return

    result = st.session_state.get("analytica_result")
    execution = st.session_state.get("analytica_execution")

    if not result or not execution:
        st.markdown(
            '<p class="caption-text">Connect to Ollama, upload a dataset, and run '
            "Analytica to generate insights, stories, and charts.</p>",
            unsafe_allow_html=True,
        )
        return

    profile = result["profile"]
    insights = result["insights"]
    data_story = result["data_story"]
    manager_report = result["manager_report"]
    figures = execution.get("figures", [])
    uploaded_name = st.session_state.get("uploaded_name", "uploaded_dataset")

    render_profile_snapshot(profile)

    st.subheader("AI Insights")
    render_insights(insights)
    render_data_story(data_story)
    render_manager_report(manager_report)

    st.subheader("Interactive Charts")
    if result.get("used_fallback_code"):
        st.info(
            "Analytica rendered deterministic fallback charts after the AI "
            "generated code could not be executed safely."
        )
    elif not execution.get("success"):
        st.warning(
            "The generated visualization code could not be executed safely. "
            "Review the generated code below."
        )
    render_charts(figures)

    render_exports(
        profile=profile,
        insights=insights,
        data_story=data_story,
        manager_report=manager_report,
        visualization_code=result["visualization_code"],
        dataset_name=uploaded_name,
    )

    with st.expander("Profile JSON"):
        st.json(profile)

    with st.expander("Generated Plotly Code"):
        st.code(result["visualization_code"], language="python")

    if execution.get("error"):
        with st.expander("Execution Error Details"):
            st.error(execution["error"])
            if execution.get("traceback"):
                st.code(execution["traceback"], language="text")


if __name__ == "__main__":
    main()
