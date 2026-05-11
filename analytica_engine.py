"""Backend orchestration for the Analytica intelligence layer."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import pandas as pd
import requests
from langchain_core.prompts import PromptTemplate


ALLOWED_SEMANTIC_TYPES = {"date", "measure", "dimension", "identifier", "flag", "text"}


class AnalyticaEngine:
    """Profiles tabular data and generates AI-assisted dashboard assets."""

    def __init__(
        self,
        model: str = "gemma3:4b",
        base_url: str = "http://localhost:11434",
        timeout: int = 180,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.profile_prompt = PromptTemplate.from_template(
            """
            You are the Analytica Data Profiler agent.

            Review the base dataset profile below and return JSON only.
            Do not invent columns, values, or statistics.
            Improve semantic labels, dataset summary language, and quality flags.

            Required rules:
            - Return valid JSON only.
            - Keep the existing shape and column-level metrics intact.
            - Allowed semantic_type values:
              ["date", "measure", "dimension", "identifier", "flag", "text"]
            - Add or refine "dataset_summary", "quality_flags", and
              "recommended_questions".

            Base profile JSON:
            {base_profile}
            """
        )
        self.viz_prompt = PromptTemplate.from_template(
            """
            You are the Analytica Visualization Engineer agent.

            Generate raw Python code only. Do not include markdown fences or
            explanations.

            Requirements:
            - Assume these objects already exist: df, pd, px, go
            - Do not import anything
            - Do not use exec, eval, open, network calls, or file I/O
            - Respect the requested chart types, preset, and max chart count
            - Use the "plotly_dark" template
            - Name figures as fig_1, fig_2, fig_3, ...
            - End with a list named figures

            Visualization request JSON:
            {viz_request_json}
            """
        )
        self.insight_prompt = PromptTemplate.from_template(
            """
            You are the Analytica Business Analyst agent.

            Based on the dataset profile below, produce 3 to 5 concise,
            actionable business insights or anomaly flags.

            Rules:
            - Return plain text only
            - Use a numbered list
            - Keep each line concise
            - Do not fabricate metrics not present in the profile

            Dataset profile JSON:
            {profile_json}
            """
        )
        self.story_prompt = PromptTemplate.from_template(
            """
            You are the Analytica Data Storyteller agent.

            Turn the dataset profile and insight bullets into a short dashboard
            narrative written in business-friendly Markdown.

            Rules:
            - Return Markdown only
            - Use short sections with headings
            - Keep it concise and specific to the profile
            - Include clear "What Happened", "Why It Matters", and
              "Recommended Next Step" sections
            - Do not fabricate metrics not present in the profile

            Dataset profile JSON:
            {profile_json}

            Insights:
            {insights_text}
            """
        )
        self.report_prompt = PromptTemplate.from_template(
            """
            You are the Analytica Reporting Agent.

            Create a professional report in Markdown that can be submitted to a
            manager. The tone should be concise, polished, and executive-ready.

            Requirements:
            - Return Markdown only
            - Include these sections:
              1. Executive Summary
              2. Dataset Overview
              3. Key Findings
              4. Risks and Data Quality Notes
              5. Recommended Actions
            - Use only information present in the profile and insights
            - Do not fabricate metrics

            Dataset profile JSON:
            {profile_json}

            Insights:
            {insights_text}

            Data story:
            {data_story}
            """
        )

    def analyze_dataset(
        self,
        df: pd.DataFrame,
        dataset_name: str = "uploaded_dataset",
        viz_preferences: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the full profiling, visualization, and storytelling workflow."""
        profile = self.profile_data(df=df, dataset_name=dataset_name)
        visualization_code = self.generate_visualization_code(
            profile=profile,
            viz_preferences=viz_preferences,
        )
        insights = self.generate_business_insights(profile=profile)
        data_story = self.generate_data_story(profile=profile, insights=insights)
        manager_report = self.generate_manager_report(
            profile=profile,
            insights=insights,
            data_story=data_story,
        )

        return {
            "profile": profile,
            "visualization_code": visualization_code,
            "insights": insights,
            "data_story": data_story,
            "manager_report": manager_report,
        }

    def profile_data(self, df: pd.DataFrame, dataset_name: str) -> dict[str, Any]:
        """Create a structured dataset profile with AI semantic enrichment."""
        base_profile = self._build_base_profile(df=df, dataset_name=dataset_name)
        prompt = self.profile_prompt.format(
            base_profile=json.dumps(base_profile, indent=2)
        )

        try:
            response_text = self._invoke_ai(
                prompt=prompt,
                instructions=(
                    "You are a precise data profiling assistant. "
                    "Return valid JSON only."
                ),
                max_output_tokens=2400,
                expect_json=True,
            )
            enriched_profile = self._parse_json_response(response_text)
            return self._merge_profiles(base_profile, enriched_profile)
        except Exception:
            return base_profile

    def generate_visualization_code(
        self,
        profile: dict[str, Any],
        viz_preferences: dict[str, Any] | None = None,
    ) -> str:
        """Generate Plotly chart code from the dataset profile."""
        normalized_preferences = self._normalize_viz_preferences(viz_preferences)
        prompt = self.viz_prompt.format(
            viz_request_json=json.dumps(
                {
                    "profile": profile,
                    "viz_preferences": normalized_preferences,
                },
                indent=2,
            )
        )

        try:
            response_text = self._invoke_ai(
                prompt=prompt,
                instructions=(
                    "You generate safe Plotly code for Streamlit dashboards."
                ),
                max_output_tokens=2200,
            )
            cleaned_code = self._strip_code_fences(response_text)
            return cleaned_code or self._build_fallback_visualization_code(
                profile=profile,
                viz_preferences=normalized_preferences,
            )
        except Exception:
            return self._build_fallback_visualization_code(
                profile=profile,
                viz_preferences=normalized_preferences,
            )

    def generate_fallback_visualization_code(
        self,
        profile: dict[str, Any],
        viz_preferences: dict[str, Any] | None = None,
    ) -> str:
        """Expose deterministic chart generation for UI-level recovery paths."""
        return self._build_fallback_visualization_code(
            profile=profile,
            viz_preferences=viz_preferences,
        )

    def generate_business_insights(self, profile: dict[str, Any]) -> list[str]:
        """Generate concise, business-friendly findings from the profile."""
        prompt = self.insight_prompt.format(
            profile_json=json.dumps(profile, indent=2)
        )

        try:
            response_text = self._invoke_ai(
                prompt=prompt,
                instructions=(
                    "You are a concise business analyst focused on decision-ready "
                    "insights."
                ),
                max_output_tokens=700,
            )
            insights = self._parse_numbered_insights(response_text)
            return insights or self._build_fallback_insights(profile)
        except Exception:
            return self._build_fallback_insights(profile)

    def generate_data_story(
        self,
        profile: dict[str, Any],
        insights: list[str],
    ) -> str:
        """Generate a concise Markdown data story for the dashboard."""
        prompt = self.story_prompt.format(
            profile_json=json.dumps(profile, indent=2),
            insights_text="\n".join(
                f"{index}. {insight}" for index, insight in enumerate(insights, start=1)
            ),
        )

        try:
            response_text = self._invoke_ai(
                prompt=prompt,
                instructions=(
                    "You write concise business stories for dashboards in clean "
                    "Markdown."
                ),
                max_output_tokens=900,
            )
            cleaned_story = self._strip_code_fences(response_text)
            return cleaned_story or self._build_fallback_story(profile, insights)
        except Exception:
            return self._build_fallback_story(profile, insights)

    def generate_manager_report(
        self,
        profile: dict[str, Any],
        insights: list[str],
        data_story: str,
    ) -> str:
        """Generate a professional Markdown report for managers."""
        prompt = self.report_prompt.format(
            profile_json=json.dumps(profile, indent=2),
            insights_text="\n".join(
                f"{index}. {insight}" for index, insight in enumerate(insights, start=1)
            ),
            data_story=data_story,
        )

        try:
            response_text = self._invoke_ai(
                prompt=prompt,
                instructions=(
                    "You write polished executive reports in concise Markdown."
                ),
                max_output_tokens=1400,
            )
            cleaned_report = self._strip_code_fences(response_text)
            return cleaned_report or self._build_fallback_report(
                profile=profile,
                insights=insights,
                data_story=data_story,
            )
        except Exception:
            return self._build_fallback_report(
                profile=profile,
                insights=insights,
                data_story=data_story,
            )

    def _invoke_ai(
        self,
        prompt: str,
        instructions: str,
        max_output_tokens: int,
        expect_json: bool = False,
    ) -> str:
        """Call the local Ollama API and return plain text output."""
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "system": instructions,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": max_output_tokens,
            },
        }

        if expect_json:
            payload["format"] = "json"

        try:
            response = requests.post(
                url=f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except Exception as exc:
            raise RuntimeError(
                f"Ollama request failed. Ensure Ollama is running and the model "
                f"'{self.model}' is pulled locally. Details: {exc}"
            ) from exc

        response_data = response.json()
        output_text = str(response_data.get("response", "")).strip()

        if output_text:
            return output_text

        raise RuntimeError("The Ollama response did not contain any text output.")

    def _build_base_profile(
        self, df: pd.DataFrame, dataset_name: str
    ) -> dict[str, Any]:
        """Build a deterministic dataset profile before AI enrichment."""
        columns: list[dict[str, Any]] = []
        quality_flags: list[str] = []

        for column_name in df.columns:
            series = df[column_name]
            column_summary = self._build_column_summary(series=series)
            column_summary["name"] = str(column_name)
            columns.append(column_summary)

            if column_summary["null_pct"] >= 25:
                quality_flags.append(
                    f"Column '{column_name}' has high missingness "
                    f"({column_summary['null_pct']}%)."
                )

            if column_summary["semantic_type"] == "identifier":
                quality_flags.append(
                    f"Column '{column_name}' behaves like an identifier and is "
                    "unlikely to be useful as a chart axis."
                )

        relationships = self._build_relationships(columns=columns)
        dataset_summary = (
            f"The dataset contains {len(df):,} rows and {len(df.columns):,} "
            "columns."
        )

        return {
            "dataset_name": dataset_name,
            "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "dataset_summary": dataset_summary,
            "columns": columns,
            "quality_flags": quality_flags,
            "relationships": relationships,
            "recommended_questions": [
                "Which metrics change the most over time?",
                "Which categories contribute the most to the top measures?",
                "Are there missing-data issues that could distort analysis?",
            ],
        }

    def _build_column_summary(self, series: pd.Series) -> dict[str, Any]:
        """Summarize one column from the incoming DataFrame."""
        non_null = series.dropna()
        null_count = int(series.isna().sum())
        null_pct = round((null_count / len(series) * 100), 2) if len(series) else 0.0
        unique_count = int(non_null.nunique()) if len(non_null) else 0
        semantic_type = self._infer_semantic_type(series)

        summary: dict[str, Any] = {
            "dtype": str(series.dtype),
            "semantic_type": semantic_type,
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": unique_count,
            "sample_values": self._sample_values(non_null),
        }

        if pd.api.types.is_numeric_dtype(series):
            summary["summary_stats"] = {
                "min": self._to_json_number(non_null.min()),
                "max": self._to_json_number(non_null.max()),
                "mean": self._to_json_number(non_null.mean()),
                "median": self._to_json_number(non_null.median()),
                "std": self._to_json_number(non_null.std()),
            }

        if semantic_type in {"dimension", "flag", "text"} and unique_count:
            top_values = (
                non_null.astype(str).value_counts(dropna=True).head(5).to_dict()
            )
            summary["top_values"] = {
                str(key): int(value) for key, value in top_values.items()
            }

        return summary

    def _build_relationships(self, columns: list[dict[str, Any]]) -> dict[str, Any]:
        """Identify candidate roles used by chart and insight generation."""
        candidate_dimensions = [
            column["name"]
            for column in columns
            if column["semantic_type"] in {"dimension", "flag", "text"}
        ]
        candidate_measures = [
            column["name"]
            for column in columns
            if column["semantic_type"] == "measure"
        ]
        candidate_time_columns = [
            column["name"]
            for column in columns
            if column["semantic_type"] == "date"
        ]

        return {
            "candidate_dimensions": candidate_dimensions,
            "candidate_measures": candidate_measures,
            "candidate_time_columns": candidate_time_columns,
        }

    def _infer_semantic_type(self, series: pd.Series) -> str:
        """Infer a simple semantic label from dtype and cardinality."""
        series_name = str(series.name).lower() if series.name is not None else ""
        non_null = series.dropna()
        unique_count = int(non_null.nunique()) if len(non_null) else 0
        unique_ratio = unique_count / max(len(non_null), 1)

        if pd.api.types.is_datetime64_any_dtype(series):
            return "date"

        if "date" in series_name or "time" in series_name:
            return "date"

        if pd.api.types.is_bool_dtype(series):
            return "flag"

        if "id" == series_name or series_name.endswith("_id"):
            return "identifier"

        if unique_ratio > 0.95 and unique_count > 20:
            return "identifier"

        if pd.api.types.is_numeric_dtype(series):
            return "measure"

        avg_length = non_null.astype(str).map(len).mean() if len(non_null) else 0
        if avg_length > 50:
            return "text"

        return "dimension"

    def _sample_values(self, series: pd.Series, limit: int = 5) -> list[Any]:
        """Return a JSON-friendly sample of values from a column."""
        samples: list[Any] = []
        for value in series.head(limit).tolist():
            if isinstance(value, pd.Timestamp):
                samples.append(value.isoformat())
            else:
                samples.append(self._to_json_number(value))
        return samples

    def _to_json_number(self, value: Any) -> Any:
        """Convert Pandas and NumPy scalar values into JSON-friendly types."""
        if value is None or pd.isna(value):
            return None

        if isinstance(value, pd.Timestamp):
            return value.isoformat()

        if hasattr(value, "item"):
            value = value.item()

        if isinstance(value, float) and not math.isfinite(value):
            return None

        return value

    def _parse_json_response(self, response_text: str) -> dict[str, Any]:
        """Parse JSON returned by the model, stripping markdown if needed."""
        cleaned = self._strip_code_fences(response_text)
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        payload = match.group(0) if match else cleaned
        parsed = json.loads(payload)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object from the profiling agent.")
        return parsed

    def _merge_profiles(
        self, base_profile: dict[str, Any], enriched_profile: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge the AI-enriched profile into the deterministic base profile."""
        merged = json.loads(json.dumps(base_profile))
        merged["dataset_summary"] = enriched_profile.get(
            "dataset_summary", merged["dataset_summary"]
        )

        ai_quality_flags = enriched_profile.get("quality_flags", [])
        if isinstance(ai_quality_flags, list):
            merged["quality_flags"] = self._deduplicate_strings(
                merged["quality_flags"] + [str(item) for item in ai_quality_flags]
            )

        ai_questions = enriched_profile.get("recommended_questions", [])
        if isinstance(ai_questions, list):
            merged["recommended_questions"] = self._deduplicate_strings(
                merged["recommended_questions"] + [str(item) for item in ai_questions]
            )

        enriched_columns = enriched_profile.get("columns", [])
        if isinstance(enriched_columns, list):
            by_name = {
                str(column.get("name")): column
                for column in enriched_columns
                if isinstance(column, dict) and column.get("name")
            }
            for column in merged["columns"]:
                ai_column = by_name.get(column["name"])
                if ai_column and ai_column.get("semantic_type"):
                    proposed_semantic_type = str(ai_column["semantic_type"])
                    column["semantic_type"] = self._sanitize_semantic_type(
                        column=column,
                        semantic_type=proposed_semantic_type,
                    )

        merged["relationships"] = self._build_relationships(merged["columns"])

        return merged

    def _sanitize_semantic_type(
        self,
        column: dict[str, Any],
        semantic_type: str,
    ) -> str:
        """Keep AI semantic labels within the trusted profile schema."""
        normalized = semantic_type.strip().lower()
        current = str(column.get("semantic_type", "dimension"))

        if normalized not in ALLOWED_SEMANTIC_TYPES:
            return current

        if normalized == "measure" and "summary_stats" not in column:
            return current

        if normalized == "flag":
            unique_count = int(column.get("unique_count", 0) or 0)
            if unique_count > 2:
                return current

        return normalized

    def _build_fallback_visualization_code(
        self,
        profile: dict[str, Any],
        viz_preferences: dict[str, Any] | None = None,
    ) -> str:
        """Create deterministic Plotly code when the model fails."""
        normalized_preferences = self._normalize_viz_preferences(viz_preferences)
        relationships = profile.get("relationships", {})
        time_columns = relationships.get("candidate_time_columns", [])
        measure_columns = relationships.get("candidate_measures", [])
        dimension_columns = relationships.get("candidate_dimensions", [])

        time_col = time_columns[0] if time_columns else None
        measure_col = measure_columns[0] if measure_columns else None
        dimension_col = dimension_columns[0] if dimension_columns else None
        numeric_cols = measure_columns[:4]
        graph_types = normalized_preferences["graph_types"]
        max_charts = normalized_preferences["max_charts"]

        lines = ["figures = []", "chart_count = 0", f"max_charts = {max_charts}"]
        fig_index = 1

        if "time_series" in graph_types and time_col and measure_col:
            title = f"{measure_col} over time"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    "    trend_df = df.copy()",
                    f"    trend_df[{time_col!r}] = pd.to_datetime(",
                    f"        trend_df[{time_col!r}], errors='coerce'",
                    "    )",
                    "    trend_df = trend_df.dropna(",
                    f"        subset=[{time_col!r}, {measure_col!r}]",
                    "    )",
                    f"    trend_df = trend_df.sort_values({time_col!r})",
                    "    if not trend_df.empty:",
                    f"        fig_{fig_index} = px.line(",
                    "            trend_df,",
                    f"            x={time_col!r},",
                    f"            y={measure_col!r},",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )
            fig_index += 1

        if "bar" in graph_types and dimension_col and measure_col:
            title = f"{measure_col} by {dimension_col}"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    f"    bar_df = df.dropna(subset=[{dimension_col!r}, {measure_col!r}])",
                    "    if not bar_df.empty:",
                    f"        bar_df = bar_df.groupby({dimension_col!r}, as_index=False)[{measure_col!r}].sum()",
                    f"        bar_df = bar_df.sort_values({measure_col!r}, ascending=False)",
                    "        bar_df = bar_df.head(10)",
                    f"        fig_{fig_index} = px.bar(",
                    "            bar_df,",
                    f"            x={dimension_col!r},",
                    f"            y={measure_col!r},",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )
            fig_index += 1

        if "scatter" in graph_types and len(measure_columns) >= 2:
            x_col, y_col = measure_columns[:2]
            color_expr = repr(dimension_col) if dimension_col else "None"
            title = f"{y_col} vs {x_col}"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    f"    scatter_df = df.dropna(subset=[{x_col!r}, {y_col!r}])",
                    "    if not scatter_df.empty:",
                    f"        fig_{fig_index} = px.scatter(",
                    "            scatter_df,",
                    f"            x={x_col!r},",
                    f"            y={y_col!r},",
                    f"            color={color_expr},",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )
            fig_index += 1

        if "histogram" in graph_types and measure_col:
            title = f"Distribution of {measure_col}"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    f"    dist_df = df.dropna(subset=[{measure_col!r}])",
                    "    if not dist_df.empty:",
                    f"        fig_{fig_index} = px.histogram(",
                    "            dist_df,",
                    f"            x={measure_col!r},",
                    "            nbins=30,",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )
            fig_index += 1

        if "box" in graph_types and dimension_col and measure_col:
            title = f"{measure_col} spread by {dimension_col}"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    f"    box_df = df.dropna(subset=[{dimension_col!r}, {measure_col!r}])",
                    "    if not box_df.empty:",
                    f"        fig_{fig_index} = px.box(",
                    "            box_df,",
                    f"            x={dimension_col!r},",
                    f"            y={measure_col!r},",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )
            fig_index += 1

        if "area" in graph_types and time_col and measure_col:
            title = f"Cumulative view of {measure_col}"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    "    area_df = df.copy()",
                    f"    area_df[{time_col!r}] = pd.to_datetime(",
                    f"        area_df[{time_col!r}], errors='coerce'",
                    "    )",
                    "    area_df = area_df.dropna(",
                    f"        subset=[{time_col!r}, {measure_col!r}]",
                    "    )",
                    f"    area_df = area_df.sort_values({time_col!r})",
                    "    if not area_df.empty:",
                    f"        fig_{fig_index} = px.area(",
                    "            area_df,",
                    f"            x={time_col!r},",
                    f"            y={measure_col!r},",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )
            fig_index += 1

        if "heatmap" in graph_types and len(numeric_cols) >= 2:
            title = "Correlation heatmap"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    f"    corr_df = df[{numeric_cols!r}].dropna()",
                    "    if corr_df.shape[1] >= 2 and not corr_df.empty:",
                    "        corr_matrix = corr_df.corr(numeric_only=True)",
                    f"        fig_{fig_index} = px.imshow(",
                    "            corr_matrix,",
                    "            text_auto='.2f',",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )
            fig_index += 1

        if "treemap" in graph_types and dimension_col and measure_col:
            title = f"{measure_col} contribution by {dimension_col}"
            lines.extend(
                [
                    "if chart_count < max_charts:",
                    f"    tree_df = df.dropna(subset=[{dimension_col!r}, {measure_col!r}])",
                    "    if not tree_df.empty:",
                    f"        tree_df = tree_df.groupby({dimension_col!r}, as_index=False)[{measure_col!r}].sum()",
                    f"        fig_{fig_index} = px.treemap(",
                    "            tree_df,",
                    f"            path=[{dimension_col!r}],",
                    f"            values={measure_col!r},",
                    f"            title={title!r},",
                    "            template='plotly_dark'",
                    "        )",
                    f"        figures.append(fig_{fig_index})",
                    "        chart_count += 1",
                ]
            )

        return "\n".join(lines)

    def _build_fallback_insights(self, profile: dict[str, Any]) -> list[str]:
        """Return deterministic insights when the model is unavailable."""
        insights: list[str] = []
        shape = profile.get("shape", {})
        rows = shape.get("rows", 0)
        columns = shape.get("columns", 0)
        relationships = profile.get("relationships", {})
        quality_flags = profile.get("quality_flags", [])

        insights.append(
            f"The dataset contains {rows:,} rows across {columns:,} columns, so it "
            "is large enough to support exploratory dashboarding."
        )

        if quality_flags:
            insights.append(
                f"Data quality needs attention: {quality_flags[0].rstrip('.')}"
            )

        time_columns = relationships.get("candidate_time_columns", [])
        measure_columns = relationships.get("candidate_measures", [])
        dimension_columns = relationships.get("candidate_dimensions", [])

        if time_columns and measure_columns:
            insights.append(
                f"Time-based analysis is available through '{time_columns[0]}', "
                f"which makes trend monitoring for '{measure_columns[0]}' a strong "
                "dashboard candidate."
            )

        if dimension_columns and measure_columns:
            insights.append(
                f"Segmenting '{measure_columns[0]}' by '{dimension_columns[0]}' "
                "should help identify concentration, top performers, or weak areas."
            )

        if not quality_flags and measure_columns:
            insights.append(
                f"The primary measure '{measure_columns[0]}' appears suitable for "
                "clean comparative and distribution analysis."
            )

        return insights[:5]

    def _normalize_viz_preferences(
        self,
        viz_preferences: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Normalize user chart preferences for prompts and fallback logic."""
        default_graph_types = [
            "time_series",
            "bar",
            "heatmap",
            "histogram",
            "scatter",
            "box",
        ]
        allowed_graph_types = {
            "time_series",
            "bar",
            "heatmap",
            "histogram",
            "scatter",
            "box",
            "area",
            "treemap",
        }

        preferences = viz_preferences or {}
        requested_graph_types = preferences.get("graph_types", default_graph_types)
        graph_types = [
            graph_type
            for graph_type in requested_graph_types
            if graph_type in allowed_graph_types
        ]
        if not graph_types:
            graph_types = default_graph_types

        max_charts = preferences.get("max_charts", 4)
        if not isinstance(max_charts, int):
            max_charts = 4
        max_charts = max(2, min(max_charts, 8))

        return {
            "graph_types": graph_types,
            "max_charts": max_charts,
        }

    def _build_fallback_story(
        self,
        profile: dict[str, Any],
        insights: list[str],
    ) -> str:
        """Return a deterministic Markdown story when the model is unavailable."""
        shape = profile.get("shape", {})
        relationships = profile.get("relationships", {})
        time_columns = relationships.get("candidate_time_columns", [])
        measure_columns = relationships.get("candidate_measures", [])
        dimension_columns = relationships.get("candidate_dimensions", [])

        what_happened = (
            f"The dataset contains **{shape.get('rows', 0):,} rows** across "
            f"**{shape.get('columns', 0):,} columns**. "
        )
        if time_columns and measure_columns:
            what_happened += (
                f"It supports trend analysis through `{time_columns[0]}` and "
                f"highlights `{measure_columns[0]}` as a primary measure."
            )
        elif measure_columns:
            what_happened += (
                f"The strongest quantitative signal appears to be "
                f"`{measure_columns[0]}`."
            )
        else:
            what_happened += "The strongest signals are currently categorical."

        why_it_matters = (
            "The dashboard is best used to spot concentration, distribution, and "
            "potential quality issues quickly."
        )
        if dimension_columns and measure_columns:
            why_it_matters += (
                f" Breaking `{measure_columns[0]}` down by `{dimension_columns[0]}` "
                "should reveal which segments drive performance."
            )

        next_step = (
            insights[0]
            if insights
            else "Start by comparing the top measure across the leading categories."
        )

        return (
            "## What Happened\n"
            f"{what_happened}\n\n"
            "## Why It Matters\n"
            f"{why_it_matters}\n\n"
            "## Recommended Next Step\n"
            f"{next_step}"
        )

    def _build_fallback_report(
        self,
        profile: dict[str, Any],
        insights: list[str],
        data_story: str,
    ) -> str:
        """Create a professional fallback report in Markdown."""
        shape = profile.get("shape", {})
        quality_flags = profile.get("quality_flags", [])
        dataset_summary = profile.get("dataset_summary", "Dataset summary unavailable.")
        findings = insights[:5] or [
            "The dataset is suitable for exploratory dashboarding and segment analysis."
        ]
        risk_line = (
            quality_flags[0]
            if quality_flags
            else "No major data quality flags were detected in the base profile."
        )
        action_line = (
            insights[0]
            if insights
            else "Review the leading metric by key segment and monitor trend direction."
        )

        findings_md = "\n".join(
            f"- {finding}" for finding in findings
        )

        return (
            "# Manager Report\n\n"
            "## Executive Summary\n"
            f"{dataset_summary} This report summarizes the most important signals "
            "identified by Analytica for management review.\n\n"
            "## Dataset Overview\n"
            f"- Rows: **{shape.get('rows', 0):,}**\n"
            f"- Columns: **{shape.get('columns', 0):,}**\n"
            f"- Summary: {dataset_summary}\n\n"
            "## Key Findings\n"
            f"{findings_md}\n\n"
            "## Risks and Data Quality Notes\n"
            f"- {risk_line}\n\n"
            "## Recommended Actions\n"
            f"- {action_line}\n"
            "- Validate the most important outliers and segment-level results before "
            "making operational decisions.\n\n"
            "## Narrative Summary\n"
            f"{data_story}"
        )

    def _parse_numbered_insights(self, response_text: str) -> list[str]:
        """Parse a numbered or bulleted insight list from the model response."""
        cleaned = self._strip_code_fences(response_text)
        insights: list[str] = []

        for line in cleaned.splitlines():
            normalized = re.sub(r"^\s*(?:\d+[\).\s-]+|[-*]\s+)", "", line).strip()
            if normalized:
                insights.append(normalized)

        return insights[:5]

    def _strip_code_fences(self, text: str) -> str:
        """Remove triple-backtick fences from a model response."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines)
        return cleaned.strip()

    def _deduplicate_strings(self, values: list[str]) -> list[str]:
        """Deduplicate strings while preserving order."""
        seen: set[str] = set()
        deduped: list[str] = []
        for value in values:
            normalized = value.strip()
            if normalized and normalized not in seen:
                deduped.append(normalized)
                seen.add(normalized)
        return deduped
