"""Unit tests for the Analytica execution helpers."""

from __future__ import annotations

import unittest

import pandas as pd

from analytica_engine import AnalyticaEngine
from utils import safe_execute


class SafeExecuteTests(unittest.TestCase):
    """Validate safe execution behavior for model-generated code."""

    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "order_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
                "revenue": [100, 200, 150],
                "profit": [20, 50, 35],
                "region": ["North", "South", "North"],
            }
        )

    def test_safe_execute_returns_figures_for_valid_code(self) -> None:
        code = """
fig_1 = px.line(
    df,
    x="order_date",
    y="revenue",
    template="plotly_dark"
)
figures = [fig_1]
"""
        result = safe_execute(code=code, df=self.df)

        self.assertTrue(result["success"])
        self.assertEqual(len(result["figures"]), 1)
        self.assertIsNone(result["error"])

    def test_safe_execute_blocks_import_statements(self) -> None:
        code = """
import os
figures = []
"""
        result = safe_execute(code=code, df=self.df)

        self.assertFalse(result["success"])
        self.assertIn("Import statements are not allowed", result["error"])

    def test_safe_execute_blocks_eval_calls(self) -> None:
        code = """
value = eval("2 + 2")
figures = []
"""
        result = safe_execute(code=code, df=self.df)

        self.assertFalse(result["success"])
        self.assertIn("Blocked unsafe function call detected: eval", result["error"])

    def test_safe_execute_blocks_dataframe_file_writes(self) -> None:
        code = """
df.to_csv("leak.csv")
figures = []
"""
        result = safe_execute(code=code, df=self.df)

        self.assertFalse(result["success"])
        self.assertIn("Blocked unsafe method call detected: to_csv", result["error"])

    def test_safe_execute_blocks_plotly_file_writes(self) -> None:
        code = """
fig_1 = px.bar(df, x="region", y="revenue", template="plotly_dark")
fig_1.write_html("chart.html")
figures = [fig_1]
"""
        result = safe_execute(code=code, df=self.df)

        self.assertFalse(result["success"])
        self.assertIn(
            "Blocked unsafe method call detected: write_html",
            result["error"],
        )

    def test_safe_execute_handles_runtime_errors(self) -> None:
        code = """
figures = []
raise ValueError("boom")
"""
        result = safe_execute(code=code, df=self.df)

        self.assertFalse(result["success"])
        self.assertIn("ValueError: boom", result["error"])
        self.assertTrue(result["traceback"])

    def test_safe_execute_strips_markdown_fences(self) -> None:
        code = """```python
fig_1 = px.bar(df, x="region", y="revenue", template="plotly_dark")
figures = [fig_1]
```"""
        result = safe_execute(code=code, df=self.df)

        self.assertTrue(result["success"])
        self.assertEqual(len(result["figures"]), 1)

    def test_fallback_visualization_code_executes_successfully(self) -> None:
        engine = AnalyticaEngine()
        profile = engine._build_base_profile(self.df, "test_dataset.csv")
        fallback_code = engine.generate_fallback_visualization_code(
            profile=profile,
            viz_preferences={
                "graph_types": ["bar", "scatter", "histogram", "treemap"],
                "max_charts": 4,
            },
        )

        result = safe_execute(code=fallback_code, df=self.df)

        self.assertTrue(result["success"])
        self.assertGreaterEqual(len(result["figures"]), 1)

    def test_profile_merge_sanitizes_ai_semantics_and_relationships(self) -> None:
        engine = AnalyticaEngine()
        base_profile = engine._build_base_profile(self.df, "test_dataset.csv")
        enriched_profile = {
            "columns": [
                {"name": "region", "semantic_type": "measure"},
                {"name": "profit", "semantic_type": "not-a-real-type"},
            ],
            "relationships": {
                "candidate_measures": ["made_up_column"],
                "candidate_dimensions": ["also_missing"],
                "candidate_time_columns": ["order_date"],
            },
        }

        merged = engine._merge_profiles(base_profile, enriched_profile)
        by_name = {column["name"]: column for column in merged["columns"]}

        self.assertEqual(by_name["region"]["semantic_type"], "dimension")
        self.assertEqual(by_name["profit"]["semantic_type"], "measure")
        self.assertNotIn(
            "made_up_column",
            merged["relationships"]["candidate_measures"],
        )
        self.assertNotIn(
            "also_missing",
            merged["relationships"]["candidate_dimensions"],
        )


if __name__ == "__main__":
    unittest.main()
