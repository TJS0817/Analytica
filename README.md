# Analytica

Analytica is an AI-powered data science dashboard app built with Streamlit,
Pandas, Plotly, LangChain, and a local open-source Ollama model. It accepts
user-uploaded CSV or Excel files, profiles the dataset, generates interactive
charts, and surfaces business-ready insights through a three-agent workflow.

## Features

- Upload CSV or Excel files directly in the Streamlit UI
- Profile datasets with a dedicated Data Profiler agent
- Generate Plotly visualizations with a Visualization Engineer agent
- Produce concise business insights with a Business Analyst agent
- Generate a data-storytelling narrative for dashboard-ready interpretation
- Generate a professional manager-ready report in Markdown
- Execute AI-generated visualization code through a guarded `safe_execute()`
  helper
- Fall back to deterministic charts when AI-generated code cannot be executed
- Use a modern dark dashboard layout optimized for desktop analysis
- Download generated profile JSON, insights text, story Markdown, report PDF,
  report DOCX, report Markdown, and Plotly code
- Choose from richer chart types including scatter, box, area, and treemap
- Use one-click dashboard presets such as Executive, Exploration, and Anomaly Hunting

## Project Structure

```text
Analytica/
|-- app.py
|-- analytica_engine.py
|-- agents.md
|-- requirements.txt
|-- utils.py
|-- .env.example
|-- .gitignore
|-- setup_analytica.ps1
|-- tests/
|   `-- test_utils.py
`-- sample_data/
    `-- sales_sample.csv
```

## Multi-Agent Architecture

The intelligence layer is split into three agents:

- **Data Profiler**: Reads DataFrame metadata, quality signals, and summary
  statistics, then returns a structured JSON profile.
- **Visualization Engineer**: Converts the JSON profile into executable Plotly
  Python code for dashboard charts.
- **Business Analyst**: Reviews the profile and returns 3 to 5 concise
  business insights or anomaly flags.

See [agents.md](./agents.md) for the full design document.

## Requirements

- Python 3.11 recommended
- Ollama installed locally
- At least one Ollama model pulled locally

## Installation

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and review the Ollama settings:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma3:4b
```

4. Install Ollama and pull the default model:

```bash
ollama pull gemma3:4b
```

You can also change the model directly in the Streamlit sidebar instead of
using `.env`.

## One-Command Windows Setup

If you are using the included Python 3.11 install path on Windows, you can run:

```powershell
.\setup_analytica.ps1
```

This script will:

- Create `.venv`
- Upgrade `pip`
- Install dependencies
- Create `.env` from `.env.example` if needed
- Pull the default Ollama model when `ollama` is available on PATH
- Run a syntax check
- Run the `safe_execute()` unit tests

## Running The App

Start the Streamlit app from the project root:

```bash
streamlit run app.py
```

Then:

1. Confirm Ollama is running locally and the selected model exists.
2. Upload a CSV or Excel file.
3. Click **Run Analytica**.

## Sample Dataset

A small sample dataset is included at
[sample_data/sales_sample.csv](./sample_data/sales_sample.csv) so you can test
the app immediately.

Suggested first run:

1. Launch the app.
2. Upload `sample_data/sales_sample.csv`.
3. Click **Run Analytica** to verify profiling, insight generation, and chart
   rendering.

## Testing And Validation Flow

Use this lightweight smoke-test workflow during development:

1. Install dependencies with `pip install -r requirements.txt`.
2. Run a syntax check:

```bash
python -m py_compile app.py analytica_engine.py utils.py
```

3. Start the app with `streamlit run app.py`.
4. Upload the included sample dataset.
5. Confirm the following:
   - The dataset preview renders.
   - KPI insight cards appear.
   - The data story section renders with narrative markdown.
   - The manager report section renders in a professional format.
   - Plotly charts render in a two-column grid.
   - Export buttons download the profile, insights, story, report, and generated code.
   - PDF and DOCX manager report exports download successfully.
   - The profile JSON and generated code expanders populate correctly.
   - If AI-generated code fails, fallback charts still render.

## Unit Tests

Run the `safe_execute()` test suite with:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## Notes

- The app uses a local Ollama HTTP endpoint for open-source model inference.
- AI calls are wrapped in `try-except` blocks to keep the UI resilient.
- If the model output is invalid or unsafe for execution, Analytica falls back
  to deterministic chart generation and rule-based insights.
