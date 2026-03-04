import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(
    page_title="Explain My Dataset Like I'm 5",
    page_icon="🧒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── System prompt for ELI5 explanations ──────────────────────────────────────

SYSTEM_PROMPT = """You are a friendly, patient teacher who explains data to 5-year-old children.

Rules:
- Use very simple words (no jargon, no technical terms)
- Compare numbers to things kids know (toys, cookies, friends)
- Use analogies a child would understand
- Be enthusiastic and encouraging
- Use short sentences
- Include fun emojis throughout your explanation
- Structure your response with these sections:
  1. "What is this about?" - What the dataset is about in one simple sentence
  2. "What's inside?" - Explain each column like it's a box of stuff
  3. "Cool things I found!" - Interesting patterns, biggest/smallest values, most common things
  4. "Uh oh, some things are missing!" - Explain missing data simply (only if there are missing values)
  5. "The big picture!" - A one-sentence summary a kid would remember
"""


# ── Dataset analysis engine ──────────────────────────────────────────────────

def analyze_dataset(df):
    """Extract a structured summary from a DataFrame."""
    analysis = {}

    analysis["num_rows"] = df.shape[0]
    analysis["num_cols"] = df.shape[1]
    analysis["column_names"] = list(df.columns)

    columns_info = []
    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isnull().sum()),
            "missing_pct": round(df[col].isnull().sum() / len(df) * 100, 1),
            "unique_count": int(df[col].nunique()),
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            col_info["type"] = "numeric"
            col_info["mean"] = round(float(df[col].mean()), 2)
            col_info["median"] = round(float(df[col].median()), 2)
            col_info["min"] = float(df[col].min())
            col_info["max"] = float(df[col].max())
            col_info["std"] = round(float(df[col].std()), 2)
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            col_info["type"] = "datetime"
            col_info["min_date"] = str(df[col].min())
            col_info["max_date"] = str(df[col].max())
        else:
            col_info["type"] = "categorical"
            col_info["top_values"] = {
                str(k): int(v) for k, v in df[col].value_counts().head(5).items()
            }
            unique_vals = set(df[col].dropna().astype(str).str.lower().unique())
            if unique_vals and unique_vals.issubset(
                {"yes", "no", "true", "false", "0", "1"}
            ):
                col_info["type"] = "boolean-like"

        columns_info.append(col_info)

    analysis["columns"] = columns_info
    analysis["total_missing"] = int(df.isnull().sum().sum())
    analysis["total_cells"] = int(df.shape[0] * df.shape[1])

    # Correlations for numeric columns
    numeric_cols = df.select_dtypes(include="number").columns
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        corr_pairs = corr.where(mask).stack().sort_values(ascending=False)
        if len(corr_pairs) > 0:
            top_corr = corr_pairs.head(3)
            analysis["top_correlations"] = [
                {"col1": idx[0], "col2": idx[1], "value": round(float(val), 3)}
                for idx, val in top_corr.items()
            ]

    return analysis


# ── GPT prompt builder ───────────────────────────────────────────────────────

def build_eli5_prompt(analysis):
    """Convert an analysis dict into a user message for GPT."""
    parts = [
        f"I have a dataset with {analysis['num_rows']} rows and {analysis['num_cols']} columns.",
        f"The columns are: {', '.join(analysis['column_names'])}",
        "\nHere's what I found about each column:",
    ]

    for col in analysis["columns"]:
        line = f"\n- '{col['name']}' ({col['type']}): {col['unique_count']} unique values"
        if col["missing_count"] > 0:
            line += f", {col['missing_count']} missing ({col['missing_pct']}%)"
        if col["type"] == "numeric":
            line += f", ranges from {col['min']} to {col['max']}, average is {col['mean']}"
        elif col["type"] in ("categorical", "boolean-like"):
            top = col.get("top_values", {})
            if top:
                top_items = [f"'{k}' ({v} times)" for k, v in list(top.items())[:3]]
                line += f", most common: {', '.join(top_items)}"
        parts.append(line)

    if analysis.get("top_correlations"):
        parts.append("\nRelationships between numbers:")
        for c in analysis["top_correlations"]:
            direction = "go up together" if c["value"] > 0 else "go in opposite directions"
            strength = "strongly" if abs(c["value"]) > 0.7 else "somewhat"
            parts.append(
                f"- '{c['col1']}' and '{c['col2']}' {strength} {direction} (correlation: {c['value']})"
            )

    parts.append(
        f"\nOverall: {analysis['total_missing']} values are missing out of {analysis['total_cells']} total."
    )

    return "\n".join(parts)


# ── OpenAI API call ──────────────────────────────────────────────────────────

def get_eli5_explanation(client, analysis):
    """Call OpenAI GPT to get an ELI5 explanation of the dataset."""
    user_message = build_eli5_prompt(analysis)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.8,
        max_tokens=1500,
    )

    return response.choices[0].message.content


# ── Visualization generator ──────────────────────────────────────────────────

def render_visualizations(df, analysis):
    """Auto-select and render up to 4 Plotly charts based on column types."""
    st.subheader("Pretty Pictures of Your Data 🎨")

    numeric_cols = [c["name"] for c in analysis["columns"] if c["type"] == "numeric"]
    categorical_cols = [
        c["name"]
        for c in analysis["columns"]
        if c["type"] in ("categorical", "boolean-like")
    ]

    charts_shown = 0
    max_charts = 4

    # Chart 1: Bar chart for first categorical column
    if categorical_cols and charts_shown < max_charts:
        col_name = categorical_cols[0]
        value_counts = df[col_name].value_counts().head(8)
        fig = px.bar(
            x=value_counts.index,
            y=value_counts.values,
            labels={"x": col_name, "y": "How Many"},
            title=f"How many of each {col_name}?",
            color=value_counts.index,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        st.plotly_chart(fig, use_container_width=True)
        charts_shown += 1

    # Chart 2: Histogram for first numeric column
    if numeric_cols and charts_shown < max_charts:
        col_name = numeric_cols[0]
        fig = px.histogram(
            df,
            x=col_name,
            title=f"How {col_name} numbers are spread out",
            color_discrete_sequence=["#FF6B6B"],
            nbins=min(20, df[col_name].nunique()),
        )
        st.plotly_chart(fig, use_container_width=True)
        charts_shown += 1

    # Chart 3: Scatter plot if 2+ numeric columns
    if len(numeric_cols) >= 2 and charts_shown < max_charts:
        col_x, col_y = numeric_cols[0], numeric_cols[1]
        fig = px.scatter(
            df,
            x=col_x,
            y=col_y,
            title=f"Do {col_x} and {col_y} go together?",
            color_discrete_sequence=["#4ECDC4"],
        )
        st.plotly_chart(fig, use_container_width=True)
        charts_shown += 1

    # Chart 4: Pie chart or missing data chart
    if len(categorical_cols) >= 2 and charts_shown < max_charts:
        col_name = categorical_cols[1]
        value_counts = df[col_name].value_counts().head(6)
        fig = px.pie(
            values=value_counts.values,
            names=value_counts.index,
            title=f"The {col_name} pie!",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        st.plotly_chart(fig, use_container_width=True)
        charts_shown += 1
    elif analysis["total_missing"] > 0 and charts_shown < max_charts:
        missing_by_col = df.isnull().sum()
        missing_by_col = missing_by_col[missing_by_col > 0]
        if not missing_by_col.empty:
            fig = px.bar(
                x=missing_by_col.index,
                y=missing_by_col.values,
                title="Missing pieces in our data puzzle 🧩",
                labels={"x": "Column", "y": "Missing Count"},
                color_discrete_sequence=["#FFE66D"],
            )
            st.plotly_chart(fig, use_container_width=True)
            charts_shown += 1

    if charts_shown == 0:
        st.info("This dataset doesn't have enough variety for charts, but that's okay!")


# ── Main application ─────────────────────────────────────────────────────────

def main():
    # Header
    st.title("Explain My Dataset Like I'm 5! 🧒")
    st.markdown("*Upload a CSV file and I'll explain it in super simple words!*")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        api_key_input = st.text_input(
            "🔑 OpenAI API Key",
            type="password",
            help="Paste your OpenAI API key here, or set it in a .env file",
        )

        api_key = api_key_input or os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key == "sk-your-api-key-here":
            st.warning("⚠️ Enter your OpenAI API key to get ELI5 explanations!")
            client = None
        else:
            client = OpenAI(api_key=api_key)

        st.divider()
        st.markdown("**How it works:**")
        st.markdown(
            "1. 📂 Upload a CSV file\n"
            "2. 🔍 I look at all the numbers and words\n"
            "3. 🤖 AI explains it simply!\n"
            "4. 📊 See pretty charts!"
        )

        st.divider()
        use_sample = st.button("🎮 Try with sample data!")

    # File upload
    uploaded_file = st.file_uploader(
        "📁 Drop your CSV file here!",
        type=["csv"],
        help="Upload any CSV file (comma-separated values)",
    )

    # Determine data source
    df = None
    source_name = None

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            source_name = uploaded_file.name
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            try:
                df = pd.read_csv(uploaded_file, encoding="latin-1")
                source_name = uploaded_file.name
            except Exception as e:
                st.error(f"Oops! Couldn't read that file: {e}")
        except Exception as e:
            st.error(f"Oops! Couldn't read that file: {e}")
    elif use_sample:
        sample_path = os.path.join(os.path.dirname(__file__), "sample_data.csv")
        if os.path.exists(sample_path):
            df = pd.read_csv(sample_path)
            source_name = "sample_data.csv"
        else:
            st.error("Sample data file not found!")

    if df is None:
        st.info(
            "👆 Upload a CSV file to get started, or click **'Try with sample data!'** in the sidebar!"
        )
        return

    if len(df) == 0:
        st.warning("This CSV file is empty! Try uploading one with some data in it.")
        return

    # Quick stats
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📋 Rows", f"{len(df):,}")
    col2.metric("📊 Columns", f"{len(df.columns)}")
    col3.metric("❓ Missing Values", f"{df.isnull().sum().sum():,}")
    col4.metric("🏷️ Data Types", f"{df.dtypes.nunique()}")

    st.divider()

    # Data preview
    with st.expander("👀 Peek at the Data", expanded=True):
        st.dataframe(df.head(10), use_container_width=True)

    st.divider()

    # Analysis
    with st.spinner("🔍 Looking at your data really carefully..."):
        analysis = analyze_dataset(df)

    # ELI5 Explanation
    st.subheader("🗣️ The Simple Explanation")

    if client:
        cache_key = f"eli5_{source_name}_{len(df)}"

        if cache_key not in st.session_state:
            with st.spinner("🤔 Asking the AI to explain this in simple words..."):
                try:
                    explanation = get_eli5_explanation(client, analysis)
                    st.session_state[cache_key] = explanation
                except Exception as e:
                    st.error(f"Oops! The AI had a problem: {e}")
                    st.session_state[cache_key] = None

        explanation = st.session_state.get(cache_key)
        if explanation:
            st.markdown(explanation)

        if st.button("🔄 Explain it again! (different words)"):
            with st.spinner("🤔 Thinking of a new way to say it..."):
                try:
                    explanation = get_eli5_explanation(client, analysis)
                    st.session_state[cache_key] = explanation
                    st.rerun()
                except Exception as e:
                    st.error(f"Oops: {e}")
    else:
        st.warning(
            "🔑 Add your OpenAI API key in the sidebar to get the ELI5 explanation!"
        )
        with st.expander("📋 Raw Analysis (for now)"):
            st.json(analysis)

    st.divider()

    # Visualizations
    render_visualizations(df, analysis)

    # Column details (expandable)
    st.divider()
    with st.expander("🔬 Column Details (for grown-ups)"):
        for col_info in analysis["columns"]:
            st.markdown(f"**{col_info['name']}** (`{col_info['type']}`)")
            details = f"- {col_info['unique_count']} unique values"
            if col_info["missing_count"] > 0:
                details += (
                    f"\n- {col_info['missing_count']} missing ({col_info['missing_pct']}%)"
                )
            if col_info["type"] == "numeric":
                details += f"\n- Range: {col_info['min']} to {col_info['max']}"
                details += f"\n- Average: {col_info['mean']}, Median: {col_info['median']}"
            elif col_info.get("top_values"):
                top = col_info["top_values"]
                top_str = ", ".join(
                    [f"{k} ({v})" for k, v in list(top.items())[:3]]
                )
                details += f"\n- Most common: {top_str}"
            st.markdown(details)
            st.markdown("---")


if __name__ == "__main__":
    main()
