# Explain My Dataset Like I'm 5! 🧒

An AI-powered tool that takes any CSV dataset and explains it in simple, child-friendly language — like you're explaining it to a 5-year-old!

Built with **Streamlit**, **OpenAI GPT-4o-mini**, **Pandas**, and **Plotly**.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41+-red?logo=streamlit&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-green?logo=openai&logoColor=white)

## Features

- **CSV Upload** — Drag and drop any CSV file
- **Auto Analysis** — Detects column types, missing values, stats, and correlations
- **ELI5 Explanations** — GPT-4o-mini explains your data in simple, fun language with emojis
- **Interactive Charts** — Auto-generated Plotly visualizations (bar, histogram, scatter, pie)
- **Sample Data** — Built-in kids-themed dataset to try instantly
- **Re-explain Button** — Get a fresh explanation with different wording
- **No API Key? No Problem** — Still shows data preview, stats, and charts without an API key

## Demo

1. Upload a CSV or click "Try with sample data!"
2. See quick stats (rows, columns, missing values)
3. Read the AI-generated ELI5 explanation
4. Explore interactive charts
5. Dive into column details

## Getting Started

### Prerequisites

- Python 3.9+
- An OpenAI API key ([get one here](https://platform.openai.com/api-keys))

### Installation

1. **Clone the repo**
   ```bash
   git clone https://github.com/AkshayYede/explain-my-dataset-eli5.git
   cd explain-my-dataset-eli5
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your API key**

   Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=sk-your-api-key-here
   ```
   Or paste it directly in the sidebar when the app runs.

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

   The app will open at `http://localhost:8501`.

## Project Structure

```
explain-my-dataset-eli5/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── sample_data.csv     # Sample dataset for testing
├── .env                # API key (not committed)
├── .gitignore          # Ignores .env and cache files
└── README.md           # This file
```

## How It Works

1. **Upload** — User uploads a CSV file
2. **Analyze** — Pandas extracts column types, stats, missing values, and correlations
3. **Prompt** — A structured summary is sent to GPT-4o-mini with an ELI5 system prompt
4. **Explain** — The AI returns a child-friendly explanation with sections like "What is this about?", "Cool things I found!", etc.
5. **Visualize** — Plotly auto-generates relevant charts based on column types

## Tech Stack

| Tool | Purpose |
|------|---------|
| Streamlit | Web UI framework |
| OpenAI API | GPT-4o-mini for ELI5 explanations |
| Pandas | Data analysis and CSV parsing |
| Plotly | Interactive visualizations |
| python-dotenv | Environment variable management |

## License

This project is open source and available under the [MIT License](LICENSE).
