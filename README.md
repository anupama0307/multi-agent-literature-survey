# Multi-Agent Literature Survey System

An AI-powered multi-agent framework for automated academic literature search, relevance filtering, multi-dimensional analysis, research gap identification, and comprehensive survey report generation.

---

## 🌟 Key Features

- **Autonomous Agent Pipeline**: Specialized modular agents orchestrated using CrewAI flows:
  - **Planning Agent (`planning_agent.py`)**: Breaks down a research topic into sub-topics and targeted academic search queries.
  - **Paper Search (`paper_search.py`)**: Discovers candidate papers via OpenAlex with metadata, abstracts, and citations.
  - **Relevance Agent (`relevance_agent.py`)**: Evaluates relevance, assigns relevance scores, and filters high-impact literature.
  - **Analysis Agent (`analysis_agent.py`)**: Performs semantic clustering, trend analysis, and citation distribution visualization.
  - **Gap Agent (`gap_agent.py`)**: Identifies underexplored areas, methodology limitations, and future research directions.
  - **Report Agent (`report_agent.py`)**: Synthesizes findings into a publication-ready academic literature survey in Markdown and JSON.
- **Multi-Provider LLM Resilience (`gemini_client.py`)**: Supports Google Gemini with multi-key rotation and automatic fallback to Groq and OpenRouter.
- **Interactive Web Dashboard (`app.py`)**: Built with Streamlit and Plotly for real-time progress tracking, visualizations, and report exports.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
Planning Agent ──────► Search Queries & Sub-topics
    │
    ▼
Paper Search   ──────► OpenAlex Academic Works (Candidate Papers)
    │
    ▼
Relevance Agent ─────► Filtered & Scored Papers
    │
    ▼
Analysis Agent ──────► Trends, Semantic Categorization & Visualizations
    │
    ▼
Gap Agent      ──────► Research Gaps & Future Opportunities
    │
    ▼
Report Agent   ──────► Comprehensive Survey Report (.md & .json)
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10+
- Virtual environment (recommended)

### 2. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/anupama0307/multi-agent-literature-survey.git
cd multi-agent-literature-survey

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Setup

Copy `.env.example` to `.env` and provide your API keys:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional fallbacks
GROQ_API_KEY=your_groq_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### 4. Running the Application

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Or run via the CrewAI orchestrator CLI:

```bash
python crew_orchestrator.py
```

---

## 📁 Repository Structure

```
.
├── app.py                  # Streamlit interactive UI application
├── astar_search.py         # A* graph search for paper prioritisation
├── crew_orchestrator.py    # CrewAI flow orchestrator
├── gemini_client.py        # Multi-provider LLM client with key rotation & fallback
├── paper_search.py         # OpenAlex paper search engine
├── planning_agent.py       # Research plan generator
├── relevance_agent.py      # Relevance scoring and filtering agent
├── analysis_agent.py       # Bibliometric and semantic analysis agent
├── gap_agent.py            # Research gap discovery agent
├── report_agent.py         # Final literature survey report generator
├── papers.csv              # Reference / benchmark paper dataset
├── outputs/                # Directory for generated pipeline artifacts (.gitkeep)
├── requirements.txt        # Python package dependencies
├── .env.example            # Environment variables template
└── .gitignore              # Git ignore rules
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
