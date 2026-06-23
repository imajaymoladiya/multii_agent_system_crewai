# Multi-Agent Research Assistant

A production-ready multi-agent system that generates comprehensive, fact-checked research reports on any given topic. Built with **CrewAI**, **FastAPI**, and the **Groq LLM API**.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Agent Workflow](#agent-workflow)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
- [API Usage](#api-usage)
- [Sample Output](#sample-output)
- [Assumptions Made](#assumptions-made)

---

## Architecture Overview

```
Client
  │
  │  POST /research  {"topic": "..."}
  ▼
┌─────────────────────────────────────────────────────┐
│                   FastAPI (main.py)                 │
│  • Validates request                                │
│  • Assigns job ID                                   │
│  • Calls workflow                                   │
│  • Returns structured JSON response                 │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│              Workflow Orchestrator                  │
│                  (workflow.py)                      │
│                                                     │
│  Builds a CrewAI sequential pipeline of 4 agents   │
│  Each agent receives all prior agents' output       │
│  via the CrewAI context parameter                   │
└──────────────────────┬──────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
   [Research]   [Summarization] [Fact-Check]  [Report]
   Agent  ──►   Agent       ──► Agent     ──► Agent
                                                │
                                                ▼
                                        Final JSON Report
```

**LLM:** All 4 agents share the same Groq-hosted `llama-3.3-70b-versatile` model.  
**Search:** Research and Fact-Checking agents use DuckDuckGo (no API key required).  
**Process:** CrewAI `Process.sequential` — each task waits for the previous to complete before starting.

---

## Agent Workflow

The pipeline runs in strict order. Each stage feeds its output into the next.

### Step 1 — Research Agent
**Role:** Senior Research Analyst

- Runs 3+ targeted DuckDuckGo web searches on the topic
- Collects information from multiple independent sources
- Extracts key insights, statistics, and trends
- Compiles raw notes with source URLs

**Output:** Structured research notes with key findings, source URLs, and data points

---

### Step 2 — Summarization Agent
**Role:** Expert Content Summarizer

- Reads all research notes from Step 1
- Removes duplicate and overlapping content
- Groups related information into logical thematic sections
- Writes a concise executive summary (3–5 sentences)
- Extracts the top 5–10 key findings as numbered bullet points

**Output:** Clean structured summary with sections, key findings, and key statistics

---

### Step 3 — Fact-Checking Agent
**Role:** Senior Fact-Checker

- Picks 6–10 major factual claims from the research and summary
- Runs targeted web searches to verify each claim independently
- Assigns a confidence score (0–100%) to every claim based on source quality
- Labels each claim: `VERIFIED`, `PARTIALLY VERIFIED`, or `UNVERIFIED`
- Flags any statements that appear inaccurate or unsupported

**Confidence Score Guide:**

| Score | Meaning |
|-------|---------|
| 90–100% | Confirmed by multiple authoritative sources |
| 70–89% | Confirmed by at least one credible source |
| 50–69% | Some conflicting information found |
| 0–49% | Unverified or contradicted by sources |

**Output:** Fact-check report with per-claim verdicts, scores, sources, and flagged statements

---

### Step 4 — Report Generation Agent
**Role:** Research Report Writer

- Receives outputs from all 3 previous agents via context
- Synthesises everything into one cohesive professional report
- Outputs a strict, valid JSON object — no surrounding text

**Output:** Final structured JSON report (see [Sample Output](#sample-output))

---

## Project Structure

```
multi-agent-research-assistant/
│
├── main.py                      # FastAPI app — endpoints, middleware, error handling
├── workflow.py                  # Crew orchestration, LLM setup, JSON parsing
│
├── agents/
│   ├── __init__.py
│   ├── research_agent.py        # Agent 1 — web research and note collection
│   ├── summarization_agent.py   # Agent 2 — dedup, structure, summarise
│   ├── fact_checking_agent.py   # Agent 3 — cross-reference and score claims
│   └── report_agent.py          # Agent 4 — final JSON report generation
│
├── tools/
│   ├── __init__.py
│   └── search_tool.py           # DuckDuckGo search tool (CrewAI @tool decorator)
│
├── utils/
│   ├── __init__.py
│   └── logger.py                # Console + rotating file logging setup
│
├── logs/                        # Auto-created; combined.log + per-session files
├── .env                         # API keys and app config (never commit this)
├── .env.example                 # Template for environment variables
└── requirements.txt
```

---

## Setup Instructions

### Prerequisites

- Python 3.10 or higher
- A free Groq API key — get one at [console.groq.com](https://console.groq.com)

---

### 1. Clone the repository

```bash
git clone <repo-url>
cd multi-agent-research-assistant
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv myenv
myenv\Scripts\activate

# macOS / Linux
python -m venv myenv
source myenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

APP_HOST=0.0.0.0
APP_PORT=8080
LOG_LEVEL=INFO
```

### 5. Start the server

```bash
python main.py
```

Or with uvicorn directly:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

The server will be running at `http://localhost:8080`  
Interactive API docs: `http://localhost:8080/docs`

---

## API Usage

### Health Check

```bash
GET /health
```

```bash
curl http://localhost:8080/health
```

**Response:**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "groq_model": "llama-3.3-70b-versatile"
}
```

---

### Run Research Pipeline

```bash
POST /research
Content-Type: application/json
```

```bash
curl -X POST http://localhost:8080/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "Impact of Generative AI on Software Development"}'
```

---

### Retrieve Report by Job ID

```bash
GET /research/{job_id}
```

```bash
curl http://localhost:8080/research/d1a1916c-64f8-47fe-a697-02243cb80555
```

---

## Sample Output

```json
{
  "job_id": "d1a1916c-64f8-47fe-a697-02243cb80555",
  "topic": "Impact of Generative AI on Software Development",
  "status": "completed",
  "elapsed_seconds": 22.08,
  "executive_summary": "The integration of generative AI in software development is poised to revolutionize the industry...",
  "key_findings": [
    "Generative AI can automate repetitive and mundane tasks in software development",
    "Generative AI can generate high-quality code, reducing errors and improving code quality",
    "71% of developers believe generative AI will significantly impact the industry in 5 years",
    "62% of organizations are already using or planning to adopt generative AI",
    "The global generative AI market is projected to grow from $1.4B (2022) to $14.1B by 2027"
  ],
  "supporting_evidence": [
    {
      "claim": "Generative AI can automate repetitive tasks",
      "evidence": "Multiple sources confirm generative AI frees developers for complex work",
      "source": "https://www.mckinsey.com/..."
    }
  ],
  "fact_check_results": [
    {
      "claim": "Generative AI can automate repetitive tasks in software development",
      "status": "VERIFIED",
      "confidence_score": 95,
      "notes": "Supported by multiple authoritative sources including McKinsey and Gartner"
    }
  ],
  "references": [
    { "id": 1, "title": "How Generative AI Can Revolutionize Software Development", "url": "https://www.mckinsey.com/..." },
    { "id": 2, "title": "Gartner Says Generative AI Will Be a Key Technology", "url": "https://www.gartner.com/..." }
  ],
  "conclusion": "Generative AI is set to significantly reshape software development...",
  "overall_confidence_score": 82
}
```

---

## Assumptions Made

### 1. Sequential over Parallel Processing
All 4 agents run in a strict sequence (Research → Summarization → Fact-Check → Report). Each agent depends on the output of the previous one, so parallel execution is not suitable here. This is enforced using CrewAI's `Process.sequential`.

### 2. Shared LLM Instance
All agents use the same `llama-3.3-70b-versatile` model on Groq. A single LLM instance is built once per request and passed to all agents. Separate models per agent were not used to keep costs and latency low.

### 3. DuckDuckGo for Web Search
DuckDuckGo's free search API is used instead of a paid provider (e.g. Serper, Bing). This means occasional `No results` responses on some queries — especially long or specific queries. The agents handle this gracefully and fall back to their trained knowledge when search returns nothing.

### 4. In-Memory Job Store
Completed reports are stored in a Python dictionary (`_jobs`) in memory. This means reports are lost on server restart. For production use, this should be replaced with a persistent store like Redis or a database.

### 5. litellm cache_breakpoint Patch
CrewAI v1.x uses litellm internally for LLM calls. litellm injects a `cache_breakpoint` field into message objects for Anthropic-style prompt caching — but Groq rejects this field. Since `litellm.drop_params = True` only strips top-level parameters (not per-message properties), a targeted patch on `litellm.completion` is applied at startup to strip `cache_breakpoint` from every message before it is sent.

### 6. Groq Free Tier Rate Limits
The free Groq tier allows 100,000 tokens per day. A single full pipeline run consumes approximately 5,000–8,000 tokens depending on the topic complexity. On the free tier, you can run roughly 12–18 reports per day before hitting the daily limit.

### 7. Report JSON Parsing
The Report Agent is instructed to output only a raw JSON object. However, LLMs occasionally wrap output in markdown code fences (` ```json `). A `_parse_json()` utility in `workflow.py` strips these fences before parsing, and falls back to a regex search for the outermost `{...}` block if standard parsing fails.

### 8. No Authentication
The API has no authentication layer. For internal or demo use this is acceptable, but any public deployment should add API key validation or OAuth middleware.
