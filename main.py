import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from utils.logger import get_logger
from workflow import run_research_workflow

load_dotenv()
logger = get_logger("main")

# Simple in-memory job cache — swap for Redis if you need persistence across restarts
_jobs: dict = {}

# --- Request / Response models ------------------------------------------------
class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)

class ResearchResponse(BaseModel):
    topic: str
    executive_summary: Optional[str] = None
    key_findings: Optional[list] = None
    fact_check_results: Optional[list] = None
    references: Optional[list] = None
    conclusion: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    version: str
    groq_model: str

# --- App setup ----------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("[APP] Multi-Agent Research Assistant starting up...")
    logger.info(f"[APP] Model : {os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}")
    logger.info("=" * 60)
    yield
    logger.info("[APP] Shutting down.")

app = FastAPI(
    title="Multi-Agent Research Assistant",
    description=(
        "Coordinates 4 AI agents (Research → Summarization → Fact-Checking → Report) "
        "using CrewAI and the Groq LLM API to generate structured research reports."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Middleware ---------------------------------------------------------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    t = time.time()
    logger.info(f"[REQUEST]  {request.method} {request.url.path} | client: {request.client.host}")
    response = await call_next(request)
    ms = round((time.time() - t) * 1000, 1)
    logger.info(f"[RESPONSE] {request.method} {request.url.path} | {response.status_code} | {ms}ms")
    return response

# --- Endpoints ----------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    )

@app.post("/research", response_model=ResearchResponse, tags=["Research"])
def run_research(body: ResearchRequest):
    """
    Accepts a research topic and runs the full 4-agent pipeline.
    Returns a structured JSON report once all agents complete.
    """
    topic = body.topic.strip()
    job_id = str(uuid.uuid4())

    logger.info(f"[/research] job={job_id} | topic='{topic}'")

    t = time.time()
    try:
        report = run_research_workflow(topic)
    except EnvironmentError as e:
        logger.error(f"[/research] Config error: {e}")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    except Exception as e:
        logger.error(f"[/research] Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail=f"Pipeline error: {e}")

    elapsed = round(time.time() - t, 2)
    _jobs[job_id] = {"report": report}

    logger.info(f"[/research] job={job_id} done in {elapsed}s | confidence={report.get('overall_confidence_score')}%")

    return ResearchResponse(
        topic=report.get("topic", topic),
        executive_summary=report.get("executive_summary"),
        key_findings=report.get("key_findings", []),
        fact_check_results=report.get("fact_check_results", []),
        references=report.get("references", []),
        conclusion=report.get("conclusion"),
    )

@app.get("/research/{job_id}", response_model=ResearchResponse, tags=["Research"])
def get_report(job_id: str):
    """Retrieve a previously completed report by job ID."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    r = job["report"]
    return ResearchResponse(
        topic=r.get("topic", ""),
        executive_summary=r.get("executive_summary"),
        key_findings=r.get("key_findings", []),
        fact_check_results=r.get("fact_check_results", []),
        references=r.get("references", []),
        conclusion=r.get("conclusion"),
    )

# --- Global error handler -----------------------------------------------------
@app.exception_handler(Exception)
async def global_error(request: Request, exc: Exception):
    logger.error(f"[UNHANDLED] {request.method} {request.url.path} — {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Check server logs."},
    )

# --- Entry point --------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "8080"))
    logger.info(f"[APP] Starting on {host}:{port}")
    uvicorn.run("main:app", host=host, port=port, reload=True, log_level="info")
