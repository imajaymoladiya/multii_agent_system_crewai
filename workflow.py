import json
import os
import re
import time
import litellm
from crewai import Crew, Process, LLM
from dotenv import load_dotenv

from agents import (
    create_research_agent, create_research_task,
    create_summarization_agent, create_summarization_task,
    create_fact_checking_agent, create_fact_checking_task,
    create_report_agent, create_report_task,
)
from utils.logger import get_logger, log_agent_start, log_agent_end, log_step

load_dotenv()
logger = get_logger("workflow")

litellm.drop_params = True

_orig_completion = litellm.completion

def _patched_completion(*args, **kwargs):
    if "messages" in kwargs and isinstance(kwargs["messages"], list):
        cleaned = []
        for msg in kwargs["messages"]:
            m = dict(msg)
            m.pop("cache_breakpoint", None)
            if isinstance(m.get("content"), list):
                m["content"] = [
                    {k: v for k, v in block.items() if k != "cache_breakpoint"}
                    if isinstance(block, dict) else block
                    for block in m["content"]
                ]
            cleaned.append(m)
        kwargs["messages"] = cleaned
    return _orig_completion(*args, **kwargs)

litellm.completion = _patched_completion

def _build_llm() -> LLM:
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    if not api_key or api_key == "your_groq_api_key_here":
        raise EnvironmentError("GROQ_API_KEY is missing. Set it in your .env file.")

    logger.info(f"[LLM] Using groq/{model}")
    return LLM(
        model=f"groq/{model}",
        api_key=api_key,
        temperature=0.3,
        max_tokens=4096,
    )

def _parse_json(raw: str) -> dict:
    # Strip markdown fences if the model wrapped the output
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Last resort: find the outermost {...} block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    logger.warning("[Workflow] Could not parse JSON from report output.")
    return {"raw_output": raw}

def run_research_workflow(topic: str) -> dict:
    logger.info("=" * 70)
    logger.info(f"[Workflow] Starting pipeline — topic: '{topic}'")
    logger.info("=" * 70)
    start = time.time()
    llm = _build_llm()

    log_step(logger, 1, 4, "Research Agent")
    log_agent_start(logger, "Research Agent", topic)
    research_agent = create_research_agent(llm)
    research_task = create_research_task(research_agent, topic)

    log_step(logger, 2, 4, "Summarization Agent")
    log_agent_start(logger, "Summarization Agent", topic)
    summarization_agent = create_summarization_agent(llm)
    summarization_task = create_summarization_task(summarization_agent, topic, research_task)

    log_step(logger, 3, 4, "Fact-Checking Agent")
    log_agent_start(logger, "Fact-Checking Agent", topic)
    fact_checking_agent = create_fact_checking_agent(llm)
    fact_checking_task = create_fact_checking_task(
        fact_checking_agent, topic, research_task, summarization_task
    )

    log_step(logger, 4, 4, "Report Agent")
    log_agent_start(logger, "Report Agent", topic)
    report_agent = create_report_agent(llm)
    report_task = create_report_task(
        report_agent, topic, research_task, summarization_task, fact_checking_task
    )

    crew = Crew(
        agents=[research_agent, summarization_agent, fact_checking_agent, report_agent],
        tasks=[research_task, summarization_task, fact_checking_task, report_task],
        process=Process.sequential,
        verbose=True,
    )

    logger.info("[Workflow] Crew assembled — kicking off...")
    crew_result = crew.kickoff()

    raw_research   = research_task.output.raw      if research_task.output      else ""
    raw_summary    = summarization_task.output.raw  if summarization_task.output  else ""
    raw_factcheck  = fact_checking_task.output.raw  if fact_checking_task.output  else ""
    raw_report     = report_task.output.raw         if report_task.output         else str(crew_result)

    log_agent_end(logger, "Research Agent",       raw_research)
    log_agent_end(logger, "Summarization Agent",  raw_summary)
    log_agent_end(logger, "Fact-Checking Agent",  raw_factcheck)
    log_agent_end(logger, "Report Agent",         raw_report)

    report = _parse_json(raw_report)
    report.setdefault("topic", topic)
    report["agent_outputs"] = {
        "research":     raw_research,
        "summarization": raw_summary,
        "fact_checking": raw_factcheck,
    }

    elapsed = round(time.time() - start, 2)
    logger.info(f"[Workflow] Done in {elapsed}s — confidence: {report.get('overall_confidence_score', 'N/A')}%")

    return report
