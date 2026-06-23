from crewai import Agent, Task
from tools.search_tool import web_search_tool
from utils.logger import get_logger

logger = get_logger("agents.fact_checking")

def create_fact_checking_agent(llm) -> Agent:
    logger.info("[FactCheck] Creating agent...")

    agent = Agent(
        role="Senior Fact-Checker",
        goal=(
            "Critically evaluate every major claim from the research summary. "
            "Cross-reference key facts with targeted web searches, assign a confidence "
            "score (0-100%) to each claim, and flag anything unverified."
        ),
        backstory=(
            "You worked as an investigative journalist before moving into research verification. "
            "You treat every claim with healthy scepticism and always look for corroboration "
            "from at least two independent sources. You don't hesitate to mark things "
            "as unverified when the evidence isn't there."
        ),
        tools=[web_search_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=5,
    )

    logger.info("[FactCheck] Agent ready.")
    return agent

def create_fact_checking_task(
    agent: Agent,
    topic: str,
    research_task: Task,
    summarization_task: Task,
) -> Task:
    logger.info(f"[FactCheck] Building task for: '{topic}'")

    task = Task(
        description=(
            f"Fact-check the key claims from the research on '{topic}'.\n\n"
            "Process:\n"
            "1. Extract the 6-10 most important factual claims.\n"
            "2. Run a targeted search for each to find supporting or contradicting evidence.\n"
            "3. Assign a confidence score (0-100%) based on source quality and agreement.\n"
            "4. Label each: VERIFIED, PARTIALLY VERIFIED, or UNVERIFIED.\n"
            "5. Flag any claims that look inaccurate.\n\n"
            "Score guide:\n"
            "  90-100% — confirmed by multiple authoritative sources\n"
            "  70-89%  — confirmed by at least one credible source\n"
            "  50-69%  — some conflicting information\n"
            "  0-49%   — unverified or contradicted\n\n"
            "Output format:\n"
            "## FACT-CHECK RESULTS\n\n"
            "### Claim 1: [exact claim]\n"
            "Status: [VERIFIED / PARTIALLY VERIFIED / UNVERIFIED]\n"
            "Confidence Score: [X%]\n"
            "Verification Source: [URL]\n"
            "Notes: [brief explanation]\n\n"
            "(repeat for each claim)\n\n"
            "## OVERALL RELIABILITY ASSESSMENT\n"
            "[Summary statement]\n\n"
            "## FLAGGED STATEMENTS\n"
            "[Claims requiring caution]\n\n"
            "## AVERAGE CONFIDENCE SCORE\n"
            "[Single integer]"
        ),
        expected_output=(
            "A fact-check report with individual entries per claim, confidence scores, "
            "verification sources, an overall reliability assessment, and flagged statements."
        ),
        agent=agent,
        context=[research_task, summarization_task],
    )

    logger.info("[FactCheck] Task created.")
    return task
