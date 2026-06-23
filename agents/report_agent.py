from crewai import Agent, Task
from utils.logger import get_logger

logger = get_logger("agents.report")

def create_report_agent(llm) -> Agent:
    logger.info("[Report] Creating agent...")

    agent = Agent(
        role="Research Report Writer",
        goal=(
            "Combine the research notes, summary, and fact-check results into a single "
            "professional research report. Output must be a valid JSON object — nothing else."
        ),
        backstory=(
            "You've authored hundreds of research reports for investors, product teams, "
            "and policy makers. You know how to weave together multiple data sources into "
            "a coherent narrative. You're obsessively precise about JSON formatting "
            "and never include any text outside the JSON object."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
    )

    logger.info("[Report] Agent ready.")
    return agent

def create_report_task(
    agent: Agent,
    topic: str,
    research_task: Task,
    summarization_task: Task,
    fact_checking_task: Task,
) -> Task:
    logger.info(f"[Report] Building task for: '{topic}'")

    task = Task(
        description=(
            f"Write the final research report for: '{topic}'\n\n"
            "Use the research notes, summary, and fact-check results in your context.\n\n"
            "Your response MUST be a single valid JSON object with this exact structure:\n\n"
            "{{\n"
            '  "topic": "exact topic string",\n'
            '  "executive_summary": "3-5 sentence overview",\n'
            '  "key_findings": [\n'
            '    "Finding 1",\n'
            '    "Finding 2",\n'
            '    "...at least 5 total"\n'
            "  ],\n"
            '  "supporting_evidence": [\n'
            '    {{"claim": "...", "evidence": "...", "source": "URL"}}\n'
            "  ],\n"
            '  "fact_check_results": [\n'
            '    {{"claim": "...", "status": "VERIFIED|PARTIALLY VERIFIED|UNVERIFIED", "confidence_score": 85, "notes": "..."}}\n'
            "  ],\n"
            '  "references": [\n'
            '    {{"id": 1, "title": "...", "url": "https://..."}}\n'
            "  ],\n"
            '  "conclusion": "2-4 sentence conclusion",\n'
            '  "overall_confidence_score": 85\n'
            "}}\n\n"
            "Rules:\n"
            "- key_findings: minimum 5 items\n"
            "- supporting_evidence: minimum 3 items\n"
            "- fact_check_results: minimum 5 items\n"
            "- references: minimum 4 items\n"
            "- confidence_score values must be integers 0-100\n"
            "- No text before or after the JSON\n"
            "- No markdown code fences"
        ),
        expected_output=(
            "A single valid JSON object with topic, executive_summary, key_findings, "
            "supporting_evidence, fact_check_results, references, conclusion, and "
            "overall_confidence_score — with no surrounding text."
        ),
        agent=agent,
        context=[research_task, summarization_task, fact_checking_task],
    )

    logger.info("[Report] Task created.")
    return task
