from crewai import Agent, Task
from utils.logger import get_logger

logger = get_logger("agents.summarization")

def create_summarization_agent(llm) -> Agent:
    logger.info("[Summarization] Creating agent...")

    agent = Agent(
        role="Expert Content Summarizer",
        goal=(
            "Turn raw research notes into a clean, structured summary. "
            "Strip duplicates, highlight the most important points, and group "
            "content into logical sections."
        ),
        backstory=(
            "You've been writing executive briefings for C-suite leaders for over a decade. "
            "You're known for making complex topics clear and scannable without losing depth. "
            "You never add information that isn't already in the source material."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
    )

    logger.info("[Summarization] Agent ready.")
    return agent

def create_summarization_task(agent: Agent, topic: str, research_task: Task) -> Task:
    logger.info(f"[Summarization] Building task for: '{topic}'")

    task = Task(
        description=(
            f"Summarise the research notes on '{topic}'.\n\n"
            "Steps:\n"
            "1. Read all research notes carefully.\n"
            "2. Remove duplicate and overlapping information.\n"
            "3. Group related findings into 3-5 thematic sections.\n"
            "4. Write a 3-5 sentence executive summary.\n"
            "5. Extract 5-10 key findings as numbered bullet points.\n"
            "6. Pull out specific statistics separately.\n"
            "7. Note the most important observations and implications.\n\n"
            "Output format:\n"
            "## EXECUTIVE SUMMARY\n"
            "[3-5 sentences]\n\n"
            "## MAIN SECTIONS\n"
            "### [Section Title]\n"
            "[Content]\n\n"
            "## KEY FINDINGS\n"
            "[Numbered list]\n\n"
            "## KEY STATISTICS\n"
            "[Data points and numbers]\n\n"
            "## IMPORTANT OBSERVATIONS\n"
            "[Trends and implications]"
        ),
        expected_output=(
            "A structured summary with executive summary, thematic sections, "
            "key findings, statistics, and observations — no redundancy."
        ),
        agent=agent,
        context=[research_task],
    )

    logger.info("[Summarization] Task created.")
    return task
