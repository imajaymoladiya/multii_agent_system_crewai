from crewai import Agent, Task
from tools.search_tool import web_search_tool
from utils.logger import get_logger

logger = get_logger("agents.research")

def create_research_agent(llm) -> Agent:
    logger.info("[Research] Creating agent...")

    agent = Agent(
        role="Senior Research Analyst",
        goal=(
            "Conduct in-depth web research on the given topic. "
            "Collect information from multiple reliable sources, pull out key insights, "
            "spot trends, and compile structured notes with source URLs."
        ),
        backstory=(
            "You've spent years gathering intelligence for think-tanks and consulting firms. "
            "You know how to cut through noise, find credible data, and always back every "
            "claim with a source. You never fabricate statistics."
        ),
        tools=[web_search_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=5,
    )

    logger.info("[Research] Agent ready.")
    return agent

def create_research_task(agent: Agent, topic: str) -> Task:
    logger.info(f"[Research] Building task for: '{topic}'")

    task = Task(
        description=(
            f"Research this topic thoroughly: '{topic}'\n\n"
            "Run at least 3 separate web searches using different angle queries.\n\n"
            "Cover:\n"
            "1. Current state and overview\n"
            "2. Key stats, data points, and recent news\n"
            "3. Expert opinions and industry trends\n"
            "4. Real-world examples and use cases\n"
            "5. Challenges, risks, and future outlook\n\n"
            "Tag every fact with its source URL.\n\n"
            "Output format:\n"
            "## RESEARCH NOTES\n"
            "[Detailed notes by subtopic]\n\n"
            "## KEY FINDINGS\n"
            "[Bullet list of top insights]\n\n"
            "## SOURCE URLS\n"
            "[Numbered list of all sources]\n\n"
            "## STATISTICS & DATA POINTS\n"
            "[Specific numbers, percentages, and dates]"
        ),
        expected_output=(
            "Comprehensive research notes with key findings, numbered source URLs, "
            "and specific statistics — all in clearly labelled sections."
        ),
        agent=agent,
    )

    logger.info("[Research] Task created.")
    return task
