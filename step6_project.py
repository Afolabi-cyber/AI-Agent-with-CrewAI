from crewai import Agent, Crew, Process, Task
from crewai_tools import FileReadTool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

marketer = Agent(
    role="Marketing Strategist",
    goal="You are to create Marketing Strategy",
    backstory="You are a marketing strategist, you are an expert in launching new products",
    llm=GEMINI_MODEL,
    verbose=True
)

developer = Agent(
    role="Tech Lead",
    goal="You are to supervise software development",
    backstory="You are a Tech Lead, you are an expert in planning software development",
    llm=GEMINI_MODEL,
    verbose=True
)

finance_analyst = Agent(
    role="Finance Analyst",
    goal="You are to create budget",
    backstory="You are a Financial Analyst, you are an expert in startup budgeting",
    llm=GEMINI_MODEL,
    verbose=True
)

marketer_task = Task(
    description="Create a 3-point go-to-market strategy for a new food delivery app in Lagos.",
    expected_output = "A 3-point go-to-market strategy for new food delivery app in Lagos",
    agent=marketer
)

developer_task = Task(
    description="List the 5 core features needed to build an MVP for a food delivery app.",
    expected_output = "A 5 core features needed to build an MVP for a food delivery app.",
    agent=developer
)

finance_analyst_task = Task(
    description="Estimate a monthly budget breakdown for a 5-person startup team in Lagos.",
    expected_output = "A monthly budget breakdown for a 5-person startup team in Lagos.",
    agent=finance_analyst,
    output_file="startup_plan.txt"
)

hierarchical_crew = Crew(
    agents = [marketer, developer, finance_analyst],
    tasks = [marketer_task, developer_task, finance_analyst_task],
    process = Process.hierarchical,
    manager_llm=GEMINI_MODEL,
    verbose=True
)

result = hierarchical_crew.kickoff()
print(result)