from crewai import Agent, Task, Crew, Process
from crewai_tools import FileReadTool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# --- Three agents ---
researcher = Agent(
    role="Tech Researcher",
    goal="Research topics thoroughly and produce factual, detailed findings",
    backstory="""You are a meticulous researcher who digs deep into topics 
    and always backs claims with specific facts and examples.""",
    llm=GEMINI_MODEL,
    verbose=True
)

writer = Agent(
    role="Content Writer",
    goal="Turn research into engaging, readable articles",
    backstory="""You are a skilled writer who takes raw research and crafts 
    it into clear, compelling content for a general audience.""",
    llm=GEMINI_MODEL,
    verbose=True
)

editor = Agent(
    role="Senior Editor",
    goal="Review and improve written content for quality and clarity",
    backstory="""You are an experienced editor who polishes articles, 
    fixes structure issues, and rates content quality honestly from 1-10.""",
    llm=GEMINI_MODEL,
    verbose=True
)

# --- Task 1: Research (no context needed — this is the starting point) ---
research_task = Task(
    description="Research 3 key facts about how electric cars work. Include how batteries store energy, how the motor converts it to movement, and how regenerative braking works.",
    expected_output="3 clearly explained facts about electric car technology, each 2-3 sentences long.",
    agent=researcher
)

# --- Task 2: Write (receives research as context) ---
writing_task = Task(
    description="Using the research provided, write a short 3-paragraph article about how electric cars work. Make it engaging for someone who knows nothing about cars.",
    expected_output="A 3-paragraph article with a clear intro, body, and conclusion.",
    agent=writer,
    context=[research_task]  # ← writer reads the researcher's output
)

# --- Task 3: Edit (receives BOTH research and article as context) ---
editing_task = Task(
    description="""Review the article written about electric cars. Check it against 
    the original research for accuracy. Fix any issues and give the final article 
    a quality score from 1-10 with a one-sentence reason for your score.""",
    expected_output="""The improved article followed by:
    Quality Score: X/10
    Reason: [one sentence]""",
    agent=editor,
    context=[research_task, writing_task],  # ← editor reads BOTH previous outputs
    output_file="electric_cars_article.txt"
)

crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, editing_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()
print("\n--- FINAL EDITED ARTICLE ---")
print(result)