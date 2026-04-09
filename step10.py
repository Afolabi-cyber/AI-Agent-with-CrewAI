import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import FileReadTool
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# --- Custom tool (Step 8) ---
@tool("Reading Time Estimator")
def estimate_reading_time(text: str) -> str:
    """Estimates reading time for any text based on 200 words per minute.
    Use this to calculate how long it takes to read an article or newsletter."""
    words = len(text.split())
    minutes = round(words / 200, 1)
    return f"Word count: {words} | Estimated reading time: {minutes} minutes"

# --- File tool (Step 5) ---
news_reader = FileReadTool(file_path="news.txt")

# --- Agents (Step 2) ---
researcher = Agent(
    role="Nigerian Tech News Researcher",
    goal="Read and extract key facts from Nigerian tech news stories",
    backstory="""You are a sharp tech journalist based in Lagos who reads 
    news files and extracts the most important facts, figures, and 
    implications from each story.""",
    llm=GEMINI_MODEL,
    tools=[news_reader],
    verbose=True
)

analyst = Agent(
    role="Business Impact Analyst",
    goal="Analyse the business and economic impact of Nigerian tech news",
    backstory="""You are a business analyst who specialises in the Nigerian 
    and African tech ecosystem. You understand how tech developments affect 
    jobs, investment, and everyday Nigerians.""",
    llm=GEMINI_MODEL,
    verbose=True
)

writer = Agent(
    role="Newsletter Writer",
    goal="Write an engaging weekly tech newsletter for a Nigerian audience",
    backstory="""You write the popular 'Lagos Tech Weekly' newsletter. 
    Your writing is warm, clear, and relatable — you explain tech news 
    in a way that excites both developers and non-technical readers.""",
    llm=GEMINI_MODEL,
    verbose=True
)

editor = Agent(
    role="Senior Editor",
    goal="Polish the newsletter, score its quality, and estimate reading time",
    backstory="""You are the editor-in-chief of Lagos Tech Weekly. You have 
    high standards — you fix grammar, improve flow, ensure accuracy, and 
    always give an honest quality score and reading time estimate.""",
    llm=GEMINI_MODEL,
    tools=[estimate_reading_time],
    verbose=True
)

# --- Tasks (Steps 3, 7) ---
research_task = Task(
    description="""Read the news.txt file and extract the key facts from 
    all 3 stories. For each story note: what happened, who is involved, 
    and why it matters. This is for edition: {edition}""",
    expected_output="3 clearly summarised news stories with key facts extracted.",
    agent=researcher
)

analysis_task = Task(
    description="""Using the research, analyse the business impact of each 
    story for Nigerian businesses, workers, and consumers.""",
    expected_output="3 business impact analyses, one per story, 2-3 sentences each.",
    agent=analyst,
    context=[research_task]
)

writing_task = Task(
    description="""Write the {edition} edition of Lagos Tech Weekly. 
    Use the research and analysis to craft an engaging newsletter with:
    - A catchy subject line
    - A warm intro paragraph  
    - 3 story sections (headline + 2-3 paragraph writeup each)
    - A closing sign-off""",
    expected_output="A complete newsletter ready for publication.",
    agent=writer,
    context=[research_task, analysis_task]
)

editing_task = Task(
    description="""Review and polish the newsletter. Then use your reading 
    time tool to estimate how long it takes to read. Finally provide:
    - Quality Score: X/10 with one sentence reason
    - Estimated Reading Time
    - The final polished newsletter""",
    expected_output="""Quality Score: X/10
Reason: [one sentence]
Estimated Reading Time: X minutes
---
[Full polished newsletter]""",
    agent=editor,
    context=[writing_task],
    output_file="newsletter.txt"
)

# --- Crew (Steps 4, 6) ---
crew = Crew(
    agents=[researcher, analyst, writer, editor],
    tasks=[research_task, analysis_task, writing_task, editing_task],
    process=Process.sequential,
    verbose=True
)

# --- Run with inputs (Step 4) ---
result = crew.kickoff(inputs={"edition": "Week 1, April 2025"})
print("\n--- FINAL NEWSLETTER ---")
print(result)