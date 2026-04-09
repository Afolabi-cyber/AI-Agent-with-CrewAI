import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

profiler = Agent(
    role="Career Profiler",
    goal="extracts key skills from a job description",
    backstory="You are a carrer profiler who extracts key skills from a job description",
    llm=GEMINI_MODEL,
    verbose=True
)

cv_writer = Agent(
    role="CV Specialist",
    goal="writes a targeted CV",
    backstory="You are a CV Specialist who writes a targeted CV",
    llm=GEMINI_MODEL,
    verbose=True
)

cover_letter_writer = Agent(
    role="Cover Letter Expert",
    goal="writes a cover letter",
    backstory="You are a Cover Letter Expert who writes a cover letter",
    llm=GEMINI_MODEL,
    verbose=True
)

# --- Task 1: Research (no context needed — this is the starting point) ---
profiler_task = Task(
    description="""Extract the 5 most important requirements from the job description.
        Job: Senior Data Analyst at a Lagos fintech company.
        Requirements: Python, SQL, data visualization, 3+ years experience,
        strong communication skills, experience with financial data.
    """,
    expected_output="5 most important requirements from the job description.",
    agent=profiler,
)

cv_writer_task = Task(
    description="Write a CV for a fictional candidate named Chidi Okonkwo.",
    expected_output="Tailored CV to the extracted requirements.",
    agent=cv_writer,
    context=[profiler_task]
)

cover_letter_writer_task = Task(
    description="Write a Write a cover letter for Chidi.",
    expected_output="A Cover letter for Chidi.",
    agent=cover_letter_writer,
    context=[profiler_task, cv_writer_task],
    output_file="chidi_application.txt"
)

crew = Crew(
    agents=[profiler, cv_writer, cover_letter_writer],
    tasks=[profiler_task, cv_writer_task, cover_letter_writer_task],
    process = Process.sequential,
    verbose=True
)

result = crew.kickoff()
print(result)