import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# Agent
writer = Agent(
    role="Tech Blog Writer",
    goal="Write clear, engaging short blog posts about technology topics",
    backstory="""You are a tech writer who specialises in explaining 
    complex topics simply. Your writing is conversational, structured, 
    and always ends with a practical takeaway for the reader.""",
    llm=GEMINI_MODEL,
    verbose=True
)

# Task with a very specific expected_output AND output saved to file
blog_task = Task(
    description="""Write a short blog post about why Python is a great 
    first programming language to learn in 2025.""",
    expected_output="""A blog post with exactly this structure:
    - A catchy title (one line)
    - An intro paragraph (3 sentences)
    - 3 bullet points of reasons to learn Python
    - A closing sentence with a call to action""",
    agent=writer,
    output_file="blog_post.txt"  # automatically saves result here
)

crew = Crew(
    agents=[writer],
    tasks=[blog_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()
print("\n--- RESULT ---")
print(result)
print("\n(Also saved to blog_post.txt)")