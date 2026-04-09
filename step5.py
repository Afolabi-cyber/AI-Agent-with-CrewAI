import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import FileReadTool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# Create the tool — point it at your file
menu_reader = FileReadTool(file_path="menu.txt")

# Agent with the tool attached
waiter = Agent(
    role="Restaurant Waiter",
    goal="Help customers understand the menu and make good food choices",
    backstory="""You are a friendly and knowledgeable waiter at a Nigerian 
    restaurant. You know the menu inside out and love helping customers 
    pick meals they'll enjoy. You always mention prices.""",
    llm=GEMINI_MODEL,
    tools=[menu_reader],  # give the agent access to the tool
    verbose=True
)

# Task that requires reading the file
recommendation_task = Task(
    description="""A customer has a budget of ₦6,000 and wants a filling meal 
    with a starter and a main course. Read the menu and recommend the best 
    combination within their budget. Show the price breakdown.""",
    expected_output="""A friendly recommendation with:
    - The recommended starter and its price
    - The recommended main course and its price  
    - Total cost
    - A one-sentence reason why this is a great combination""",
    agent=waiter
)

crew = Crew(
    agents=[waiter],
    tasks=[recommendation_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()
print("\n--- WAITER'S RECOMMENDATION ---")
print(result)