import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

load_dotenv()

# --- Put your Gemini API key here ---

api_key = os.getenv("GEMINI_API_KEY")

# --- Define the model string for CrewAI to use ---
GEMINI_MODEL = "gemini/gemini-2.5-flash"

# --- Create a simple agent ---
greeter = Agent(
    role="Friendly Greeter",
    goal="Warmly greet the user and introduce yourself",
    backstory="You are a cheerful assistant who loves welcoming new learners.",
    llm=GEMINI_MODEL,
    verbose=True
) 

# --- Give it a task ---
greet_task = Task(
    description="Introduce yourself and welcome the user to their CrewAI learning journey.",
    expected_output="A warm, friendly 2-sentence greeting.",
    agent=greeter
)

# --- Assemble the crew and run it ---
crew = Crew(
    agents=[greeter],
    tasks=[greet_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()
print("\n--- RESULT ---")
print(result)