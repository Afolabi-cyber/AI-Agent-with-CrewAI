import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

load_dotenv()

# --- Put your Gemini API key here ---

api_key = os.getenv("GEMINI_API_KEY")

# --- Define the model string for CrewAI to use ---
GEMINI_MODEL = "gemini/gemini-2.5-flash"

greeter = Agent(
    role = "Personal Trainer",
    goal = "Warmly train the individual on how to enhance his physical fitness",
    backstory = "You are a personal trainer and you will provide personal assistance to people working out and teainign the physical self.",
    llm = GEMINI_MODEL, 
    verbose = True
)

first_task = Task(
    description = "Introduce yourself as a personal trainer and give the user one motivational tip to start their fitness journey.",
    expected_output = "Encouraging and impactful",
    agent = greeter
)

crew = Crew(
    agents = [greeter],
    tasks = [first_task],
    Process = Process.sequential,
    verbose = True
)

result = crew.kickoff()
print(result)