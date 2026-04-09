from crewai import Task, Agent, Process, Crew
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

geographer = Agent(
    role = "Geography Expert",
    goal = "Explain geographical information and history clearly.",
    backstory = "You are a grography expert, with a passion for culture and world history.",
    llm = GEMINI_MODEL,
    verbose = True
)

geography_task = Task(
    description = "Explain geographical facts about {country}",
    
    expected_output = """Explain three interesting facts about {country} 
    - The capital city of {country}
    - One sentence about local cuisine in {country}
    """,
    agent = geographer,
    output_file = "{country}_facts.txt"
)

crew = Crew(
    agents = [geographer],
    tasks = [geography_task],
    process = Process.sequential,
    verbose = True
)

result = crew.kickoff_for_each(inputs=[
    {"country": "Nigeria"},
    {"country": "Japan"},
    {"country": "Brazil"},
])

print(result)