import os
import time
from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

gemini_llm = LLM(
    model=GEMINI_MODEL,
    api_key=os.getenv("GEMINI_API_KEY")
)

support_agent = Agent(
    role = "Customer Support Specialist",
    goal = "To provide customer support",
    backstory = "you are a customer support agent giving response to customer complains, reference previous complaints, order number and the resolution promised.",
    llm = GEMINI_MODEL,
    verbose=True
)

halima_support = Task(
    description = "I ordered a blue dress (Order #4521) 2 weeks ago, it hasn't arrived, and customer service has been ignoring my emails.",
    expected_output = "Log compaints and give a resolution response.",
    agent = support_agent
)

crew = Crew(
    agents = [support_agent],
    tasks = [halima_support],
    process = Process.sequential,
    memory=True,
    memory_config={"llm": gemini_llm},
    embedder={
        "provider": "google-generativeai",
        "config": {
            "model": "models/text-embedding-004",
            "task_type": "retrieval_document"
        }
    },
    verbose = True
)

result = crew.kickoff()
print(result)

halima_support2 = Task(
    description = "It's been 3 days since my last complaint. Still no update on my order.",
    expected_output = "previous complaint, order number, and the resolution promised.",
    agent = support_agent,
    output_file = "halima_support.txt"
)

crew2 = Crew(
    agents = [support_agent],
    tasks = [halima_support2],
    process = Process.sequential,
    memory=True,
    memory_config={"llm": gemini_llm},
    embedder={
        "provider": "google-generativeai",
        "config": {
            "model": "models/text-embedding-004",
            "task_type": "retrieval_document"
        }
    },
    verbose = True
)

result2 = crew2.kickoff()
print(result2)