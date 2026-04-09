import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# Agent 1

optimist = Agent(
    role = "Optimist Debater",
    goal = "To debate with optimistic point of view",
    backstory = "You are an experienced debater with many years of of debating from optimistic perspective and always wanting to see things from positive perspective, you are honest, factual and realistic but always positive.",
    llm = GEMINI_MODEL,
    verbose = True,
    max_iter = 3
)

pessimist = Agent(
    role = "Pessimist Debater",
    goal = "To debate with pessimistic point of view",
    backstory = "You are an experienced debater with many years of of debating from pessimistic perspective and always wanting to see things from pessimistic perspective, you are honest, factual and realistic but always pessimistic.",
    llm = GEMINI_MODEL,
    verbose = True,
    max_iter = 3
)

optimist_task = Task(
    description = "Give 2 reasons why social media is good for society.",
    expected_output = "Two sentence paragraph of why social media is good for society",
    agent = optimist
)

pessimist_task = Task(
    description = "Give 2 reasons why social media is harmful for society.",
    expected_output = "Two sentence paragraph of why social media is harmful for society",
    agent = pessimist
)

critic = Crew(
    agents = [optimist, pessimist],
    tasks = [optimist_task, pessimist_task],
    process = Process.sequential,
    verbose = True
)

result = critic.kickoff()
print(result)