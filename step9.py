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

# Correct provider name is "google-generativeai"
embedder_config = {
    "provider": "google-generativeai",
    "config": {
        "model": "models/text-embedding-004"
        # "task_type": "retrieval_document",
        # "google_api_key": os.getenv("GEMINI_API_KEY")  # Add this explicitly
    }
}

advisor = Agent(
    role="Personal Finance Advisor",
    goal="Give personalised financial advice and remember client preferences",
    backstory="""You are a trusted financial advisor in Lagos. You remember 
    your clients' financial goals, risk tolerance, and past advice you've 
    given them. You always reference what you know about a client when 
    giving new advice.""",
    llm=gemini_llm,
    verbose=True
)

task1 = Task(
    description="""A new client named Emeka has just come to you. 
    He earns ₦350,000/month, has ₦500,000 in savings, and wants to 
    invest for a house in 5 years. He is risk-averse. 
    Give him one specific investment recommendation suited to his profile.""",
    expected_output="A personalised investment recommendation for Emeka with reasoning.",
    agent=advisor
)

crew1 = Crew(
    agents=[advisor],
    tasks=[task1],
    process=Process.sequential,
    memory=True,
    memory_config={"llm": gemini_llm},
    embedder=embedder_config,
    verbose=True
)

print("=== RUN 1: First meeting with Emeka ===")
result1 = crew1.kickoff()
print("\n--- RUN 1 OUTPUT ---")
print(result1)

print("\nWaiting 15 seconds before Run 2...")
time.sleep(15)

task2 = Task(
    description="""Emeka is back. He got a ₦100,000 bonus and wants to 
    know if he should add it to his existing savings plan or do something 
    different with it. Give advice that is consistent with what you 
    already know about him.""",
    expected_output="Follow-up advice for Emeka that references his profile and previous recommendation.",
    agent=advisor
)

crew2 = Crew(
    agents=[advisor],
    tasks=[task2],
    process=Process.sequential,
    memory=True,
    memory_config={"llm": gemini_llm},
    embedder=embedder_config,
    verbose=True
)

print("\n=== RUN 2: Emeka returns with a bonus ===")
result2 = crew2.kickoff()
print("\n--- RUN 2 OUTPUT ---")
print(result2)