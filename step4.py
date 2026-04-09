from crewai import Agent, Task, Process, Crew
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# Agent
explainer = Agent(
    role="Tech Concept Explainer",
    goal="Explain any technical concept in simple, beginner-friendly language",
    backstory="""You are a patient teacher who loves breaking down hard 
    concepts into everyday language. You always use a simple analogy and 
    end with one practical example.""",
    llm=GEMINI_MODEL,
    verbose=True
)

# Task with a placeholder {concept}
explain_task = Task(
    description="""Explain the concept of '{concept}' to a complete beginner. 
    Use one real-world analogy and give one short practical example.""",
    expected_output="""A short explanation with:
    - 1 paragraph explaining the concept simply
    - 1 sentence analogy starting with 'Think of it like...'
    - 1 short practical example""",
    agent=explainer,
    output_file="explanation.txt"
)

crew = Crew(
    agents=[explainer],
    tasks=[explain_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff(inputs={"concept": "API"})
print(result)