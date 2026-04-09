import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# Agent 1, a strict, detail-oriented reviewer

critic = Agent(
    role = "Book",
    goal = "Give honest, well-reasoned opinions on books",
    backstory = """You are a literary critic with 20 years of experience reviewing 
    fiction and non-fiction. You are honest, sometimes blunt, but always fair. 
    You back every opinion with specific reasoning.""",
    llm = GEMINI_MODEL,
    verbose = True,
    max_iter = 3
)

recommender = Agent(
    role = "Book Recommender",
    goal = "Help readers find books they will love",
    backstory = """You are a warm, enthutiastic librarian who has read thousands of books.
    You love matching people with the perfect book and always explain WHY someone would enjoy a recommendation.""",
    llm = GEMINI_MODEL,
    verbose = True,
    max_iter = 3
)

critic_task = Task(
    description = "write a 3-sentence critique of the book titled 'Atomic Habit' by james clear",
    expected_output = "A 3-sentence critique covering what the book does well and any weakness.",
    agent = critic
)

recommend_task = Task(
    description = "Recommend one book similar to 'Atomic Habit' and explain in 2 sentences why someone who liked it will enjoy your recomendations",
    expected_output = "One book titled with a 2-sentence explanation.",
    agent = recommender
)

crew = Crew(
    agents = [critic, recommender],
    tasks = [critic_task, recommend_task],
    process = Process.sequential,
    verbose = True
)

result = crew.kickoff()
print(result)