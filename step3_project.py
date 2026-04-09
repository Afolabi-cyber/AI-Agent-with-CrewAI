from crewai import Task, Agent, Crew, Process
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

cv_writer = Agent(
    role = "Professional CV Writer",
    goal = "Write a well detailed professional CV",
    backstory = "You are an experienced professional CV writer, who is experienced in writing well-detailed CV for individuals",
    llm = GEMINI_MODEL,
    verbose = True
)

cv_task = Task(
    description = "Write a short professional CV for a fictional person named Amina Yusuf who is a 3-year experience Python developer applying for a senior developer role.",
    expected_output = """
    define the CV to have the following structure;
    - Summary
    - Skills
    - Experience
    - Education
    """,
    agent = cv_writer,
    output_file = "amina_cv.txt"
)

crew = Crew(
    agents = [cv_writer],
    tasks = [cv_task],
    process = Process.sequential,
    verbose = True
)

result = crew.kickoff()
print("AGENT BEGINS")
print(result)
print("AGENT TASK COMPLETED")
