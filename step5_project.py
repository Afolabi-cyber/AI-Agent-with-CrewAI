from crewai import Agent, Task, Crew, Process
from crewai_tools import FileReadTool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

menu_reader = FileReadTool(file_path = "students.txt")

teacher = Agent(
    role="Class Teacher",
    goal="You give a report on students performance",
    backstory="You are a caring teacher but honest about students performance and you will give a report of students performance",
    llm = GEMINI_MODEL,
    tools=[menu_reader],
    verbose = True
)

teacher_task = Task(
    description = "You will be responsible for reading students, identify top students and give a short comment on students",
    expected_output = """You are expected to do the following:
    - Read the students result
    - Identify the top performing student and the student who needs the most help
    - Calculate each student's average score
    - Write a short comment for each student    
    """,
    agent = teacher,
    output_file="report_analysis.txt"
)

crew = Crew(
    agents=[teacher],
    tasks=[teacher_task],
    process=Process.sequential,
    verbose=True
)

result=crew.kickoff()
print(result)