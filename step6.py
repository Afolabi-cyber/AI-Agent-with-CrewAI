from crewai import Agent, Task, Process, Crew
from crewai_tools import FileReadTool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

# --- Two specialist agents ---
nutritionist = Agent(
    role="Nutritionist",
    goal="Create healthy, balanced meal plans for people",
    backstory="""You are a certified nutritionist with 10 years of experience. 
    You understand macronutrients, local Nigerian foods, and practical meal 
    planning for busy people.""",
    llm=GEMINI_MODEL,
    verbose=True
)

fitness_coach = Agent(
    role="Fitness Coach",
    goal="Design effective workout plans for different fitness levels",
    backstory="""You are an experienced fitness coach who specialises in 
    home workouts and beginner-friendly exercise programs. You always 
    consider the person's fitness level and available time.""",
    llm=GEMINI_MODEL,
    verbose=True
)

# --- Tasks (NOT assigned to specific agents — manager will decide) ---
meal_task = Task(
    description="Create a 3-day healthy meal plan for a busy office worker in Lagos.",
    expected_output="A 3-day meal plan with breakfast, lunch and dinner for each day.",
    agent=nutritionist  # in hierarchical, manager may reassign — but this is a hint
)

workout_task = Task(
    description="Design a beginner home workout plan for 3 days to complement the meal plan.",
    expected_output="A 3-day workout plan with exercises, sets, and reps for each day.",
    agent=fitness_coach
)

# # --- SEQUENTIAL crew ---
# print("Running SEQUENTIAL crew...")
# sequential_crew = Crew(
#     agents=[nutritionist, fitness_coach],
#     tasks=[meal_task, workout_task],
#     process=Process.sequential,
#     verbose=True
# )

# sequential_result = sequential_crew.kickoff()
# print("\n--- SEQUENTIAL RESULT (last task output) ---")
# print(sequential_result)

# --- HIERARCHICAL crew (replace the sequential crew section) ---
hierarchical_crew = Crew(
    agents=[nutritionist, fitness_coach],
    tasks=[meal_task, workout_task],
    process=Process.hierarchical,
    manager_llm=GEMINI_MODEL,  # the manager uses this model
    verbose=True
)

hierarchical_result = hierarchical_crew.kickoff()
print("\n--- HIERARCHICAL RESULT ---")
print(hierarchical_result)