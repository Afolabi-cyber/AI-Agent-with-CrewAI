import os
import datetime
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

@tool("Word Counter")
def count_words(text: str) -> str:
    """
    Count the total number of words in a given text.
    Use this when you need to check the length of any written content. 
    """
    count = len(text.split())
    return f"The text contains {count} words."

# --- Custom Tool 2: Naira converter ---
@tool("USD to Naira Converter")
def convert_to_naira(amount_usd: str) -> str:
    """Converts a USD amount to Nigerian Naira (NGN).
    Input must be a number as a string e.g. '100'.
    Use this when you need to convert dollar amounts to Naira."""
    try:
        usd = float(amount_usd)
        rate = 1580  # approximate rate
        naira = usd * rate
        return f"${usd} USD = ₦{naira:,.2f} NGN (rate: ₦{rate}/$1)"
    except ValueError:
        return "Please provide a valid number e.g. '100'"

@tool("Current Date Checker")
def get_current_date(dummy: str = "") -> str:
    """Returns today's current date and day of the week.
    Use this when you need to know today's date for any reason."""
    today = datetime.datetime.now()
    return f"Today is {today.strftime('%A, %B %d, %Y')}"

assistant = Agent(
    role="Smart Business Assistant",
    goal="Help with business tasks using available tools",
    backstory="""You are a sharp business assistant operating in Lagos, Nigeria. 
    You use your tools proactively to provide accurate information. 
    You always convert currency to Naira when discussing money.""",
    llm=GEMINI_MODEL,
    tools=[count_words, convert_to_naira, get_current_date],
    verbose=True
)

task = Task(
    description="""Do the following three things:
    1. Check today's date
    2. A client wants to pay $2,500 for a project. Convert this to Naira.
    3. Count the words in this sentence: 'Building AI agents with CrewAI is an exciting and practical skill for modern developers in Nigeria.'
    Report all three results clearly.""",
    expected_output="Three clearly labelled results: today's date, the Naira equivalent, and the word count.",
    agent=assistant
)

crew = Crew(
    agents=[assistant],
    tasks=[task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()
print("\n--- RESULT ---")
print(result)