import os
import datetime
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini/gemini-2.5-flash"

@tool("Calculate Discount")
def calculate_discount(price: int, discount: int) -> tuple:
    "This tool calculates the discounted amount from a given price and percentage discount"
    amount_saved = price * (discount/100)
    discounted_price = price - amount_saved
    return discounted_price, amount_saved

@tool("Check VAT")
def check_vat(price: int) -> tuple:
    "This tool takes a price and adds 7.5% VAT (Nigeria's standard VAT rate), returning the original price, VAT amount, and total."

    vat_amount = price * 0.075
    total = price + vat_amount
    return price, vat_amount, total

@tool("compare prices")
def compare_prices(price1, price2):
    "takes two prices separated by a comma and tells which is cheaper and by how much."

    diff = price1 - price2
    percentage_diff = (diff/price1) * 100
    return f"The prices differ by {percentage_diff}%"

shopping_agent = Agent(
    role="shopping agent",
    goal="Help with shopping tasks using available tools",
    backstory="""You are a sharp shopping agent operating in Lagos, Nigeria. 
    You use your tools proactively to provide accurate information. 
    """,
    llm=GEMINI_MODEL,
    tools=[calculate_discount, check_vat, compare_prices],
    verbose=True
)

shopping_task = Task(
    description="A customer is buying a laptop originally priced at ₦450,000 with a 15% discount. After the discount, calculate the VAT on the final price. Also compare the discounted price to a competitor's price of ₦370,000.",
    expected_output = "VAT on the final price and cpmparison bgetween discount and competitor price.",
    agent = shopping_agent,
)

crew = Crew(
    agents=[shopping_agent],
    tasks=[shopping_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()
print(result)