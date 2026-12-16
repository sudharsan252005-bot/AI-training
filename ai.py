import ollama
import requests
import random
import string
from datetime import datetime


# 1. Calculator
def calculator(expression):
    try:
        allowed = "0123456789+-*/().% "
        if not all(c in allowed for c in expression):
            return "Invalid expression"

        return eval(expression)
    except Exception:
        return "Invalid calculation"


# 2. Weather
def weather(city):
    try:
        url = f"https://wttr.in/{city}?format=3"
        return requests.get(url, timeout=10).text
    except Exception:
        return "Weather unavailable"


# 3. Search
def search(query):
    database = {
        "python": "Python is a programming language.",
        "ollama": "Ollama runs LLMs locally.",
        "agent": "AI agents use tools and memory.",
        "rag": "RAG means Retrieval Augmented Generation."
    }

    return database.get(query.lower(), "No result found")


# 4. Student Marks
def student_marks(name):
    students = {
        "rahul": 85,
        "john": 90,
        "david": 75,
        "priya": 95
    }

    return students.get(name.lower(), "Student not found")


# 5. Text Analyzer
def text_analyzer(text):
    return f"Words: {len(text.split())}, Characters: {len(text)}"


# 6. Unit Converter
def unit_converter(value, unit):
    conversions = {
        "km": value * 1000,
        "cm": value / 100,
        "mm": value / 1000
    }

    return conversions.get(unit, "Unsupported unit")


# 7. Date and Time
def date_time():
    return datetime.now().strftime("%d-%m-%Y %I:%M %p")


# 8. Password Generator
def password():
    chars = string.ascii_letters + string.digits + "!@#$%"
    return ''.join(random.SystemRandom().choices(chars, k=12))


# MAIN AGENT
def agent(user_input):

    prompt = f"""
    Select one tool based on the user request.

    Tools:
    calculator
    weather
    search
    student_marks
    text_analyzer
    unit_converter
    date_time
    password

    Return ONLY:
    tool_name:parameter

    Examples:
    calculator:10+20
    weather:Bangalore
    search:python
    student_marks:rahul
    text_analyzer:Python is easy
    unit_converter:5 km
    date_time:
    password:

    User: {user_input}
    """

    response = ollama.chat(
        model="llama3.2:latest",
        messages=[{"role": "user", "content": prompt}]
    )

    decision = response["message"]["content"].strip()

    print("LLM Decision:", decision)

    tool, _, parameter = decision.partition(":")
    tool = tool.strip().lower()
    parameter = parameter.strip()

    # TOOL EXECUTION

    if tool == "calculator":
        result = calculator(parameter)

    elif tool == "weather":
        result = weather(parameter)

    elif tool == "search":
        result = search(parameter)

    elif tool == "student_marks":
        result = student_marks(parameter)

    elif tool == "text_analyzer":
        result = text_analyzer(parameter)

    elif tool == "unit_converter":
        parts = parameter.split()

        if len(parts) != 2:
            return "Example: 5 km"

        result = unit_converter(float(parts[0]), parts[1].lower())

    elif tool == "date_time":
        result = date_time()

    elif tool == "password":
        result = password()

    else:
        result = "No valid tool selected"

    return result


# RUN AGENT
while True:

    user = input("\nYou: ")

    if user.lower() == "exit":
        break

    print("Agent:", agent(user))