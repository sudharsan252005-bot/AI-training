import ollama
import requests
import random
import string
from datetime import datetime

def agent(user_input):

    prompt = f"""
You are an AI agent.

Choose the best option for the user question.

Available tools:
calculator
weather
search 
student_marks
text_analyzer
unit_converter
date_time
password
general

Rules:

1. Use calculator for mathematical calculations.
2. Use weather for weather questions.
3. Use search for predefined database searches.
4. Use student_marks for student marks.
5. Use text_analyzer for word and character counts.
6. Use unit_converter for unit conversions.
7. Use date_time for current date and time.
8. Use password for password generation.
9. Use general for educational questions,
   explanations and general knowledge.
10. If the question requires unavailable personal
    or external data, do not invent an answer.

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
general:Explain machine learning

User question: {user_input}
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

        result = unit_converter(
            float(parts[0]),
            parts[1].lower()
        )

    elif tool == "date_time":
        result = date_time()

    elif tool == "password":
        result = password()

    elif tool == "general":

        response = ollama.chat(
            model="llama3.2:latest",
            messages=[
                {
                    "role": "user",
                    "content": parameter
                }
            ]
        )

        result = response["message"]["content"]

    else:
        result = "Unable to identify the correct tool."

    return result


# RUN AGENT
while True:

    user = input("\nYou: ")

    if user.lower() == "exit":
        break

    print("Agent:", agent(user))