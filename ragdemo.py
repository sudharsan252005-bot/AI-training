import ollama
import chromadb
import requests
import ast
import operator
import json
from datetime import datetime


# =====================================================
# 1. OLLAMA MODELS
# =====================================================

LLM_MODEL = "llama3.2:latest"
EMBED_MODEL = "nomic-embed-text"


# =====================================================
# 2. CHROMADB
# =====================================================

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="knowledge"
)


# =====================================================
# 3. DOCUMENTS
# =====================================================

docs = [
    "Ollama is used to run local LLMs.",
    "ChromaDB is a vector database.",
    "Embeddings convert text into vectors.",
    "RAG means Retrieval Augmented Generation.",
    "LangChain is a framework for building LLM applications.",
    "AI agents use tools to perform tasks.",
    "Python is a popular programming language.",
    "Machine learning enables computers to learn from data."
]


# =====================================================
# 4. STORE DOCUMENT EMBEDDINGS
# =====================================================

for i, doc in enumerate(docs):

    embedding = ollama.embed(
        model=EMBED_MODEL,
        input=doc
    )["embeddings"][0]

    collection.upsert(
        ids=[str(i)],
        documents=[doc],
        embeddings=[embedding]
    )


# =====================================================
# 5. TOOL 1 - RAG SEARCH
# =====================================================

def rag_search(question):

    query_embedding = ollama.embed(
        model=EMBED_MODEL,
        input=question
    )["embeddings"][0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2
    )

    documents = results["documents"][0]

    if not documents:
        return "No relevant documents found."

    context = "\n".join(documents)

    prompt = f"""
    Answer using ONLY the provided context.

    Context:
    {context}

    Question:
    {question}

    If the answer is not present in the context,
    say: Information not found in documents.
    """

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]


# =====================================================
# 6. TOOL 2 - CALCULATOR
# =====================================================

def calculator(expression):

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos
    }

    def calculate(node):

        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return node.value
            raise ValueError("Invalid number")

        if isinstance(node, ast.BinOp):
            op = type(node.op)

            if op not in operations:
                raise ValueError("Unsupported operation")

            return operations[op](
                calculate(node.left),
                calculate(node.right)
            )

        if isinstance(node, ast.UnaryOp):
            op = type(node.op)

            if op not in operations:
                raise ValueError("Unsupported operation")

            return operations[op](calculate(node.operand))

        raise ValueError("Invalid expression")

    try:
        tree = ast.parse(expression, mode="eval")
        return calculate(tree.body)

    except Exception:
        return "Invalid calculation"


# =====================================================
# 7. TOOL 3 - WEATHER
# =====================================================

def weather(city):

    try:
        url = f"https://wttr.in/{city}"

        response = requests.get(
            url,
            params={"format": "3"},
            timeout=10
        )

        response.raise_for_status()

        return response.text

    except Exception:
        return "Weather unavailable."


# =====================================================
# 8. TOOL 4 - DATE AND TIME
# =====================================================

def date_time():

    return datetime.now().strftime(
        "%d-%m-%Y %I:%M %p"
    )


# =====================================================
# 9. TOOL 5 - TEXT ANALYZER
# =====================================================

def text_analyzer(text):

    words = len(text.split())
    characters = len(text)

    return f"""
    Words: {words}
    Characters: {characters}
    """


# =====================================================
# 10. TOOL 6 - GENERAL LLM
# =====================================================

def general_llm(question):

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": question
            }
        ]
    )

    return response["message"]["content"]

# =====================================================
# 11. TOOL REGISTRY
# =====================================================

TOOLS = {
    "rag_search": rag_search,
    "calculator": calculator,
    "weather": weather,
    "date_time": date_time,
    "text_analyzer": text_analyzer,
    "general": general_llm
}


# =====================================================
# 12. LLM JSON RESPONSE
# =====================================================

def call_llm_json(prompt):

    response = ollama.chat(
        model=LLM_MODEL,
        format="json",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return json.loads(
        response["message"]["content"]
    )


# =====================================================
# 13. AUTONOMOUS PLANNER
# =====================================================

def create_plan(question):

    prompt = f"""
You are an AI agent planner.

Available tools:
{list(TOOLS.keys())}

Break the user question into the required steps.

Rules:
- Use rag_search for document questions.
- Use calculator for calculations.
- Use weather for weather.
- Use date_time for date and time.
- Use text_analyzer for text analysis.
- Use general for educational questions.
- Use multiple tools when necessary.
- Do not create unnecessary steps.
- Preserve the original question in tool inputs.

Return JSON only:

{{
    "steps": [
        {{
            "tool": "rag_search",
            "input": "What is RAG?"
        }}
    ]
}}

User question: {question}
"""

    return call_llm_json(prompt)


# =====================================================
# 14. TOOL EXECUTION
# =====================================================

def execute_tool(tool_name, tool_input):

    if tool_name not in TOOLS:
        return "ERROR: Invalid tool."

    try:

        print("\nExecuting:", tool_name)

        result = TOOLS[tool_name](tool_input)

        print("Tool Result:", result)

        return str(result)

    except Exception as e:

        return f"ERROR: {str(e)}"


# =====================================================
# 15. RESULT EVALUATION
# =====================================================

def evaluate_result(question, history):

    prompt = f"""
You are an AI agent evaluator.

Original question:
{question}

Execution history:
{json.dumps(history)}

Check whether all parts of the question
have been successfully completed.

Return JSON only.

Possible statuses:
complete
continue
retry

Rules:
- complete: All tasks are completed.
- continue: Another tool is required.
- retry: A failed tool needs another attempt.
- Never invent information.
- Do not repeat successful steps.
- Retry only with a corrected or improved input.

JSON format:

{{
    "status": "complete",
    "reason": "All tasks completed",
    "next_steps": []
}}
"""

    return call_llm_json(prompt)


# =====================================================
# 16. FINAL ANSWER
# =====================================================

def generate_final_answer(question, history):

    prompt = f"""
Answer the user's original question.

Question:
{question}

Actual tool results:
{json.dumps(history)}

Rules:
- Use actual tool results.
- Answer all parts.
- Do not invent information.
- Mention unavailable information clearly.

Generate a helpful final answer.
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]


# =====================================================
# 17. ADVANCED AUTONOMOUS RAG AGENT
# =====================================================

def rag_agent(question):

    history = []

    MAX_STEPS = 6
    MAX_RETRIES = 2

    retry_count = 0
    step_count = 0

    # STEP 1: PLANNING

    print("\nCreating execution plan...")

    try:

        plan = create_plan(question)

        pending_steps = plan.get("steps", [])

    except Exception as e:

        return f"Planning error: {e}"

    if not pending_steps:

        return "No execution plan created."

    print("\nInitial Plan:")

    for step in pending_steps:

        print(
            step.get("tool"),
            "->",
            step.get("input")
        )

    # STEP 2: AUTONOMOUS EXECUTION LOOP

    while pending_steps and step_count < MAX_STEPS:

        current_step = pending_steps.pop(0)

        tool_name = current_step.get("tool", "")
        tool_input = current_step.get("input", "")

        if (
            tool_name not in TOOLS
            or not isinstance(tool_input, str)
        ):
            print("Invalid step. Skipping.")
            continue

        step_count += 1

        print(f"\nSTEP {step_count}")

        # STEP 3: EXECUTE TOOL

        result = execute_tool(
            tool_name,
            tool_input
        )

        history.append({
            "step": step_count,
            "tool": tool_name,
            "input": tool_input,
            "result": result
        })

        # STEP 4: EVALUATE RESULT

        print("\nEvaluating result...")

        try:

            evaluation = evaluate_result(
                question,
                history
            )

        except Exception as e:

            return f"Evaluation error: {e}"

        status = evaluation.get(
            "status", ""
        ).lower()

        print("Evaluation:", status)

        print(
            "Reason:",
            evaluation.get("reason", "")
        )

        # STEP 5: COMPLETION CHECK

        if status == "complete":

            print("\nAll tasks completed.")

            return generate_final_answer(
                question,
                history
            )

        # STEP 6: RETRY MANAGEMENT

        if status == "retry":

            if retry_count >= MAX_RETRIES:

                print("Maximum retries reached.")

                break

            retry_count += 1

            print("Retry:", retry_count)

        elif status != "continue":

            print("Invalid evaluation status.")

            break

        # STEP 7: NEW EXECUTION STEPS

        next_steps = evaluation.get(
            "next_steps", []
        )

        valid_steps = []

        for step in next_steps:

            if not isinstance(step, dict):
                continue

            name = step.get("tool")
            value = step.get("input")

            if (
                name in TOOLS
                and isinstance(value, str)
            ):

                valid_steps.append({
                    "tool": name,
                    "input": value
                })

        if not valid_steps:

            print("No additional steps available.")

            break

        pending_steps = valid_steps + pending_steps

    # STEP 8: FINAL RESPONSE

    if history:

        print("\nGenerating partial/final answer.")

        return generate_final_answer(
            question,
            history
        )

    return "Unable to complete the request."

# =====================================================
# 18. RUN ADVANCED RAG AGENT
# =====================================================

print("\nADVANCED MULTI-TOOL RAG AGENT STARTED")

while True:

    user = input("\nYou: ")

    if user.lower() == "exit":
        print("Agent stopped.")
        break

    answer = rag_agent(user)

    print("\nAgent:", answer)