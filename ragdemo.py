import ollama
import chromadb
import requests
import ast
import operator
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
# 11. MAIN AGENT - DECISION MAKER
# =====================================================

def rag_agent(user_question):

    prompt = f"""
You are an intelligent AI agent.

Select the correct tool for the user's question.

AVAILABLE TOOLS:

1. rag_search
   For questions about stored documents.

2. calculator
   For mathematical calculations.

3. weather
   For current weather information.

4. date_time
   For current date and time.

5. text_analyzer
   For counting words and characters.

6. general
   For general knowledge and educational questions.

RULES:

- Select only one tool.
- Do not answer the question yourself.
- Do not invent tool names.
- Preserve the user's original question or parameters.
- For unsupported requests, return unsupported:reason.

RETURN ONLY THIS FORMAT:

tool_name:parameter

EXAMPLES:

rag_search:What is RAG?
calculator:100+200
weather:Bangalore
date_time:
text_analyzer:Python is easy to learn
general:Explain machine learning

User Question: {user_question}
"""

    # LLM decides which tool to use

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    decision = response["message"]["content"].strip()

    print("\nLLM Decision:", decision)

    # Extract tool and parameter

    tool, separator, parameter = decision.partition(":")

    tool = tool.strip().lower()
    parameter = parameter.strip()

    if not separator:
        return "Invalid tool selection."

    # =================================================
    # TOOL EXECUTION
    # =================================================

    if tool == "rag_search":

        result = rag_search(parameter)

    elif tool == "calculator":

        result = calculator(parameter)

    elif tool == "weather":

        result = weather(parameter)

    elif tool == "date_time":

        result = date_time()

    elif tool == "text_analyzer":

        result = text_analyzer(parameter)

    elif tool == "general":

        result = general_llm(parameter)

    elif tool == "unsupported":

        result = parameter

    else:

        result = "No valid tool selected."

    return result


# =====================================================
# 12. RUN AGENT
# =====================================================

print("\nMULTI-TOOL RAG AGENT STARTED")

while True:

    user = input("\nYou: ")

    if user.lower() == "exit":
        print("Agent stopped.")
        break

    answer = rag_agent(user)

    print("\nAgent:", answer)