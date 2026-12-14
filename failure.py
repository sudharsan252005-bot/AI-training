from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


# 1. Documents

documents = [

    Document(
        page_content="Employees receive 12 days of annual leave.",
        metadata={"source": "hr_policy.pdf", "page": 1}
    ),

    Document(
        page_content="Employees receive 10 days of sick leave.",
        metadata={"source": "hr_policy.pdf", "page": 2}
    ),

    Document(
        page_content="Maternity leave is 180 days.",
        metadata={"source": "hr_policy.pdf", "page": 3}
    )
]


# 2. Embeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 3. Vector database

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)


# 4. Retriever

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)


# 5. LLM

llm = ChatOllama(
    model="llama3.2:latest",
    temperature=0
)


# 6. User question

query = "How many annual leave days are provided?"


# 7. Retrieve documents

results = retriever.invoke(query)

print("\nRETRIEVED DOCUMENTS")

for doc in results:
    print(doc.page_content)


# 8. Prepare context

context = "\n".join(
    doc.page_content for doc in results
)


# 9. Grounded prompt

prompt = ChatPromptTemplate.from_template("""
Answer using only the given context.

If information is unavailable, say:
Information not found.

Context:
{context}

Question:
{question}

Answer:
""")


# 10. Generate answer

chain = prompt | llm

response = chain.invoke({
    "context": context,
    "question": query
})

answer = response.content

print("\nGENERATED ANSWER:")
print(answer)


# 11. Failure analysis

expected_answer = "12 days"

print("\nFAILURE ANALYSIS")

if "12 days" in answer.lower():

    print("Status: Expected answer found")

else:

    print("Status: Possible generation failure")

if len(results) == 0:

    print("Failure: Retrieval failure")

else:

    relevant = any(
        "annual leave" in doc.page_content.lower()
        for doc in results
    )

    if relevant:
        print("Retrieval: Relevant context found")
    else:
        print("Retrieval: Possible retrieval failure")

print("\nExpected answer:", expected_answer)