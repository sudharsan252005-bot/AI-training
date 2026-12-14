import requests
import traceback
import uuid

from datasets import Dataset

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness
)

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig


# =====================================================
# 1. CONFIGURATION
# =====================================================

OLLAMA_URL = "http://localhost:11434"

GENERATION_MODEL = "llama3.2:3b"
EVALUATION_MODEL = "qwen2.5:3b"
EMBEDDING_MODEL = "nomic-embed-text"


# =====================================================
# 2. CHECK OLLAMA CONNECTION AND MODELS
# =====================================================

print("\nChecking Ollama connection...")

try:
    response = requests.get(
        f"{OLLAMA_URL}/api/tags",
        timeout=10
    )
    response.raise_for_status()

    available_models = [
        model["name"]
        for model in response.json()["models"]
    ]

    print("Ollama connected!")
    print("Available models:", available_models)

except Exception as e:
    raise RuntimeError(
        "Ollama is not running. Start Ollama on Windows."
    ) from e


required_models = [
    GENERATION_MODEL,
    EVALUATION_MODEL,
    EMBEDDING_MODEL
]

for required_model in required_models:

    if not any(
        model == required_model
        or model.startswith(required_model + ":")
        for model in available_models
    ):
        raise RuntimeError(
            f"Missing model: {required_model}\n"
            f"Run: ollama pull {required_model}"
        )


# =====================================================
# 3. CUSTOMER SUPPORT DOCUMENTS
# =====================================================

documents = [

    Document(
        page_content=(
            "Customers can request a refund within 7 days "
            "of receiving a damaged product."
        ),
        metadata={
            "source": "refund_policy.pdf",
            "page": 1
        }
    ),

    Document(
        page_content=(
            "Customers must upload product photos "
            "when requesting a refund for damaged items."
        ),
        metadata={
            "source": "refund_policy.pdf",
            "page": 2
        }
    ),

    Document(
        page_content=(
            "Refunds are processed within 5 to 7 "
            "business days after approval."
        ),
        metadata={
            "source": "refund_policy.pdf",
            "page": 3
        }
    ),

    Document(
        page_content=(
            "Orders can be cancelled before they are shipped."
        ),
        metadata={
            "source": "cancellation_policy.pdf",
            "page": 1
        }
    ),

    Document(
        page_content=(
            "Standard delivery takes 3 to 5 business days."
        ),
        metadata={
            "source": "delivery_policy.pdf",
            "page": 1
        }
    )
]


# =====================================================
# 4. INITIALIZE EMBEDDINGS
# =====================================================

print("\nInitializing embedding model...")

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_URL
)

test_vector = embeddings.embed_query(
    "Customer refund policy"
)

print("Embedding dimensions:", len(test_vector))


# =====================================================
# 5. CREATE CHROMA VECTOR DATABASE
# =====================================================

print("\nCreating Chroma database...")

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="customer_support_" + uuid.uuid4().hex[:8]
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

print("Chroma database created!")


# =====================================================
# 6. GENERATION MODEL - LLAMA 3.2
# =====================================================

print("\nInitializing Llama generation model...")

generation_llm = ChatOllama(
    model=GENERATION_MODEL,
    base_url=OLLAMA_URL,
    temperature=0,
    num_predict=256,
    timeout=300
)

test_response = generation_llm.invoke(
    "Explain customer refund policy in one sentence."
)

print("Generation model test:")
print(test_response.content)


# =====================================================
# 7. GROUNDED PROMPT
# =====================================================

prompt = ChatPromptTemplate.from_template("""
You are a customer support assistant.

Instructions:
1. Answer using ONLY the provided context.
2. Do not invent information.
3. Do not use outside knowledge.
4. Give a clear and direct answer.
5. If information is unavailable, say:
   Information not found in the documents.

Context:
{context}

Question:
{question}

Answer:
""")

chain = prompt | generation_llm


# =====================================================
# 8. QUESTIONS AND GROUND TRUTHS
# =====================================================

questions = [

    "What is the refund policy for damaged products?",

    "How long does a refund take after approval?",

    "When can customers cancel their orders?"

]

ground_truths = [

    (
        "Customers can request a refund within 7 days "
        "of receiving a damaged product. They must upload "
        "product photos."
    ),

    (
        "Refunds are processed within 5 to 7 "
        "business days after approval."
    ),

    (
        "Customers can cancel their orders "
        "before they are shipped."
    )

]


# =====================================================
# 9. GENERATE RAG ANSWERS
# =====================================================

answers = []
contexts = []

print("\n========== RAG ANSWERS ==========")

for question in questions:

    print("\nQuestion:", question)

    retrieved_docs = retriever.invoke(question)

    context = [
        doc.page_content
        for doc in retrieved_docs
    ]

    context_text = "\n".join(context)

    response = chain.invoke({
        "context": context_text,
        "question": question
    })

    answer = response.content.strip()

    answers.append(answer)
    contexts.append(context)

    print("Answer:", answer)

    print("\nRetrieved Documents:")

    for doc in retrieved_docs:
        print("-", doc.page_content)


# =====================================================
# 10. CREATE RAGAS DATASET
# =====================================================

print("\nCreating RAGAS dataset...")

evaluation_dataset = Dataset.from_dict({

    "question": questions,

    "answer": answers,

    "contexts": contexts,

    "ground_truth": ground_truths

})

print("Dataset columns:")
print(evaluation_dataset.column_names)

print("\nDataset sample:")
print(evaluation_dataset[0])


# =====================================================
# 11. QWEN 2.5 - EVALUATION MODEL
# =====================================================

print("\nInitializing Qwen evaluation model...")

evaluator_model = ChatOllama(
    model=EVALUATION_MODEL,
    base_url=OLLAMA_URL,
    temperature=0,
    num_predict=2048,
    timeout=600
)

evaluator_llm = LangchainLLMWrapper(
    evaluator_model
)


# =====================================================
# 12. EVALUATION EMBEDDINGS
# =====================================================

evaluator_embedding_model = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_URL
)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    evaluator_embedding_model
)


# =====================================================
# 13. TEST QWEN EVALUATOR
# =====================================================

print("\n========== QWEN TEST ==========")

test_response = evaluator_model.invoke(
    """
    Given a question and an answer, break the answer
    into independent factual statements.

    Question: What is the refund policy?

    Answer: Customers can request refunds within 7 days.
    Customers must upload product photos.

    Return a JSON object containing a statements array.
    """
)

print(test_response.content)


# =====================================================
# 14. RUN RAGAS EVALUATION
# =====================================================

print("\n========== STARTING RAGAS EVALUATION ==========")

metrics = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness
]

try:

    result = evaluate(

        dataset=evaluation_dataset,

        metrics=metrics,

        llm=evaluator_llm,

        embeddings=evaluator_embeddings,

        raise_exceptions=True,

        run_config=RunConfig(
            max_workers=1,
            max_retries=3,
            timeout=600
        )
    )

    # =================================================
    # 15. DISPLAY RESULTS
    # =================================================

    result_df = result.to_pandas()

    metric_columns = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness"
    ]

    print("\n========== INDIVIDUAL METRIC SCORES ==========")

    print(
        result_df[metric_columns].to_string(index=False)
    )

    print("\n========== AVERAGE SCORES ==========")

    average_scores = result_df[metric_columns].mean()

    print(average_scores)

    # =================================================
    # 16. SAVE RESULTS
    # =================================================

    result_df.to_csv(
        "customer_support_ragas_results.csv",
        index=False
    )

    print("\nEvaluation completed successfully!")

    print(
        "Results saved to customer_support_ragas_results.csv"
    )

except Exception as e:

    print("\n========== RAGAS EVALUATION FAILED ==========")

    print("Error:", str(e))

    traceback.print_exc()

    print(
        "\nCheck the Qwen evaluator output and "
        "the complete traceback."
    )