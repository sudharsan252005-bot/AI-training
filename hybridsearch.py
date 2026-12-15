from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from pypdf import PdfReader
from io import BytesIO
import re
import uuid

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from langchain_text_splitters import RecursiveCharacterTextSplitter


app = FastAPI(title="Hybrid Search RAG API")


# -----------------------------------
# 1. INITIALIZE MODELS
# -----------------------------------

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# -----------------------------------
# 2. CHROMADB INITIALIZATION
# -----------------------------------

vectorstore = Chroma(
    collection_name="technical_documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# -----------------------------------
# 3. TEXT SPLITTER
# -----------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


# Store all document chunks for BM25
all_documents = []


# -----------------------------------
# 4. REBUILD BM25 RETRIEVER
# -----------------------------------

def create_hybrid_retriever():

    global all_documents

    # Get documents from ChromaDB
    stored_data = vectorstore.get(
        include=["documents", "metadatas"]
    )

    all_documents = []

    for i, text in enumerate(stored_data["documents"]):

        metadata = stored_data["metadatas"][i] or {}

        all_documents.append(
            Document(
                page_content=text,
                metadata=metadata
            )
        )

    if not all_documents:
        return None

    # BM25 keyword retriever
    bm25_retriever = BM25Retriever.from_documents(
        all_documents
    )

    bm25_retriever.k = 5

    # Vector retriever
    vector_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    # Combine both retrievers
    ensemble_retriever = EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            vector_retriever
        ],
        weights=[0.5, 0.5]
    )

    return ensemble_retriever


# Rebuild BM25 from persisted ChromaDB on startup
@app.on_event("startup")
def startup_event():
    create_hybrid_retriever()


# -----------------------------------
# 5. PDF TEXT CLEANING
# -----------------------------------

def clean_text(text):

    text = re.sub(r"\s+", " ", text)

    text = re.sub(
        r"[^\w\s.,?!:;()\-+#/@]",
        "",
        text
    )

    return text.strip()


# -----------------------------------
# 6. UPLOAD MULTIPLE PDF DOCUMENTS
# -----------------------------------

@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):

    documents = []
    uploaded_files = []

    for file in files:

        if not file.filename.lower().endswith(".pdf"):
            continue

        try:
            content = await file.read()

            reader = PdfReader(BytesIO(content))

            for page_number, page in enumerate(
                reader.pages, start=1
            ):

                text = page.extract_text() or ""

                text = clean_text(text)

                if not text:
                    continue

                # Split page text into chunks
                chunks = splitter.split_text(text)

                for chunk in chunks:

                    documents.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "source": file.filename,
                                "page": page_number
                            }
                        )
                    )

            uploaded_files.append(file.filename)

        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Error reading {file.filename}: {str(e)}"
            )

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No readable PDF content found"
        )

    # Store embeddings and documents in ChromaDB
    ids = [str(uuid.uuid4()) for _ in documents]

    vectorstore.add_documents(
        documents=documents,
        ids=ids
    )

    # Rebuild BM25 after uploading
    create_hybrid_retriever()

    return {
        "message": "PDFs uploaded successfully",
        "uploaded_files": uploaded_files,
        "total_chunks": len(documents)
    }


# -----------------------------------
# 7. QUESTION MODEL
# -----------------------------------

class SearchRequest(BaseModel):
    question: str


# -----------------------------------
# 8. HYBRID SEARCH API
# -----------------------------------

@app.post("/hybrid-search")
async def hybrid_search(data: SearchRequest):

    question = data.question

    retriever = create_hybrid_retriever()

    if retriever is None:
        raise HTTPException(
            status_code=404,
            detail="No documents uploaded"
        )

    # Retrieve top 5 combined results
    retrieved_docs = retriever.invoke(question)

    retrieved_docs = retrieved_docs[:5]

    if not retrieved_docs:
        return {
            "question": question,
            "retrieved_chunks": [],
            "answer": "No relevant information found"
        }

    # Prepare context
    context = ""

    sources = []

    for doc in retrieved_docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        context += f"""
        Source: {source}
        Page: {page}
        Content: {doc.page_content}
        """

        citation = {
            "filename": source,
            "page": page
        }

        if citation not in sources:
            sources.append(citation)

    # Grounded prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a technical interview assistant.

            Answer the question using only the
            retrieved document context.

            Do not invent information.

            If information is unavailable,
            say: Information not found in documents.

            Include source filename and page number.
            """
        ),
        (
            "human",
            """
            Context:
            {context}

            Question:
            {question}

            Provide a clear and simple answer.
            """
        )
    ])

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    # Prepare retrieved chunk details
    chunks = []

    for doc in retrieved_docs:

        chunks.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page")
        })

    return {
        "question": question,
        "retrieved_chunks": chunks,
        "sources": sources,
        "answer": response.content
    }


# -----------------------------------
# 9. GET ALL UPLOADED DOCUMENTS
# -----------------------------------

@app.get("/documents")
async def get_documents():

    stored_data = vectorstore.get(
        include=["metadatas"]
    )

    file_counts = {}

    for metadata in stored_data["metadatas"]:

        filename = metadata.get("source", "Unknown")

        file_counts[filename] = (
            file_counts.get(filename, 0) + 1
        )

    return {
        "total_documents": len(file_counts),
        "total_chunks": len(stored_data["metadatas"]),
        "documents": [
            {
                "filename": filename,
                "chunks": count
            }
            for filename, count in file_counts.items()
        ]
    }


# -----------------------------------
# RUN APPLICATION
# -----------------------------------

# uvicorn main:app --reload