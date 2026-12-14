
import streamlit as st
import fitz  # PyMuPDF
import requests
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# APPLICATION CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="PDF Question Answering System",
    page_icon="📚"
)

st.title("📚 College Notes - PDF Question Answering")
st.write("Ask questions based only on your uploaded PDF documents.")

FALLBACK = "Information not found in the documents."

# -------------------------------
# EXTRACT TEXT FROM PDF
# -------------------------------

def extract_pdf_text(uploaded_file):

    pdf_data = uploaded_file.getvalue()

    document = fitz.open(stream=pdf_data, filetype="pdf")

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text("text").strip()

        if text:
            pages.append({
                "filename": uploaded_file.name,
                "page": page_number + 1,
                "text": text
            })

    document.close()

    return pages


# -------------------------------
# SPLIT TEXT INTO CHUNKS
# -------------------------------

def create_chunks(pages):

    chunks = []

    for page in pages:

        text = page["text"]

        # Split text into manageable sections
        paragraphs = re.split(r"\n\s*\n", text)

        current_text = ""

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if len(current_text) + len(paragraph) > 1200:

                if current_text:
                    chunks.append({
                        "filename": page["filename"],
                        "page": page["page"],
                        "text": current_text
                    })

                current_text = paragraph

            else:

                current_text += "\n" + paragraph

        if current_text:
            chunks.append({
                "filename": page["filename"],
                "page": page["page"],
                "text": current_text
            })

    return chunks


# -------------------------------
# RETRIEVE RELEVANT DOCUMENT TEXT
# -------------------------------

def retrieve_documents(question, chunks):

    if not chunks:
        return []

    documents = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    try:
        document_vectors = vectorizer.fit_transform(documents)

        question_vector = vectorizer.transform([question])

        similarities = cosine_similarity(
            question_vector,
            document_vectors
        )[0]

    except ValueError:
        return []

    ranked_indices = similarities.argsort()[::-1]

    results = []

    for index in ranked_indices[:5]:

        score = similarities[index]

        # Ignore weakly related document sections
        if score < 0.03:
            continue

        results.append({
            "filename": chunks[index]["filename"],
            "page": chunks[index]["page"],
            "text": chunks[index]["text"],
            "score": float(score)
        })

    return results


# -------------------------------
# GENERATE ANSWER USING LOCAL LLM
# -------------------------------

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return FALLBACK

    context = ""

    references = {}

    for number, chunk in enumerate(retrieved_chunks, start=1):

        reference = f"[{number}]"

        references[reference] = {
            "filename": chunk["filename"],
            "page": chunk["page"]
        }

        context += f"""
SOURCE {reference}
Filename: {chunk['filename']}
Page: {chunk['page']}

Content:
{chunk['text']}

-------------------------
"""

    prompt = f"""
You are a document-based question answering system.

STRICT RULES:

1. Use ONLY the information in the provided document context.
2. Do not use outside knowledge or general knowledge.
3. Do not invent, assume, or guess information.
4. Answer only what is explicitly supported by the context.
5. Include citations using the exact reference numbers provided,
   such as [1] or [2].
6. Never create new citation numbers.
7. If the answer cannot be found in the provided context,
   return exactly:
   Information not found in the documents.
8. Do not provide an answer without supporting document evidence.

DOCUMENT CONTEXT:

{context}

STUDENT QUESTION:

{question}

ANSWER:
"""

    try:

        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "llama3.2",
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "options": {
                    "temperature": 0
                }
            },
            timeout=120
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"].strip()

        # Exact unavailable response
        if FALLBACK.lower() in answer.lower():
            return FALLBACK

        # Validate that citations exist
        citations = re.findall(r"\[(\d+)\]", answer)

        if not citations:
            return FALLBACK

        # Reject references not supplied to the model
        for citation in citations:

            if f"[{citation}]" not in references:
                return FALLBACK

        return answer, references

    except requests.RequestException as error:

        st.error(f"LLM connection error: {error}")
        return FALLBACK

    except (KeyError, ValueError):

        st.error("Unable to process the model response.")
        return FALLBACK


# -------------------------------
# PDF UPLOAD SECTION
# -------------------------------

uploaded_files = st.file_uploader(
    "Upload your Python Notes PDF",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    all_pages = []

    for uploaded_file in uploaded_files:

        pages = extract_pdf_text(uploaded_file)

        all_pages.extend(pages)

    chunks = create_chunks(all_pages)

    st.success(
        f"{len(uploaded_files)} PDF file(s) uploaded successfully!"
    )

    st.write(f"Total pages extracted: {len(all_pages)}")

    # -------------------------------
    # QUESTION SECTION
    # -------------------------------

    question = st.text_input(
        "Enter your question:",
        placeholder="Example: What is a Python function?"
    )

    if st.button("Get Answer"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching uploaded documents..."):

                retrieved_chunks = retrieve_documents(
                    question,
                    chunks
                )

                result = generate_answer(
                    question,
                    retrieved_chunks
                )

            st.subheader("Answer")

            if isinstance(result, tuple):

                answer, references = result

                st.write(answer)

                # -------------------------------
                # DISPLAY SOURCE CITATIONS
                # -------------------------------

                st.subheader("Source References")

                used_citations = sorted(
                    set(re.findall(r"\[(\d+)\]", answer)),
                    key=int
                )

                for citation in used_citations:

                    reference = references[f"[{citation}]"]

                    st.write(
                        f"[{citation}] "
                        f"File: {reference['filename']} | "
                        f"Page: {reference['page']}"
                    )

            else:

                st.write(FALLBACK)

else:

    st.info("Please upload a PDF to start asking questions.")
