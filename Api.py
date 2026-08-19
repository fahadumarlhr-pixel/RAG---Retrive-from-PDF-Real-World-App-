from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import tempfile
import os
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

# Model :-
# Model :-
model = ChatGroq(
    model="openai/gpt-oss-20b",
    max_tokens=200,
    temperature=0.2
)

# Embeddings :-
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ChatPromptTemplate :-
template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an AI assistant.

        Answer ONLY from the provided context.

        If the answer is not present in the context, simply reply:
        "I don't know."
        """
    ),
    (
        "human",
        """
        Context:
        {data}

        Question:
        {question}
        """
    )
])

# Home Page :-
@app.get("/")
def home_page():
    return {
        "message" : "Welcome To RAG - Real World Application API",
        "status" : "Running"
    }

# Upload PDF and Ask Question :-
@app.post("/ask")
async def ask_question(
    file: UploadFile = File(...),
    question: str = Form(...)
):

    # Error 1 : Check File Path 
    if not file.filename.lower().strip().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    # Save uploaded PDF temporarily :-
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(await file.read())
        pdf_path = temp_file.name

    # Loader :-
    data = PyPDFLoader(pdf_path)
    docs = data.load()

    # Chunking Process :-
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=300,
        chunk_overlap=80
    )

    chunks = splitter.split_documents(docs)

    # Vector Store :-
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Retriever :-
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # Relevant Search :-
    retrieved_docs = retriever.invoke(question)

    # Context :-
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Final Prompt :-
    final_prompt = template.format_messages(
        data=context,
        question=question
    )

    # Invoke :-
    results = model.invoke(final_prompt)

    # Delete Temporary PDF :-
    os.remove(pdf_path)

    # Final Response :-
    return {
        "answer": results.content
    }