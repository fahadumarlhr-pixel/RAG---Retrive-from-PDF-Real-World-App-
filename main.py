# Correct Flow:
# 1. Load
# 2. Split
# 3. Embedding
# 4. Vector Store
# 5. Retriever
# 6. Relavent Searches (and query)
# 7. Model
# 8. Chat Prompt Template
# 9. Final Prompt
# 10. Invoke

from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
import joblib
load_dotenv()

# Loader :-
user_pdf = str(input("Enter the Name of the File :- "))

if user_pdf.strip().lower().endswith('.pdf'):
    data = PyPDFLoader(user_pdf)
    docs = data.load()
    print("Pages :-", len(docs))
else:
    print("Enter a Valid PDF file")
    exit()

# Splitting the Data into Chunks :-
splitter = RecursiveCharacterTextSplitter(
    separators = ["\n\n", "\n", " ", ""],
    chunk_size = 300,
    chunk_overlap = 80
)
chunks = splitter.split_documents(docs)
print("Chunks :- ", len(chunks))

# Create Embeddings :-
embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

# Vector Store :-
vector_store = FAISS.from_documents(
    documents = chunks,
    embedding = embeddings
)

# Search for the Relavent Searches :-
retrievers = vector_store.as_retriever(
    search_kwargs = {"k": 3}
)

# Query :-
user_query = input("Enter the Query you wants to ask regarding the PDF :- ")
retrieved_docs = retrievers.invoke(
    user_query
)

context = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

# Model :-
model = ChatGroq(
    model="openai/gpt-oss-20b",
    max_tokens=200,
    temperature=0.2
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

# Final_prompt :-
final_prompt = template.format_messages(
    data = context,
    question = user_query
)

# Invoke :-
results = model.invoke(final_prompt)
print(results.content)

# Joblib to work with Fast_Api :-
# model = joblib.load("Api.joblib")