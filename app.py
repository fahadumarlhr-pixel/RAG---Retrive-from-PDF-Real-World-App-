import streamlit as st
import requests

# Page Configuration :-
st.set_page_config(
    page_title="RAG Document Intelligence",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS :-
st.markdown("""
<style>
    .stApp {
        background-color: #0b0f14;
    }

    [data-testid="stSidebar"] {
        background-color: #111720;
        border-right: 1px solid #27313d;
    }

    .main-title {
        font-size: 42px;
        font-weight: 700;
        color: #f4f7fb;
        margin-bottom: 4px;
    }

    .subtitle {
        font-size: 16px;
        color: #8d9aaa;
        margin-bottom: 28px;
    }

    .section-title {
        color: #f4f7fb;
        font-size: 18px;
        font-weight: 600;
        margin: 18px 0 10px 0;
    }

    .status-card {
        background-color: #151c25;
        border: 1px solid #293542;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }

    .status-label {
        color: #8492a3;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .status-value {
        color: #e8edf3;
        font-size: 15px;
        font-weight: 600;
        margin-top: 5px;
    }

    .answer-card {
        background-color: #121923;
        border: 1px solid #334150;
        border-radius: 14px;
        padding: 24px;
        margin-top: 12px;
    }

    .answer-label {
        color: #8d9aaa;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 10px;
    }

    .answer-text {
        color: #f1f5f9;
        font-size: 18px;
        line-height: 1.7;
    }

    .info-box {
        background-color: #121923;
        border: 1px solid #293542;
        border-radius: 12px;
        padding: 18px;
        color: #9aa7b7;
        font-size: 14px;
        line-height: 1.6;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 9px;
        min-height: 45px;
        font-weight: 600;
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed #3b4755;
        border-radius: 12px;
        padding: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Session State :-
if "answer" not in st.session_state:
    st.session_state.answer = None

# Sidebar :-
with st.sidebar:

    st.markdown("## RAG Document Intelligence")
    st.caption("PDF Question Answering System")

    st.markdown("---")

    st.markdown("### System")

    st.markdown(
        """
        <div class="status-card">
            <div class="status-label">Backend</div>
            <div class="status-value">FastAPI</div>
        </div>

        <div class="status-card">
            <div class="status-label">Vector Store</div>
            <div class="status-value">FAISS</div>
        </div>

        <div class="status-card">
            <div class="status-label">Embeddings</div>
            <div class="status-value">all-MiniLM-L6-v2</div>
        </div>

        <div class="status-card">
            <div class="status-label">LLM</div>
            <div class="status-value">GPT-OSS 20B</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="info-box">
            <strong>How it works</strong><br><br>
            Upload a PDF, enter a question, and the system retrieves
            relevant document chunks before generating an answer from
            the provided context.
        </div>
        """,
        unsafe_allow_html=True
    )

# Main Header :-
st.markdown(
    '<div class="main-title">Ask Your Document</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a PDF and interact with its content using Retrieval-Augmented Generation.'
    '</div>',
    unsafe_allow_html=True
)

# FastAPI Endpoint :-
API_URL = "http://127.0.0.1:8000/ask"

# Main Layout :-
left_col, right_col = st.columns([1, 1.35], gap="large")

# Document Section :-
with left_col:

    st.markdown(
        '<div class="section-title">Document</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        help="Only PDF documents are supported."
    )

    if uploaded_file:

        file_size = uploaded_file.size / 1024

        st.markdown(
            f"""
            <div class="status-card">
                <div class="status-label">Selected Document</div>
                <div class="status-value">{uploaded_file.name}</div>
            </div>

            <div class="status-card">
                <div class="status-label">File Size</div>
                <div class="status-value">{file_size:.1f} KB</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# Question Section :-
with right_col:

    st.markdown(
        '<div class="section-title">Ask a Question</div>',
        unsafe_allow_html=True
    )

    question = st.text_input(
        "Question",
        placeholder="What would you like to know about this document?",
        label_visibility="collapsed"
    )

    st.write("")

    ask_button = st.button(
        "Analyze Document",
        type="primary",
        use_container_width=True
    )

    # Ask Question :-
    if ask_button:

        if uploaded_file is None:
            st.error("Please upload a PDF document first.")

        elif not question.strip():
            st.error("Please enter a question.")

        else:

            with st.spinner(
                "Retrieving relevant information and generating answer..."
            ):

                try:

                    uploaded_file.seek(0)

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    }

                    data = {
                        "question": question.strip()
                    }

                    response = requests.post(
                        API_URL,
                        files=files,
                        data=data,
                        timeout=120
                    )

                    if response.status_code == 200:

                        result = response.json()

                        st.session_state.answer = result.get(
                            "answer",
                            "No answer was returned."
                        )

                    else:

                        try:
                            error_detail = response.json().get(
                                "detail",
                                "The API returned an error."
                            )

                        except Exception:
                            error_detail = response.text

                        st.error(
                            f"API Error: {error_detail}"
                        )

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Could not connect to the FastAPI backend. "
                        "Make sure the API is running on "
                        "http://127.0.0.1:8000."
                    )

                except requests.exceptions.Timeout:

                    st.error(
                        "The request took too long. Please try again."
                    )

                except Exception as e:

                    st.error(
                        f"Unexpected error: {e}"
                    )

# Answer Section :-
if st.session_state.answer:

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Response</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="answer-card">
            <div class="answer-label">Generated Answer</div>
            <div class="answer-text">
                {st.session_state.answer}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Footer :-
st.markdown("---")

st.caption(
    "RAG Document Intelligence | "
    "FastAPI + FAISS + HuggingFace Embeddings + Groq"
)