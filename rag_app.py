
import os
import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS


# Load environment variables from .env
load_dotenv()


# Page configuration
st.set_page_config(
    page_title="Multi-PDF RAG App",
    page_icon="📚",
    layout="wide"
)


# Application title
st.title("📚 Multi-PDF RAG Application")

st.write(
    "Upload multiple PDF documents and ask questions "
    "across all uploaded documents."
)


# Initialize session state
if "store" not in st.session_state:
    st.session_state.store = None

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# Initialize local embedding model
@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# Multiple PDF upload
uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# Build the vector database
if st.button("Build Knowledge Base"):

    if not uploaded_files:

        st.warning("Please upload at least one PDF document.")

    else:

        all_chunks = []
        processed_files = []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        progress = st.progress(0)

        try:

            for index, uploaded_file in enumerate(uploaded_files):

                # Save uploaded PDF temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                try:

                    # Load PDF pages
                    loader = PyPDFLoader(temp_path)
                    documents = loader.load()

                    # Preserve original filename and page metadata
                    for document in documents:

                        document.metadata["source"] = uploaded_file.name

                    # Split document into smaller chunks
                    chunks = text_splitter.split_documents(documents)

                    all_chunks.extend(chunks)

                    processed_files.append(uploaded_file.name)

                finally:

                    # Remove temporary PDF
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

                # Update progress
                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            if not all_chunks:

                st.error(
                    "No readable text was found in the uploaded PDFs."
                )

            else:

                # Generate local embeddings
                with st.spinner("Generating embeddings..."):

                    embeddings = load_embedding_model()

                    # Create FAISS vector database
                    vector_store = FAISS.from_documents(
                        documents=all_chunks,
                        embedding=embeddings
                    )

                # Save vector database in session state
                st.session_state.store = vector_store

                st.session_state.indexed_files = processed_files

                st.success("Knowledge base created successfully!")

                st.write(
                    f"**Total PDF files:** {len(processed_files)}"
                )

                st.write(
                    f"**Total chunks indexed:** {len(all_chunks)}"
                )

                st.write("**Uploaded documents:**")

                for filename in processed_files:

                    st.write(f"- {filename}")

        except Exception as error:

            st.error(
                f"Error while building knowledge base: {error}"
            )


# Question and answer section
st.divider()

st.subheader("Ask Questions")

question = st.text_input(
    "Enter your question about the uploaded documents:"
)


if st.button("Get Answer"):

    if st.session_state.store is None:

        st.warning(
            "Please upload PDFs and build the knowledge base first."
        )

    elif not question.strip():

        st.warning("Please enter a question.")

    elif not os.getenv("OPENAI_API_KEY"):

        st.error(
            "OpenAI API key not found. "
            "Please configure OPENAI_API_KEY in your .env file."
        )

    else:

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                # Retrieve relevant chunks
                retriever = st.session_state.store.as_retriever(
                    search_kwargs={"k": 6}
                )

                retrieved_docs = retriever.invoke(question)

                # Prepare document context
                context = ""

                for document in retrieved_docs:

                    page_number = (
                        document.metadata.get("page", 0) + 1
                    )

                    filename = document.metadata.get(
                        "source",
                        "Unknown file"
                    )

                    context += (
                        f"\n\nSource: {filename}, "
                        f"Page: {page_number}\n"
                        f"{document.page_content}"
                    )

                # Initialize OpenAI language model
                llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=0
                )

                # Prepare prompt
                prompt = f"""
You are an assistant that answers questions using the
provided PDF document content.

Answer the user's question using only the information
available in the retrieved documents.

If the documents do not contain enough information,
clearly state that the information is not available.

IMPORTANT:
1. Compare information from different documents when relevant.
2. If two documents provide conflicting information,
   clearly explain the disagreement.
3. Do not silently choose one conflicting answer.
4. Do not invent facts.
5. Give a clear and concise answer.
6. Mention relevant source information when appropriate.

User Question:
{question}

Retrieved Document Content:
{context}

Answer:
"""

                # Generate answer
                response = llm.invoke(prompt)

            # Display generated answer
            st.subheader("Answer")

            st.write(response.content)

            # Display source documents
            st.subheader("Sources")

            displayed_sources = set()

            for document in retrieved_docs:

                filename = document.metadata.get(
                    "source",
                    "Unknown file"
                )

                page_number = (
                    document.metadata.get("page", 0) + 1
                )

                source = (filename, page_number)

                if source not in displayed_sources:

                    st.caption(
                        f"📄 {filename} - Page {page_number}"
                    )

                    displayed_sources.add(source)

        except Exception as error:

            st.error(
                f"Error while answering the question: {error}"
            )