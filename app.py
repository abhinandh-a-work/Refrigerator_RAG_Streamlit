
# ============================================================
# REFRIGERATOR USER MANUAL - RAG APPLICATION USING STREAMLIT
# ============================================================

# STEP 1: IMPORT LIBRARIES

import os
import hashlib
import uuid

import fitz
import chromadb
import ollama
import streamlit as st


# ============================================================
# STEP 2: STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Machine Manual RAG Assistant",
    page_icon="🧊",
    layout="wide"
)


# ============================================================
# STEP 3: PROJECT CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "nomic-embed-text"

LLM_MODEL = "llama3.2"

CHROMA_PATH = "./chroma_db"

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 200

TOP_K = 5

BATCH_SIZE = 50


# ============================================================
# STEP 4: CREATE CHROMADB CLIENT
# ============================================================

@st.cache_resource
def get_chroma_client():

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    return client


client = get_chroma_client()


# ============================================================
# STEP 5: READ PDF FILE
# ============================================================

def read_pdf(pdf_bytes):

    pages = []

    # Open PDF directly from uploaded bytes
    pdf = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    for page_number, page in enumerate(pdf, start=1):

        # Extract page text
        text = page.get_text("text").strip()

        if text:

            pages.append({

                "page": page_number,

                "text": text

            })

    pdf.close()

    if not pages:

        raise ValueError(
            "No text extracted. This may be a scanned PDF. "
            "OCR is required."
        )

    return pages


# ============================================================
# STEP 6: SPLIT TEXT INTO CHUNKS
# ============================================================

def create_chunks(
    pages,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    chunks = []

    if overlap >= chunk_size:

        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    for page_data in pages:

        text = page_data["text"]

        page_number = page_data["page"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({

                    "text": chunk_text,

                    "page": page_number

                })

            start += chunk_size - overlap

    return chunks


# ============================================================
# STEP 7: GENERATE EMBEDDINGS
# ============================================================

def generate_embedding(text):

    response = ollama.embed(

        model=EMBEDDING_MODEL,

        input=text

    )

    return response["embeddings"][0]


# ============================================================
# STEP 8: CREATE COLLECTION AND STORE EMBEDDINGS
# ============================================================

def create_vector_database(chunks, collection_name):

    # Delete old version of this document's collection
    try:

        client.delete_collection(
            name=collection_name
        )

    except Exception:

        pass

    # Create a new collection
    collection = client.create_collection(

        name=collection_name,

        metadata={
            "hnsw:space": "cosine"
        }

    )

    total_chunks = len(chunks)

    # Process chunks in batches
    progress_bar = st.progress(0)

    status_text = st.empty()

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        ids = []

        documents = []

        embeddings = []

        metadatas = []

        for chunk in batch:

            ids.append(str(uuid.uuid4()))

            documents.append(chunk["text"])

            embeddings.append(
                generate_embedding(chunk["text"])
            )

            metadatas.append({

                "page": int(chunk["page"])

            })

        # Store records in ChromaDB
        collection.add(

            ids=ids,

            documents=documents,

            embeddings=embeddings,

            metadatas=metadatas

        )

        completed = min(
            start + len(batch),
            total_chunks
        )

        progress_bar.progress(
            completed / total_chunks
        )

        status_text.write(
            f"Indexed {completed} / {total_chunks} chunks"
        )

    status_text.success(
        "Vector database created successfully!"
    )

    return collection


# ============================================================
# STEP 9: RETRIEVE RELEVANT DOCUMENTS
# ============================================================

def retrieve_relevant_chunks(
    question,
    collection,
    top_k=TOP_K
):

    # Generate embedding for user question
    query_embedding = generate_embedding(question)

    # Similarity search
    results = collection.query(

        query_embeddings=[query_embedding],

        n_results=min(
            top_k,
            collection.count()
        ),

        include=[

            "documents",

            "metadatas",

            "distances"

        ]

    )

    retrieved_chunks = []

    for doc, metadata, distance in zip(

        results["documents"][0],

        results["metadatas"][0],

        results["distances"][0]

    ):

        retrieved_chunks.append({

            "text": doc,

            "page": metadata["page"],

            "distance": distance

        })

    return retrieved_chunks


# ============================================================
# STEP 10: GENERATE ANSWER USING LLM
# ============================================================

def generate_answer(question, collection):

    # Retrieve relevant chunks
    retrieved_chunks = retrieve_relevant_chunks(

        question,

        collection

    )

    # Prepare context
    context = ""

    for item in retrieved_chunks:

        context += f"""

        PDF PAGE: {item['page']}

        CONTENT:

        {item['text']}

        --------------------------------

        """

    # Create RAG prompt
    prompt = f"""

    You are an intelligent machine user manual assistant.

    Answer the user's question using ONLY the
    information provided in the manual excerpts.

    RULES:

    1. Do not invent any information.

    2. Do not use external knowledge.

    3. If the answer is not present in the manual,
       clearly state:
       "This information was not found in the uploaded manual."

    4. Explain the answer in simple language.

    5. Preserve all safety warnings.

    6. Mention the relevant PDF page numbers.

    MANUAL CONTENT:

    {context}

    USER QUESTION:

    {question}

    ANSWER:

    """

    # Generate response using Ollama
    response = ollama.chat(

        model=LLM_MODEL,

        messages=[

            {

                "role": "system",

                "content": (
                    "You are a manual assistant. "
                    "Answer only from the supplied excerpts. "
                    "Never invent specifications or instructions."
                )

            },

            {

                "role": "user",

                "content": prompt

            }

        ],

        options={

            "temperature": 0.1

        }

    )

    answer = response["message"]["content"]

    return answer, retrieved_chunks


# ============================================================
# STEP 11: STREAMLIT USER INTERFACE
# ============================================================

st.title("🧊 Machine Manual RAG Assistant")

st.markdown(
    """
    Upload a machine user manual and ask questions.

    The application uses PDF extraction, embeddings,
    ChromaDB similarity search and an Ollama LLM
    to generate answers from your manual.
    """
)

st.divider()


# ============================================================
# STEP 12: SIDEBAR - PDF UPLOAD
# ============================================================

st.sidebar.header("📄 Upload User Manual")

uploaded_file = st.sidebar.file_uploader(

    "Upload a PDF manual",

    type=["pdf"]

)


# ============================================================
# STEP 13: PROCESS UPLOADED PDF
# ============================================================

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    # Create unique hash for uploaded PDF
    file_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    # Use a unique collection for each manual
    collection_name = "manual_" + file_hash[:32]

    # Check whether this PDF is already indexed
    if st.session_state.get("file_hash") != file_hash:

        try:

            with st.spinner(
                "Reading and processing PDF..."
            ):

                # Extract PDF text
                pages = read_pdf(pdf_bytes)

                # Split into chunks
                chunks = create_chunks(pages)

            st.sidebar.success(
                f"Extracted {len(pages)} pages"
            )

            st.sidebar.info(
                f"Created {len(chunks)} text chunks"
            )

            # Generate embeddings and store them
            with st.spinner(
                "Generating embeddings and creating vector database..."
            ):

                collection = create_vector_database(
                    chunks,
                    collection_name
                )

            # Save active document details
            st.session_state["file_hash"] = file_hash

            st.session_state["collection_name"] = collection_name

            st.session_state["file_name"] = uploaded_file.name

            st.session_state["chat_history"] = []

            st.session_state["total_pages"] = len(pages)

            st.session_state["total_chunks"] = len(chunks)

            st.sidebar.success(
                "Manual indexed successfully!"
            )

        except Exception as e:

            st.error(
                f"Error while processing PDF: {str(e)}"
            )

            st.stop()


# ============================================================
# STEP 14: DISPLAY UPLOADED MANUAL INFORMATION
# ============================================================

if "collection_name" in st.session_state:

    st.subheader("📚 Uploaded Manual")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Manual",
            st.session_state["file_name"]
        )

    with col2:

        st.metric(
            "Pages",
            st.session_state["total_pages"]
        )

    with col3:

        st.metric(
            "Text Chunks",
            st.session_state["total_chunks"]
        )

    st.divider()


# ============================================================
# STEP 15: QUESTION AND ANSWER INTERFACE
# ============================================================

if "collection_name" in st.session_state:

    st.subheader("💬 Ask Your Question")

    # Display previous chat messages
    for message in st.session_state.get(
        "chat_history", []
    ):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # User question input
    question = st.chat_input(
        "Ask something about your machine manual..."
    )

    if question:

        # Display user question
        st.session_state["chat_history"].append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        try:

            # Load the correct collection
            collection = client.get_collection(

                name=st.session_state["collection_name"]

            )

            # Generate answer
            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching the manual and generating answer..."
                ):

                    answer, sources = generate_answer(

                        question,

                        collection

                    )

                st.markdown(answer)

                # Show retrieved source chunks
                with st.expander(
                    "🔍 View retrieved manual content"
                ):

                    for i, source in enumerate(
                        sources,
                        start=1
                    ):

                        st.markdown(
                            f"**Source {i} – PDF Page {source['page']}**"
                        )

                        st.caption(
                            f"Cosine distance: {source['distance']:.4f}"
                        )

                        st.write(source["text"])

                        st.divider()

            # Save answer in chat history
            st.session_state["chat_history"].append({

                "role": "assistant",

                "content": answer

            })

        except Exception as e:

            st.error(
                f"Unable to generate answer: {str(e)}"
            )


# ============================================================
# STEP 16: DISPLAY COMMON QUESTIONS
# ============================================================

else:

    st.info(
        "Please upload a refrigerator, AC, washing machine "
        "or other machine user manual PDF using the sidebar."
    )

    st.subheader("💡 Example questions you can ask")

    example_questions = [

        "How do I adjust the temperature?",

        "What should I do if the machine is not working?",

        "How do I clean the appliance?",

        "What are the installation instructions?",

        "What safety precautions should I follow?"

    ]

    for q in example_questions:

        st.markdown(f"- {q}")


# ============================================================
# STEP 17: FOOTER
# ============================================================

st.divider()

st.caption(
    "Machine Manual RAG Assistant | "
    "Powered by Streamlit, Ollama and ChromaDB"
)
