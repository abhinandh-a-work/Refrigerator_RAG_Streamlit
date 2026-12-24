
# Refrigerator Manual RAG Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to upload a refrigerator user manual in PDF format and ask questions about its contents.

## Features

- Upload PDF user manuals
- Extract text from PDF pages
- Split text into overlapping chunks
- Generate embeddings using Ollama
- Store and retrieve document chunks using ChromaDB
- Retrieve relevant information using similarity search
- Generate answers using an LLM
- Display relevant source pages
- Streamlit-based user interface

## Technologies Used

- Python
- Streamlit
- Ollama
- ChromaDB
- PyMuPDF
- RAG
- Vector Embeddings
- Semantic Search

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Refrigerator_RAG_Streamlit.git
cd Refrigerator_RAG_Streamlit
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Ollama models for local execution:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

Run the application:

```bash
streamlit run app.py
```

## How It Works

1. Upload a PDF manual.
2. Extract text from the PDF.
3. Split the text into smaller chunks.
4. Generate vector embeddings.
5. Store embeddings in ChromaDB.
6. Convert the user's question into an embedding.
7. Retrieve relevant chunks using similarity search.
8. Generate an answer using the retrieved context.

## Project Architecture

PDF Manual → Text Extraction → Chunking → Embeddings → ChromaDB → Similarity Search → LLM → Answer

## Author

YOUR NAME
