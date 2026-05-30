import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Ingestion Engine
# Financial documents feature dense tables, footnotes, and critical numbers. Passing a whole document block can cause text-generation degradation. We must cut the text into small, overlapping chunks and index them locally.

def process_financial_report(file_path: str):
    """
    Parses a financial PDF, segments it into semantic chunks, 
    and indexes them into an in-memory vector store.
    
    This function acts as the foundational data preparation layer. It is called 
    once at the start of the application (in `app.py`) to convert a static PDF 
    into a searchable, vectorized database that the LangChain pipeline can query.
    
    Args:
        file_path (str): The relative or absolute path to the target PDF document.
        
    Returns:
        retriever: A LangChain Retriever interface bound to the FAISS vector store, 
                   configured to return the top 'k' most similar document chunks 
                   for a given query.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Target financial report missing at: {file_path}")
        
    print(f"[1/3] Extracting text patterns from {file_path}...")
    # Load the entire raw PDF document into memory using LangChain's PDF loader.
    loader = PyPDFLoader(file_path)
    raw_documents = loader.load()
    
    print(f"[2/3] Chunking textual data for context window optimization...")
    # Financial data demands a smaller chunk size and healthy overlap 
    # to avoid splitting vital accounting numbers or table rows across chunk boundaries.
    # The RecursiveCharacterTextSplitter splits by paragraphs, then sentences, then words.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,      # Max characters per chunk. 800 is a safe size for dense text.
        chunk_overlap=150    # Characters shared between adjacent chunks to maintain context flow.
    )
    # Execute the split operation, turning a few large pages into many smaller chunks.
    split_docs = text_splitter.split_documents(raw_documents)
    
    print(f"[3/3] Generating embeddings and building vector index...")
    # Utilizing an open-source, highly efficient embedding model to convert text 
    # chunks into mathematical vectors (arrays of floating point numbers).
    # This allows for semantic similarity searches ("Revenue" maps closely to "Income").
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Vector repository built instantly in RAM using FAISS (Facebook AI Similarity Search).
    # It takes the text chunks and their calculated vector representations and indexes them.
    vector_store = FAISS.from_documents(split_docs, embeddings)
    
    # Return the vector store as a Retriever object. 
    # search_kwargs={"k": 3} ensures that when queried, it returns the top 3 most relevant chunks.
    # This retriever is passed into `build_analyst_system` in `app.py`.
    return vector_store.as_retriever(search_kwargs={"k": 3})