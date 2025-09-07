import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

# Define paths
DATA_PATH = "data/"
VECTOR_STORE_PATH = "vector_store/"

def build_vector_store():
    """
    Builds a FAISS vector store from medical documents.

    This function loads documents from the DATA_PATH, splits them into
    manageable chunks, generates embeddings using a domain-specific
    BioBERT model, and saves the resulting FAISS index to disk.
    """
    print("Starting data pipeline...")

    # Load documents using DirectoryLoader for both .txt and .pdf
    loader = DirectoryLoader(
        DATA_PATH,
        glob="**/*.pdf", # Process only PDF files
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")

    # Split documents into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    print(f"Split into {len(docs)} chunks.")

    # Define the embedding model (BioBERT)
    # Using a model specialized for biomedical text is crucial for performance
    print("Loading embedding model (BioBERT)...")
    embeddings = HuggingFaceEmbeddings(
        model_name='dmis-lab/biobert-base-cased-v1.1',
        model_kwargs={'device': 'cpu'} # Use 'cuda' for GPU
    )

    # Create the FAISS vector store and save it locally
    print("Creating and saving FAISS vector store...")
    vector_store = FAISS.from_documents(docs, embeddings)
    vector_store.save_local(VECTOR_STORE_PATH)

    print("Data pipeline complete. Vector store created and saved.")

if __name__ == "__main__":
    # To run this script:
    # 1. Make sure you have medical PDFs in the 'data/' directory.
    # 2. Run 'python data_pipeline.py' in your terminal.
    build_vector_store()