from langchain.prompts import PromptTemplate
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFaceHub
from langchain.chains import RetrievalQA

# Define paths and model names
VECTOR_STORE_PATH = "vector_store/"
EMBEDDING_MODEL = 'dmis-lab/biobert-base-cased-v1.1'
LLM_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.2" # A powerful open-source model

# Set your Hugging Face API token (replace with your actual token)
# It's recommended to set this as an environment variable
# os.environ["HUGGINGFACEHUB_API_TOKEN"] = "your_hf_token_here"

def create_rag_chain():
    """
    Creates the Retrieval-Augmented Generation (RAG) chain.

    This function initializes the retriever from the saved FAISS index,
    defines a prompt template for the LLM, configures the LLM, and
    assembles the full RetrievalQA chain.
    """
    print("Creating RAG chain...")

    # Load the embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'}
    )

    # Load the FAISS vector store
    vector_store = FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Configure the retriever
    retriever = vector_store.as_retriever(search_kwargs={'k': 3}) # Retrieve top 3 chunks

    # Define the prompt template
    prompt_template = """
    ### [INSTRUCTIONS]
    You are a medical expert AI assistant. Answer the user's question based *only* on the
    provided context from biomedical research papers. If the context does not contain the
    answer, state that the information is not available in the provided documents.
    Be concise, factual, and cite the source of your information.

    ### [CONTEXT]
    {context}

    ### [QUESTION]
    {question}

    ### [ANSWER]
    """
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    # Configure the LLM from Hugging Face Hub
    llm = HuggingFaceHub(
        repo_id=LLM_REPO_ID,
        model_kwargs={"temperature": 0.1, "max_length": 1024}
    )

    # Create the RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff", # "stuff" packs all retrieved chunks into the prompt
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    print("RAG chain created successfully.")
    return qa_chain