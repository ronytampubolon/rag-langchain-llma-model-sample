import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

GROG_KEY = os.getenv('GROK_API_KEY')
CHROMA_PATH = "chroma_db"

llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct",api_key=GROG_KEY)


def get_embedding():
    model_name = "sentence-transformers/all-mpnet-base-v2"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': False}
    embeddings = HuggingFaceEmbeddings(model_name="mixedbread-ai/mxbai-embed-large-v1")
    return embeddings

# Read Local Source PDF and Create Vector DB
def index_document(pdf_path, model_embedding, persist_directory=CHROMA_PATH):
    """Read Local Source PDF"""
    # Load and Chunk PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100,  # Max characters or tokens per chunk
    chunk_overlap=20,  # Overlap for context
    separators=["\n\n", "\n", ".", " "])
    
    chunks = text_splitter.split_documents(documents)
        
    print(f"Number of chunks: {len(chunks)}")
    
    # Add Chunks to Vector Database
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=model_embedding,
        persist_directory=persist_directory
    )
    
    return vector_store
    

# Create RAG Pipeline
def create_rag_pipeline(vector_store, query):
    """Create RAG Pipeline"""
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    template = """You are an expert assistant tasked with answering questions based on the provided documents.
            Use only the given context to generate your answer.
            If the answer cannot be found in the context, clearly state that you do not know.
            Be detailed and precise in your response, but avoid mentioning or referencing the context itself.

            Context:
            {context}

            Question:
            {question}

            Answer:"""
            
    rag_prompt = PromptTemplate(
        input_variables=["context","question"],
        template=template
    )
    rag_chain = ({"context": retriever, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser())
    
    response = rag_chain.invoke(query)
    
    return response
    


# Main Execution
if __name__ == "__main__":
    print("Sample RAG using Llama4Scout")
    
    # 1. Instance Embeding Model
    model_embeding = get_embedding()
    
    # 2. Read Local Source PDF and Index to Vector DB
    vector_store = index_document("source/knowledge.pdf",model_embeding)
    
    # 3. Create RAG Pipeline
    query = "Mentioned kind of ulos?"
    response = create_rag_pipeline(vector_store, query)
    
     # 4. Question 1
    print(response)
    
    query = "How many dialect of Batak Tribe, what are they?"
    response = create_rag_pipeline(vector_store, query)
    
     # 5. Question 2
    print(response)
    
    query = "In what occasion Ulos Tumtuman is given?"
    response = create_rag_pipeline(vector_store, query)
    
     # 6. Question 3
    print(response)
    
   