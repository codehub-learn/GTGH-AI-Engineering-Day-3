# Maximal Marginal Relevance (MMR)

import os
import logging
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

from day_3.utilities.logger_setup import setup_logger


# Configure logging using the setup_logger utility
setup_logger()

# Load environment variables from a .env file
load_dotenv()

# Load the document
loader = TextLoader("data/session_b.txt", encoding="utf8") # encoding for greeks
documents = loader.load()

# Split the document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=50)

# The split_documents method applies the splitting logic.
doc_chunks = text_splitter.split_documents(documents)

# Create and store embeddings for the document chunks
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    base_url=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize ChromaDB with our texts and the embeddings model
vector_store = Chroma.from_documents(
    documents=doc_chunks, 
    embedding=embeddings_model, 
    collection_name="doc_demo",
    persist_directory="db/chroma_db",
)
logging.info("Vector store from document created successfully!")


# NEW CODE STARTS HERE 

# Define our query 
query = "Πες μου για την αποστολή του Appolo 11."

# Standard Similarity Search
print("--- Standard Similarity Search Results ---")
similar_docs = vector_store.similarity_search(query, k=3)
for i, doc in enumerate(similar_docs):
    print(f"{i+1}. {doc.page_content}\n")

# Maximal Marginal Relevance (MMR) Search
print("\n--- MMR Search Results ---")
mmr_retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={'k': 3})

mmr_docs = mmr_retriever.get_relevant_documents(query)
for i, doc in enumerate(mmr_docs):
    print(f"{i+1}. {doc.page_content}\n")