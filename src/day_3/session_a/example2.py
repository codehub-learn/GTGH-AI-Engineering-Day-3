# main_v2.py

import os
import logging
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

from day_3.utilities.logger_setup import setup_logger

# Configure logging using the setup_logger utility
setup_logger()

# Load environment variables from a .env file
load_dotenv()


# Load the documentb
loader = TextLoader("data/session_a.txt")
documents = loader.load()

# Split the document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

# The split_documents method applies the splitting logic.
doc_chunks = text_splitter.split_documents(documents)

# Create and store embeddings for the document chunks
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_base=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize ChromaDB with our texts and the embeddings model.
vector_store = Chroma.from_documents(documents=doc_chunks, embedding=embeddings_model, collection_name="doc_demo")
logging.info("Vector store from document created successfully!")

# Let's try another similarity search.
query = "When did space exploration begin?"
similar_docs = vector_store.similarity_search(query)

# Log the content of the most similar document
logging.info(f"Query: '{query}'")
logging.info(f"Most similar document found:\n'{similar_docs[0].page_content}'")
