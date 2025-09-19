# Semantic Similarity Search Example using OpenAI Embeddings and ChromaDB


import os
import logging
from day_3.utilities.logger_setup import setup_logger
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv


# Configure logging using the setup_logger utility
setup_logger()

# Load environment variables from a .env file
load_dotenv()


# A few simple sentences to work with
texts = [
    "The cat sat on the mat.",
    "The dog played in the park.",
    "There is a cat on the mat.",
    "The park is a fun place for a dog."
]

# Initialize the OpenAI embeddings model.
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_base=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY")
)


# Initialize ChromaDB with our texts and the embeddings model.
vector_store = Chroma.from_texts(texts=texts, embedding=embeddings_model, collection_name="simple_rag")
logging.info("Vector store created successfully!")

# Test it by searching for the most similar text to a query.
query = "A feline is on a rug."

# It returns: a list of Document objects that are most similar.
similar_docs = vector_store.similarity_search(query)

# Log the content of the most similar document
logging.info(f"Query: '{query}'")
logging.info(f"Most similar document found: '{similar_docs[0].page_content}'")
