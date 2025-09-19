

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


# NEW CODE STARTS HERE 

# Create a retriever from the vector store
retriever = vector_store.as_retriever()

# Initialize the Language Model (LLM) we want to use for answering
llm = ChatOpenAI(
    model_name="gpt-4-turbo", 
    openai_api_base=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0)

# Ask a question!
query = "What was a major milestone in 1970?"
gen_response = llm.invoke(query)

# Create the RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever
)
# Ask the question using the chain
# The .invoke() method runs the entire chain.
ret_response = qa_chain.invoke({"query": query})

# Print out the responses
print(f"\nQuery: {query}")
print(f"Specific Answer: {ret_response['result']}")
print(f"General Answer: {gen_response.content}")

