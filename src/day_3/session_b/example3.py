# Self-Query Retriever for Metadata Filtering 
# Building a Metadata-Aware RAG System

import os
import logging

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.docstore.document import Document
from dotenv import load_dotenv

from day_3.utilities.logger_setup import setup_logger


# Configure logging using the setup_logger utility
setup_logger()

# Load environment variables from a .env file
load_dotenv()


# Create documents with metadata
docs = [
    Document(
        page_content="Sputnik 1, launched by the Soviet Union, was the first artificial Earth satellite. This kicked off the Space Race.",
        metadata={"year": 1957, "country": "Soviet Union", "topic": "satellites"}
    ),
    Document(
        page_content="The Apollo 11 mission by NASA was the first to land humans on the Moon. Neil Armstrong was the first to step on the lunar surface.",
        metadata={"year": 1969, "country": "USA", "topic": "moon_landing"}
    ),
    Document(
        page_content="The Viking 1 lander was the first successful spacecraft to land on Mars and perform its mission. It was part of a two-spacecraft mission to investigate Mars.",
        metadata={"year": 1976, "country": "USA", "topic": "mars_exploration"}
    ),
    Document(
        page_content="The International Space Station (ISS) is a modular space station in low Earth orbit. It is a multinational collaborative project involving five space agencies.",
        metadata={"year": 1998, "country": "International", "topic": "space_stations"}
    )
]

# Define metadata schema for the Self-Query Retriever
metadata_field_info = [
    AttributeInfo(
        name="year",
        description="The year the event or publication described in the document took place.",
        type="integer",
    ),
    AttributeInfo(
        name="country",
        description="The country or entity responsible for the event.",
        type="string",
    ),
    AttributeInfo(
        name="topic",
        description="The main theme of the document, such as 'moon_landing' or 'mars_exploration'.",
        type="string",
    ),
]
# A description of the document content itself helps the LLM generate better queries

# The followint conntent might give a problem
# The LLM sometimes "hallucinates" or infers metadata fields that are not present 
# # document_content_description = "Brief history of space exploration milestones."

# Add the metadata fields to the description to guide the LLM
document_content_description = (
    "Brief history of space exploration milestones. "
    "Each document is described only by the following metadata fields: year (integer), country (string), and topic (string). "
    "Do not use any other metadata fields."
)

# Create and store embeddings for the documents with metadata
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    base_url=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize ChromaDB with our texts and the embeddings model
vector_store = Chroma.from_documents(documents=docs, embedding=embeddings_model)
logging.info("Vector store from document created successfully!")

# Initialize the Language Model (LLM) we want to use for answering
llm = ChatOpenAI(
    model_name="gpt-4-turbo", 
    openai_api_base=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0)


# Instantiate the SelfQueryRetriever
retriever = SelfQueryRetriever.from_llm(
    llm,
    vector_store,
    document_content_description,
    metadata_field_info,
    verbose=True  # Set to True to see the generated query and filter!
)

# Run queries!
# Query 1: A simple question with a filter
print("\n--- Query 1: What happened in 1969? ---")
docs_1969 = retriever.get_relevant_documents("What happened in 1969?")
print(docs_1969[0].page_content)

# A more complex question with semantic meaning and a filter
print("\n--- Query 2: Tell me about exploring Mars after 1970. ---")
docs_mars = retriever.get_relevant_documents("Tell me about exploring Mars after 1970.")
print(docs_mars[0].page_content)

# A question that filters on a string topic
print("\n--- Query 3: What documents are about satellites? ---")
docs_satellites = retriever.get_relevant_documents("What documents are about satellites?")
print(docs_satellites[0].page_content)

