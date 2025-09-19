import os
import logging
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv


# Configure logging using the setup_logger utility
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Load environment variables from a .env file
load_dotenv()

embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_base=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
)

# Initialize ChromaDB with our texts and the embeddings model.
vector_store = Chroma(
    embedding_function=embeddings_model,
    persist_directory="db/chroma_db",
)

logging.info("Vector store from document created successfully!")

# Create two retrievers from the vector store
s_retriever = vector_store.as_retriever()
mmr_retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 3})


# Initialize the Language Model (LLM) we want to use for answering
llm = ChatOpenAI(
    model_name="phi",
    openai_api_base=os.getenv("OPENAI_ENDPOINT"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0,
)

# Ask a question!

# Create your prompt
prompt = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context: {context}
    Question: {question}
    """
)

question = "What was a major milestone in 1970?"
retriever = mmr_retriever  # s_retriever or mmr_retriever

# Build the chain using LCEL
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

response = chain.invoke(question)

print(f"Specific Answer: {response}")
