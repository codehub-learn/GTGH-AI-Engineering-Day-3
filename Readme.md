**Session A: Building a RAG System with Chroma**
- Understanding Embeddings in depth
- Setting up and using ChromaDB as a local vector store
- Creating and storing embeddings from documents

**Session B: Advanced Retrieval Strategies**
- Moving beyond basic similarity search
- Implementing different retriever types (e.g., MMR, Self-Query)
- Building a complete RAG chain with advanced retrievers

**Session C: Deployment with Azure Functions**
- Introduction to Serverless concepts with Azure Functions
- Creating an HTTP Trigger endpoint
- Deploying a simple LangChain application as a web API

## Lesson Plan

1. Introduction to RAG Systems
1. Ιntroduction to OpenAI, ChromaDB, and LangChain
1. Understanding Embeddings 
1. Creating and Storing Vectors - `session_a/example1.py`
    - Load Document
    - Splitting
    - Create Vector Store - Creating and storing embeddings.
1. Run a simple similarity_search 
1. Building the Full RAG Chain 1 - `session_a/example2.py`
1. Create Retrievers - `session_a/example3.py`
1. Advanced Retrieval Strategies
    - Tackling Redundancy with Maximal Marginal Relevance (MMR) - `session_b/example1.py`
    - Filtering with the Self-Query Retriever - `session_b/example2.py`
        - Create Data with Metadata
        - Define the Schema  
    - Best Practice: Move the data and schema to external files - `session_b/example3.py`

### See the deployment process using the Day_2_Deployment process