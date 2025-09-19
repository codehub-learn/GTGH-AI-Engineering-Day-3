# # This file contains the logic for three evolving Azure Functions using the v2 model.
# # We will learn how to create endpoints and manage LangChain components in a serverless environment.

# import logging
# import azure.functions as func
# import os
# from langchain_openai import AzureChatOpenAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from dotenv import load_dotenv

# load_dotenv()

# # Create a FunctionApp instance, the central registry for all our functions.
# app = func.FunctionApp()

# # --- Global LangChain Initializations for Performance ---
# # We initialize components here in the global scope. This ensures they are created
# # only once when the serverless instance starts (cold start) and are reused
# # across all subsequent requests (warm starts), which is much more efficient.

# llm = AzureChatOpenAI(
#     api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
#     azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
#     api_version=os.environ.get("AZURE_OPENAI_API_VERSION"),
#     azure_deployment=os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME")
# )

# # Define components for our structured chain.
# prompt = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful assistant who answers questions concisely in one or two sentences."),
#     ("user", "{user_question}")
# ])
# parser = StrOutputParser()
# chain = prompt | llm | parser


# # --- Example 1: Basic "Hello World" Function ---
# @app.route(route="hello")
# def hello_trigger(req: func.HttpRequest) -> func.HttpResponse:
#     """Handles simple GET or POST requests to return a greeting."""
#     logging.info('Hello trigger function processed a request.')
#     name = req.params.get('name')
#     if not name:
#         try:
#             req_body = req.get_json()
#         except ValueError:
#             pass
#         else:
#             name = req_body.get('name')
            
#     if name:
#         return func.HttpResponse(f"Hello, {name}. This function executed successfully.")
#     else:
#         return func.HttpResponse("Pass a name in the query string or request body.", status_code=200)


# # --- Example 2: Simple LangChain Q&A Endpoint ---
# @app.route(route="qa")
# def simple_qa(req: func.HttpRequest) -> func.HttpResponse:
#     """A Q&A endpoint that uses the globally initialized LLM client."""
#     logging.info('Simple Q&A function processed a request.')
#     query = req.params.get('query')
#     if not query:
#         try:
#             req_body = req.get_json()
#         except ValueError:
#             pass
#         else:
#             query = req_body.get('query')

#     if query:
#         try:
#             response = llm.invoke(query)
#             return func.HttpResponse(response.content, status_code=200)
#         except Exception as e:
#             logging.error(f"An error occurred: {e}")
#             return func.HttpResponse("Error processing your request.", status_code=500)
#     else:
#         return func.HttpResponse("Please pass a 'query' in the query string or request body.", status_code=400)


# # --- Example 3: Structured Chain Endpoint ---
# @app.route(route="structured_qa", methods=["POST"])
# def structured_qa_endpoint(req: func.HttpRequest) -> func.HttpResponse:
#     """Handles POST requests with a JSON body to invoke the global LangChain chain."""
#     logging.info('Structured Chain function processed a request.')
#     try:
#         req_body = req.get_json()
#         question = req_body.get('question')
#     except (ValueError, AttributeError):
#         return func.HttpResponse("Please provide a valid JSON body with a 'question' key.", status_code=400)

#     if question:
#         try:
#             answer = chain.invoke({"user_question": question})
#             return func.HttpResponse(answer, status_code=200, mimetype="text/plain")
#         except Exception as e:
#             logging.error(f"An error occurred: {e}")
#             return func.HttpResponse("Error processing your request.", status_code=500)
#     else:
#         return func.HttpResponse("Please include a 'question' key in your JSON body.", status_code=400)

from day_3.session_c.function_app import app
import logging