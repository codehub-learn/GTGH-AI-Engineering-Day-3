# This file contains the logic for three evolving Azure Functions using the v2 model.
# We will learn how to create endpoints and manage LangChain components in a serverless environment.

import logging
import azure.functions as func
import os
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Create a FunctionApp instance, the central registry for all our functions.
app = func.FunctionApp()

# --- Global LangChain Initializations for Performance ---
# We initialize components here in the global scope. This ensures they are created
# only once when the serverless instance starts (cold start) and are reused
# across all subsequent requests (warm starts), which is much more efficient.

llm = AzureChatOpenAI(
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION"),
    azure_deployment=os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME")
)

# Define components for our structured chain.
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant who answers questions concisely in one or two sentences."),
    ("user", "{user_question}")
])
parser = StrOutputParser()
chain = prompt | llm | parser


# Example 1: Basic "Hello World" Function
# Import the necessary Azure Functions libraries.
import azure.functions as func
import logging

# Initialize a FunctionApp instance for defining functions.
app = func.FunctionApp()

# Define the HTTP route that triggers this function.
@app.route(route="hello")
# Define the main function that handles the HTTP request.
def hello_trigger(req: func.HttpRequest) -> func.HttpResponse:
    """Handles simple GET or POST requests to return a greeting."""
    # Log that the function has received a request.
    logging.info('Hello trigger function processed a request.')

    # Get the 'name' parameter from the URL's query string (e.g., ?name=World).
    name = req.params.get('name')

    # If 'name' was not in the query string, check the request body.
    if not name:
        # Start a block to safely handle potential errors.
        try:
            # Attempt to parse the incoming request body as JSON.
            req_body = req.get_json()
        # If the body isn't valid JSON, a ValueError is raised.
        except ValueError:
            # Ignore the error and continue if parsing fails.
            pass
        # If the 'try' block succeeded without an error.
        else:
            # Get the 'name' from the parsed JSON body.
            name = req_body.get('name')
            
    # Check if a 'name' was successfully found from any source.
    if name:
        # Return a personalized greeting if a name was provided.
        return func.HttpResponse(f"Hello, {name}. This function executed successfully.")
    # If no 'name' was found in either the query or the body.
    else:
        # Return a generic message with instructions.
        return func.HttpResponse("Pass a name in the query string or request body.", status_code=200)


# Example 2: Simple LangChain Q&A Endpoint
@app.route(route="qa")
def simple_qa(req: func.HttpRequest) -> func.HttpResponse:
    """A Q&A endpoint that uses the globally initialized LLM client."""
    logging.info('Simple Q&A function processed a request.')

    query = req.params.get('query')
    if not query:
        try:
            req_body = req.get_json()
        except ValueError:
            pass
        else:
            query = req_body.get('query')

    if query:
        # Safely handle the call to the language model.
        try:
            # Send the query to the language model and get the response.
            response = llm.invoke(query)
            # Return the model's content with an HTTP 200 (OK) status.
            return func.HttpResponse(response.content, status_code=200)
        # Catch any potential exceptions during the model invocation.
        except Exception as e:
            # Log the specific error for debugging purposes.
            logging.error(f"An error occurred: {e}")
            # Return a generic error message with an HTTP 500 (Internal Server Error) status.
            return func.HttpResponse("Error processing your request.", status_code=500)
    else:
        # Return an error if no 'query' was provided, with an HTTP 400 (Bad Request) status.
        return func.HttpResponse("Please pass a 'query' in the query string or request body.", status_code=400)


# Example 3: Structured Chain Endpoint
# Restrict this endpoint to only accept POST requests.
@app.route(route="structured_qa", methods=["POST"])
def structured_qa_endpoint(req: func.HttpRequest) -> func.HttpResponse:
    """Handles POST requests with a JSON body to invoke the global LangChain chain."""
    logging.info('Structured Chain function processed a request.')
    
    # Attempt to parse JSON and extract the 'question' key in a single block.
    try:
        req_body = req.get_json()
        question = req_body.get('question')
    # Handle both invalid JSON and cases where the body is not dictionary-like.
    except (ValueError, AttributeError):
        return func.HttpResponse("Please provide a valid JSON body with a 'question' key.", status_code=400)

    if question:
        try:
            # Invoke the LangChain 'chain' with a structured dictionary input.
            answer = chain.invoke({"user_question": question})
            # Return the answer, explicitly setting the content type to plain text.
            return func.HttpResponse(answer, status_code=200, mimetype="text/plain")
        except Exception as e:
            logging.error(f"An error occurred: {e}")
            return func.HttpResponse("Error processing your request.", status_code=500)
    else:
        # If the JSON is valid but the 'question' key is missing or empty.
        return func.HttpResponse("Please include a 'question' key in your JSON body.", status_code=400)