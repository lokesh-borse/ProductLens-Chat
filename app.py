import os
import importlib

from flask import Flask, jsonify, render_template, request

from chatbot_service import ProductChatbotService
from gemini_service import GeminiNLGService

try:
    chromadb = importlib.import_module("chromadb")
    embedding_functions = importlib.import_module("chromadb.utils.embedding_functions")
except ImportError:
    chromadb = None
    embedding_functions = None

app = Flask(__name__)

chatbot_service = None
startup_error = None
default_error_message = "The assistant is temporarily unavailable. Please try again."

if chromadb is None or embedding_functions is None:
    startup_error = (
        "ChromaDB is not installed. Install dependencies and restart the app."
    )
else:
    try:
        # Initialize ChromaDB Client
        # Use the same database we imported the products into
        client = chromadb.PersistentClient(path="./chroma_db")

        # Setup Embedding Function
        # Same as in the import script
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            emb_fn = embedding_functions.OpenAIEmbeddingFunction(
                api_key=openai_key,
                model_name="text-embedding-3-small"
            )
        else:
            emb_fn = embedding_functions.DefaultEmbeddingFunction()

        # Get the collection
        collection = client.get_or_create_collection(
            name="product_collection",
            embedding_function=emb_fn
        )

        gemini_service = GeminiNLGService()
        chatbot_service = ProductChatbotService(collection, nlg_service=gemini_service)
    except Exception as exc:
        startup_error = f"Startup configuration error: {exc}"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    query = request.form.get('query')
    if not query:
        return render_template('index.html', results=[], summary=None)

    if not chatbot_service:
        return render_template(
            'index.html',
            query=query,
            results=[],
            summary=startup_error or default_error_message,
        )

    try:
        output = chatbot_service.search_products(query, limit=6)
    except Exception:
        return render_template(
            'index.html',
            query=query,
            results=[],
            summary=default_error_message,
        )
        
    return render_template(
        'index.html',
        query=query,
        results=output['results'],
        summary=output['summary']
    )


@app.route('/chat', methods=['POST'])
def chat():
    payload = request.get_json(silent=True) or {}
    message = payload.get('message', '')

    if not chatbot_service:
        return jsonify(
            {
                'answer': startup_error or default_error_message,
                'results': [],
            }
        )

    try:
        response = chatbot_service.chat(message)
    except Exception:
        response = {
            'answer': default_error_message,
            'results': [],
        }
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True, port=5001)
