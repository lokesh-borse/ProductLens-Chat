# import pandas as pd
# import chromadb
# from chromadb.utils import embedding_functions
# import os

# def import_products():
#     # 1. Load the CSV
#     print("Loading products.csv...")
#     df = pd.read_csv('products.csv')
    
#     # Fill NaN values to avoid errors
#     df = df.fillna('')
    
#     # 2. Initialize ChromaDB
#     # We will use a persistent client so the data stays on disk
#     client = chromadb.PersistentClient(path="./chroma_db")
    
#     # 3. Setup Embedding Function
#     # The user requested 1536 dimension, which usually refers to OpenAI's text-embedding-3-small or ada-002.
#     # For this demo, we'll use a local embedding function if possible, 
#     # but I'll provide instructions for OpenAI if needed.
#     # By default, Chroma uses Sentence Transformers which are good for local testing.
#     # To get exactly 1536, one would typically use OpenAI.
    
#     # Check if OPENAI_API_KEY is available, if not, use default Chroma embedding
#     openai_key = os.getenv("OPENAI_API_KEY")
#     if openai_key:
#         print("Using OpenAI embeddings (1536 dimensions)...")
#         emb_fn = embedding_functions.OpenAIEmbeddingFunction(
#             api_key=openai_key,
#             model_name="text-embedding-3-small"
#         )
#     else:
#         print("OPENAI_API_KEY not found. Using default Chroma embeddings (384 dimensions)...")
#         print("Note: To get exactly 1536 dimensions, set your OPENAI_API_KEY.")
#         emb_fn = embedding_functions.DefaultEmbeddingFunction()

#     # 4. Create or Get Collection
#     collection = client.get_or_create_collection(
#         name="product_collection",
#         embedding_function=emb_fn
#     )

#     # 5. Prepare Data for Chroma
#     # We'll use the 'Description' and 'Title' as the text to embed
#     documents = []
#     metadatas = []
#     ids = []

#     for index, row in df.iterrows():
#         # Combine title and description for better search context
#         combined_text = f"Title: {row['Title']}\nDescription: {row['Description']}"
#         documents.append(combined_text)
        
#         # Store other useful info in metadata
#         metadatas.append({
#             "title": str(row['Title']),
#             "price": str(row['Price']),
#             "url": str(row['URL']),
#             "image_url": str(row['Image URL']),
#             "category": str(row['Category'])
#         })
        
#         # Use ID from CSV or index
#         ids.append(str(row['ID']) if row['ID'] else str(index))

#     # 6. Add to Collection in batches (Chroma handles large batches well, but let's be safe)
#     print(f"Adding {len(documents)} products to ChromaDB...")
    
#     # Add in batches of 100 to avoid any potential limits
#     batch_size = 100
#     for i in range(0, len(documents), batch_size):
#         end = min(i + batch_size, len(documents))
#         collection.add(
#             documents=documents[i:end],
#             metadatas=metadatas[i:end],
#             ids=ids[i:end]
#         )
#         print(f"Imported batch {i//batch_size + 1}")

#     print("Import completed successfully!")

# if __name__ == "__main__":
#     import_products()
# import pandas as pd
# import chromadb
# from chromadb.utils import embedding_functions
# import os

# def import_products():
#     # 1. Load the CSV
#     print("Loading products.csv...")
#     df = pd.read_csv('products.csv')
    
#     # Fill NaN values to avoid errors
#     df = df.fillna('')
    
#     # 2. Initialize ChromaDB
#     # We will use a persistent client so the data stays on disk
#     client = chromadb.PersistentClient(path="./chroma_db")
    
#     # 3. Setup Embedding Function
#     # The user requested 1536 dimension, which usually refers to OpenAI's text-embedding-3-small or ada-002.
#     # For this demo, we'll use a local embedding function if possible, 
#     # but I'll provide instructions for OpenAI if needed.
#     # By default, Chroma uses Sentence Transformers which are good for local testing.
#     # To get exactly 1536, one would typically use OpenAI.
    
#     # Check if OPENAI_API_KEY is available, if not, use default Chroma embedding
#     openai_key = os.getenv("OPENAI_API_KEY")
#     if openai_key:
#         print("Using OpenAI embeddings (1536 dimensions)...")
#         emb_fn = embedding_functions.OpenAIEmbeddingFunction(
#             api_key=openai_key,
#             model_name="text-embedding-3-small"
#         )
#     else:
#         print("OPENAI_API_KEY not found. Using default Chroma embeddings (384 dimensions)...")
#         print("Note: To get exactly 1536 dimensions, set your OPENAI_API_KEY.")
#         emb_fn = embedding_functions.DefaultEmbeddingFunction()

#     # 4. Create or Get Collection
#     collection = client.get_or_create_collection(
#         name="product_collection",
#         embedding_function=emb_fn
#     )

#     # 5. Prepare Data for Chroma
#     # We'll use the 'Description' and 'Title' as the text to embed
#     documents = []
#     metadatas = []
#     ids = []

#     for index, row in df.iterrows():
#         # Combine title and description for better search context
#         combined_text = f"Title: {row['Title']}\nDescription: {row['Description']}"
#         documents.append(combined_text)
        
#         # Store other useful info in metadata
#         metadatas.append({
#             "title": str(row['Title']),
#             "price": str(row['Price']),
#             "url": str(row['URL']),
#             "image_url": str(row['Image URL']),
#             "category": str(row['Category'])
#         })
        
#         # Use ID from CSV or index
#         ids.append(str(row['ID']) if row['ID'] else str(index))

#     # 6. Add to Collection in batches (Chroma handles large batches well, but let's be safe)
#     print(f"Adding {len(documents)} products to ChromaDB...")
    
#     # Add in batches of 100 to avoid any potential limits
#     batch_size = 100
#     for i in range(0, len(documents), batch_size):
#         end = min(i + batch_size, len(documents))
#         collection.add(
#             documents=documents[i:end],
#             metadatas=metadatas[i:end],
#             ids=ids[i:end]
#         )
#         print(f"Imported batch {i//batch_size + 1}")

#     print("Import completed successfully!")

# if __name__ == "__main__":
#     import_products()

from flask import Flask, jsonify, render_template, request
import chromadb
from chromadb.utils import embedding_functions
import os
import re
from rapidfuzz import fuzz, process

app = Flask(__name__)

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


def _build_suggestion_corpus():
    titles = []
    terms = set()

    try:
        # We only need metadata to build fast autocomplete suggestions.
        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []  # Get the list of metadata entries
        #json format
        for meta in metadatas:
            if not isinstance(meta, dict):
                continue

            title = (meta.get("title") or "").strip() # Ensure title is a string and strip whitespace
            if title:
                titles.append(title)
        # Extract terms from titles for prefix suggestions.
                for token in re.findall(r"[a-zA-Z0-9]+", title.lower()):
                    # Keep meaningful words and skip very short tokens.
                    if len(token) >= 3:         #a,an,is
                        terms.add(token)
    except Exception:
        # Keep app startup resilient if vector DB payload changes.
        return [], []

    return sorted(set(titles)), sorted(terms)


SUGGESTION_TITLES, SUGGESTION_TERMS = _build_suggestion_corpus()


def is_count_query(query):
    lower_q = (query or "").strip().lower()
    return bool(re.search(r"\b(how many|count|number of)\b", lower_q))


def extract_product_type(query):
    cleaned = (query or "").strip().lower()
    cleaned = re.sub(r"\?+$", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    patterns = [
        r"related to\s+(.+)$",
        r"of type\s+(.+)$",
        r"for\s+(.+)$",
        r"about\s+(.+)$",
        r"type\s+(.+)$",
        r"number of\s+(.+)$",
        r"count\s+(.+)$"
    ]

    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            value = match.group(1).strip()
            value = re.sub(r"\b(products|product)\b", " ", value)
            value = re.sub(r"\s+", " ", value).strip()
            return value

    # Fallback: remove control words and use remaining text as type.
    fallback = re.sub(
        r"\b(how many|products|product|are|there|of|type|count|number|related|to|for|about)\b",
        " ",
        cleaned
    )
    fallback = re.sub(r"\s+", " ", fallback).strip()
    return fallback


def count_products_by_type(product_type):
    if not product_type:
        return 0

    q = product_type.lower()
    count = 0

    try:
        data = collection.get(include=["metadatas", "documents"])
        metadatas = data.get("metadatas") or []
        documents = data.get("documents") or []

        for idx, meta in enumerate(metadatas):
            doc = documents[idx] if idx < len(documents) else ""
            title = ""

            if isinstance(meta, dict):
                title = (meta.get("title") or "")

            haystack = f"{title} {doc}".lower()
            if q in haystack:
                count += 1
    except Exception:
        return 0

    return count


def count_total_products():
    try:
        return int(collection.count())
    except Exception:
        try:
            data = collection.get(include=[])
            ids = data.get("ids") or []
            return len(ids)
        except Exception:
            return 0


def _format_products(query_result, limit=None):
    documents = query_result.get("documents", [[]])[0]
    metadatas = query_result.get("metadatas", [[]])[0]
    distances = query_result.get("distances", [[]])[0]
    ids = query_result.get("ids", [[]])[0]

    total = len(documents)
    if limit is None:
        limit = total

    formatted = []
    for i in range(min(total, limit)):
        formatted.append({
            "document": documents[i],
            "metadata": metadatas[i] if i < len(metadatas) else {},
            "distance": distances[i] if i < len(distances) else 1.0,
            "id": ids[i] if i < len(ids) else f"row-{i}"
        })

    return formatted


def get_optimized_count_and_matches(product_type, preview_limit=6):
    if not product_type:
        return 0, []

    total_products = count_total_products()
    if total_products <= 0:
        return 0, []

    n_candidates = min(max(total_products, preview_limit), 300)
    product_type_clean = product_type.strip().lower()
    counted_ids = set()
    matched_items = []

    try:
        candidate_query = collection.query(
            query_texts=[product_type],
            n_results=n_candidates,
            include=["metadatas", "documents", "distances"]
        )

        documents = candidate_query.get("documents", [[]])[0]
        metadatas = candidate_query.get("metadatas", [[]])[0]
        distances = candidate_query.get("distances", [[]])[0]
        ids = candidate_query.get("ids", [[]])[0]

        for i in range(len(documents)):
            doc = (documents[i] or "")
            meta = metadatas[i] if i < len(metadatas) else {}
            title = (meta.get("title") or "") if isinstance(meta, dict) else ""
            distance = distances[i] if i < len(distances) else 1.0
            item_id = ids[i] if i < len(ids) else f"vec-{i}"

            haystack = f"{title} {doc}".lower()
            token_hit = product_type_clean in haystack
            fuzzy_title = fuzz.partial_ratio(product_type_clean, title.lower()) if title else 0
            fuzzy_doc = fuzz.partial_ratio(product_type_clean, haystack)
            fuzzy_hit = max(fuzzy_title, fuzzy_doc) >= 86
            semantic_hit = isinstance(distance, (int, float)) and distance <= 0.55

            if token_hit or fuzzy_hit or semantic_hit:
                if item_id in counted_ids:
                    continue

                counted_ids.add(item_id)
                matched_items.append({
                    "document": doc,
                    "metadata": meta if isinstance(meta, dict) else {},
                    "distance": distance,
                    "id": item_id
                })
    except Exception:
        return count_products_by_type(product_type), []

    return len(counted_ids), matched_items[:preview_limit]


def build_search_summary(query, products):
    if not products:
        return f'No strong matches found for "{query}". Try a more specific search.'

    top_titles = []
    prices = []

    for item in products:
        metadata = item.get("metadata", {})
        title = metadata.get("title")
        if title and len(top_titles) < 3:
            top_titles.append(title)

        price_value = metadata.get("price")
        try:
            if price_value is not None and str(price_value).strip() != "":
                prices.append(float(price_value))
        except (TypeError, ValueError):
            pass

    summary_parts = [f'For "{query}", I found {len(products)} relevant products.']

    if top_titles:
        summary_parts.append("Top matches include " + ", ".join(top_titles) + ".")

    if prices:
        summary_parts.append(
            f"Price range is approximately EUR {min(prices):.2f} to EUR {max(prices):.2f}."
        )

    summary_parts.append("See the products below to compare details and choose the best fit.")
    return " ".join(summary_parts)


def _add_fuzzy_matches(query_text, candidates, suggestions, seen, limit, score_cutoff):
    if len(suggestions) >= limit:
        return

    matches = process.extract(
        query_text,
        candidates,
        scorer=fuzz.WRatio,
        limit=limit * 2,
        score_cutoff=score_cutoff
    )

    for match_value, score, _ in matches:
        candidate = match_value.strip()
        if candidate and candidate not in seen:
            suggestions.append(candidate)
            seen.add(candidate)
        if len(suggestions) >= limit:
            return


def get_search_suggestions(query, limit=8):
    q = (query or "").strip().lower()
    if len(q) < 2:
        return []

    suggestions = []
    seen = set()

    # 1) Prefix keyword suggestions (quick and useful for navigation intent).
    for term in SUGGESTION_TERMS:
        if term.startswith(q) and term not in seen:
            suggestions.append(term)
            seen.add(term)
        if len(suggestions) >= limit:
            return suggestions

    # 2) Title-based phrase suggestions.
    for title in SUGGESTION_TITLES:
        lower_title = title.lower()
        if (q in lower_title or lower_title.startswith(q)) and title not in seen:
            suggestions.append(title)
            seen.add(title)
        if len(suggestions) >= limit:
            return suggestions

    # 3) Fuzzy typo-tolerant suggestions (e.g., protien -> protein).
    _add_fuzzy_matches(
        query_text=q,
        candidates=SUGGESTION_TERMS,
        suggestions=suggestions,
        seen=seen,
        limit=limit,
        score_cutoff=78
    )

    if len(suggestions) < limit:
        _add_fuzzy_matches(
            query_text=q,
            candidates=SUGGESTION_TITLES,
            suggestions=suggestions,
            seen=seen,
            limit=limit,
            score_cutoff=72
        )

    if len(suggestions) >= limit:
        return suggestions

    # 4) Semantic fallback from vector DB for partial natural language input.
    try:
        semantic = collection.query(query_texts=[query], n_results=3)
        metas = semantic.get("metadatas", [[]])[0]
        for meta in metas:
            if not isinstance(meta, dict):
                continue
            title = (meta.get("title") or "").strip()
            if title and title not in seen:
                suggestions.append(title)
                seen.add(title)
            if len(suggestions) >= limit:
                return suggestions
    except Exception:
        pass

    return suggestions

@app.route('/')
def home():
    return render_template(
        'index.html',
        summary=None,
        result_count=0,
        total_products=count_total_products(),
        is_count_mode=False,
        count_type=None
    )


@app.route('/suggest', methods=['GET'])
def suggest():
    query = request.args.get('q', '')
    suggestions = get_search_suggestions(query)
    return jsonify({"suggestions": suggestions})

@app.route('/search', methods=['POST'])
def search():
    query = request.form.get('query')
    if not query:
        return render_template(
            'index.html',
            results=[],
            summary=None,
            result_count=0,
            total_products=count_total_products(),
            is_count_mode=False,
            count_type=None
        )

    # If user asks for a count query, return only count output.
    if is_count_query(query):
        product_type = extract_product_type(query)
        total_products = count_total_products()
        if not product_type:
            message = 'Please specify a product type, for example: "how many products are there of type protein".'
            count_results = []
            matched_count = 0
        else:
            matched_count, count_results = get_optimized_count_and_matches(product_type)
            message = (
                f'Count answer: {matched_count} products found for "{product_type}". '
                f'Total products in catalog: {total_products}.'
            )

        return render_template(
            'index.html',
            query=query,
            summary=message,
            results=count_results,
            result_count=matched_count,
            total_products=total_products,
            is_count_mode=True,
            count_type=product_type if product_type else None
        )
    
    # Query ChromaDB for top 6 similar products
    # n_results=6 provides a nice grid layout
    results = collection.query(
        query_texts=[query],
        n_results=6
    )
    
    # Format the results for the template.
    formatted_results = _format_products(results)

    summary = build_search_summary(query, formatted_results)
    total_products = count_total_products()

    return render_template(
        'index.html',
        query=query,
        summary=summary,
        results=formatted_results,
        result_count=len(formatted_results),
        total_products=total_products,
        is_count_mode=False,
        count_type=None
    )

if __name__ == '__main__':
    app.run(debug=True, port=5001)
