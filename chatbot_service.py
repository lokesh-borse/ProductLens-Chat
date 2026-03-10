import re
from collections import Counter


class ProductChatbotService:
    """Real-world style service layer for search and chat logic."""

    OUT_OF_SCOPE_REPLY = (
        "I'm a shopping assistant here to help you find the best products! "
        "I can't answer that, but I'd be happy to help you search our catalog. "
        "What are you looking for today?"
    )
    STANDARD_ERROR_REPLY = "The assistant is temporarily unavailable. Please try again."

    def __init__(self, collection, nlg_service=None):
        self.collection = collection
        self.nlg_service = nlg_service

    def search_products(self, query, limit=6):
        count_note = self._build_count_note(query)
        formatted_results = self._retrieve_products(query=query, limit=limit)
        avg_similarity = self._calculate_average_similarity(formatted_results)
        fallback_summary = self._build_search_summary(query, formatted_results, count_note=count_note)
        summary_context = {
            "query": query,
            "count_summary": count_note,
            "average_similarity_score": avg_similarity,
            "results": self._serialize_results_for_prompt(formatted_results),
        }
        summary = self._generate_nlg_response(
            user_query=query,
            intent="search",
            context_payload=summary_context,
            fallback_text=fallback_summary,
        )

        return {
            "results": formatted_results,
            "summary": summary,
        }

    def _retrieve_products(self, query, limit=6):
        raw_results = self.collection.query(query_texts=[query], n_results=limit)
        return self._format_query_results(raw_results)

    def chat(self, message):
        normalized = self._normalize(message)
        if not normalized:
            return {
                "answer": "Please type a question, for example: 'recommend products for dry skin under 30'.",
                "results": [],
            }

        if self._is_greeting(normalized):
            return {
                "answer": (
                    "I can help you find products, compare options, and filter by budget. "
                    "Try asking: 'recommend products for sensitive skin under 25'."
                ),
                "results": [],
            }

        if not self._is_in_scope_query(normalized):
            return {
                "answer": self.OUT_OF_SCOPE_REPLY,
                "results": [],
            }

        if self._is_total_count_query(normalized) or self._extract_count_topic(normalized):
            return self._handle_count_query(message)

        if self._is_compare_query(normalized):
            return self._handle_compare_query(normalized)

        search_output = self.search_products(message, limit=5)
        guidance = self._build_chat_guidance(normalized, search_output["results"])
        fallback_answer = f"{search_output['summary']} {guidance}".strip()
        chat_context = {
            "query": message,
            "search_summary": search_output["summary"],
            "guidance": guidance,
            "results": self._serialize_results_for_prompt(search_output["results"]),
        }
        answer = self._generate_nlg_response(
            user_query=message,
            intent="chat_search",
            context_payload=chat_context,
            fallback_text=fallback_answer,
        )

        return {
            "answer": answer,
            "results": search_output["results"],
        }

    def _format_query_results(self, raw_results):
        documents = raw_results.get("documents", [[]])[0]
        metadatas = raw_results.get("metadatas", [[]])[0]
        distances = raw_results.get("distances", [[]])[0]
        ids = raw_results.get("ids", [[]])[0]

        formatted = []
        for i in range(len(documents)):
            distance = distances[i] if i < len(distances) else 1.0
            formatted.append(
                {
                    "document": documents[i],
                    "metadata": metadatas[i] if i < len(metadatas) and metadatas[i] else {},
                    "distance": distance,
                    "similarity_score": self._distance_to_similarity(distance),
                    "id": ids[i] if i < len(ids) else str(i),
                }
            )
        return formatted

    def _build_chat_guidance(self, normalized, formatted_results):
        if not formatted_results:
            return "I can also refine by budget or category if you share your target."

        budget = self._extract_budget(normalized)
        category = self._extract_category(normalized)

        notes = []
        if budget is not None:
            notes.append(f"I noticed your budget is around EUR {budget:.2f}.")
        if category:
            notes.append(f"You seem interested in '{category}' products.")

        notes.append("You can ask me to compare two products by saying: compare Product A and Product B.")
        return " ".join(notes)

    def _build_count_note(self, query):
        topic = self._extract_count_topic(query)
        is_total_count = self._is_total_count_query(query)

        if is_total_count:
            total_count = self.collection.count()
            return f"Count answer: There are {total_count} products in total."

        if topic:
            related_count = self._count_related_products(topic)
            return f"Count answer: {related_count} products are related to '{topic}'."

        return None

    def _build_search_summary(self, query, formatted_results, count_note=None):
        prefix = f"{count_note} " if count_note else ""

        if not formatted_results:
            return f"{prefix}No close matches found for '{query}'. Try a more specific phrase.".strip()

        top_titles = [
            item.get("metadata", {}).get("title")
            for item in formatted_results[:3]
            if item.get("metadata", {}).get("title")
        ]
        title_text = ", ".join(top_titles) if top_titles else "the top matching products"

        categories = [
            item.get("metadata", {}).get("category")
            for item in formatted_results
            if item.get("metadata", {}).get("category")
        ]
        category_text = ""
        if categories:
            most_common_category = Counter(categories).most_common(1)[0][0]
            category_text = f" Most results are in the {most_common_category} category."

        scores = [item.get("similarity_score", 0.0) for item in formatted_results]
        avg_score = sum(scores) / len(scores)

        return (
            f"{prefix}Found {len(formatted_results)} relevant products for '{query}'. "
            f"Top matches include {title_text}. "
            f"Average match score is {avg_score:.2f}.{category_text}"
        )

    def _is_compare_query(self, normalized):
        return "compare" in normalized and (" and " in normalized or " vs " in normalized)

    def _handle_compare_query(self, normalized):
        left, right = self._extract_compare_terms(normalized)
        if not left or not right:
            return {
                "answer": "Please use this format: compare Product A and Product B.",
                "results": [],
            }

        left_result = self._retrieve_products(left, limit=1)
        right_result = self._retrieve_products(right, limit=1)

        if not left_result or not right_result:
            return {
                "answer": "I could not confidently find both products. Please provide clearer product names.",
                "results": left_result + right_result,
            }

        a = left_result[0]
        b = right_result[0]

        a_title = a.get("metadata", {}).get("title", "Product A")
        b_title = b.get("metadata", {}).get("title", "Product B")
        a_price = a.get("metadata", {}).get("price", "N/A")
        b_price = b.get("metadata", {}).get("price", "N/A")
        a_category = a.get("metadata", {}).get("category", "N/A")
        b_category = b.get("metadata", {}).get("category", "N/A")

        fallback_answer = (
            f"Comparison:\n"
            f"- {a_title}: category {a_category}, price EUR {a_price}.\n"
            f"- {b_title}: category {b_category}, price EUR {b_price}.\n"
            "Tell me your main goal (budget, skin type, or concern) and I will recommend one."
        )
        comparison_context = {
            "comparison": {
                "left": {
                    "title": a_title,
                    "category": a_category,
                    "price": a_price,
                    "similarity_score": a.get("similarity_score", 0.0),
                    "document": a.get("document", ""),
                },
                "right": {
                    "title": b_title,
                    "category": b_category,
                    "price": b_price,
                    "similarity_score": b.get("similarity_score", 0.0),
                    "document": b.get("document", ""),
                },
            }
        }
        answer = self._generate_nlg_response(
            user_query=f"compare {left} and {right}",
            intent="compare",
            context_payload=comparison_context,
            fallback_text=fallback_answer,
        )

        return {
            "answer": answer,
            "results": [a, b],
        }

    def _handle_count_query(self, message):
        count_note = self._build_count_note(message)
        if not count_note:
            return {
                "answer": "I could not determine the exact count request. Try: how many products are there?",
                "results": [],
            }

        count_context = {
            "query": message,
            "count_summary": count_note,
            "instruction": "Answer the count question briefly using only the count summary.",
        }
        answer = self._generate_nlg_response(
            user_query=message,
            intent="count",
            context_payload=count_context,
            fallback_text=count_note,
        )

        return {
            "answer": answer,
            "results": [],
        }

    def _serialize_results_for_prompt(self, formatted_results):
        serialized = []
        for item in formatted_results:
            metadata = item.get("metadata", {})
            serialized.append(
                {
                    "id": item.get("id"),
                    "title": metadata.get("title"),
                    "category": metadata.get("category"),
                    "price": metadata.get("price"),
                    "url": metadata.get("url"),
                    "similarity_score": round(float(item.get("similarity_score", 0.0)), 4),
                    "snippet": item.get("document", "")[:280],
                }
            )
        return serialized

    def _generate_nlg_response(self, user_query, intent, context_payload, fallback_text):
        if not self.nlg_service:
            return fallback_text

        if hasattr(self.nlg_service, "is_configured") and not self.nlg_service.is_configured():
            return fallback_text

        try:
            return self.nlg_service.generate_response(
                user_query=user_query,
                intent=intent,
                context_payload=context_payload,
            )
        except Exception:
            return self.STANDARD_ERROR_REPLY

    def _extract_compare_terms(self, normalized):
        match = re.search(r"compare\s+(.+?)\s+(?:and|vs)\s+(.+)", normalized)
        if not match:
            return None, None
        return match.group(1).strip(), match.group(2).strip()

    def _normalize(self, text):
        return (text or "").strip().lower()

    def _is_greeting(self, normalized):
        greeting_tokens = {
            "hi",
            "hello",
            "hey",
            "help",
            "thanks",
            "thank you",
            "good morning",
            "good afternoon",
            "good evening",
        }
        return normalized in greeting_tokens

    def _calculate_average_similarity(self, formatted_results):
        if not formatted_results:
            return 0.0
        scores = [item.get("similarity_score", 0.0) for item in formatted_results]
        return round(sum(scores) / len(scores), 4)

    def _is_in_scope_query(self, normalized):
        shopping_keywords = {
            "product",
            "products",
            "shop",
            "shopping",
            "buy",
            "price",
            "cost",
            "budget",
            "recommend",
            "search",
            "catalog",
            "compare",
            "count",
            "category",
            "skin",
            "serum",
            "cleanser",
            "cream",
            "moisturizer",
            "supplement",
            "oil",
            "mask",
        }
        blocked_patterns = [
            r"\bweather\b",
            r"\bpolitic",
            r"\bcode\b",
            r"\bpython\b",
            r"\bjavascript\b",
            r"\bmath\b",
            r"\bhistory\b",
            r"\bnews\b",
            r"\bstock market\b",
        ]

        if any(re.search(pattern, normalized) for pattern in blocked_patterns):
            return False

        if self._extract_budget(normalized) is not None:
            return True

        if self._extract_category(normalized):
            return True

        if self._extract_count_topic(normalized) or self._is_total_count_query(normalized):
            return True

        return any(keyword in normalized for keyword in shopping_keywords)

    def _extract_budget(self, query):
        patterns = [
            r"under\s+(\d+(?:\.\d+)?)",
            r"below\s+(\d+(?:\.\d+)?)",
            r"budget\s+(\d+(?:\.\d+)?)",
            r"(\d+(?:\.\d+)?)\s*(?:eur|euro)",
        ]
        for pattern in patterns:
            match = re.search(pattern, query)
            if match:
                return float(match.group(1))
        return None

    def _extract_category(self, query):
        categories = ["serum", "cleanser", "cream", "moisturizer", "supplement", "oil", "mask"]
        for category in categories:
            if category in query:
                return category
        return None

    def _extract_count_topic(self, query):
        normalized = self._normalize(query)
        patterns = [
            r"how many products (?:are )?(?:related to|for|about|in)\s+(.+?)[\?\.!]*$",
            r"how many\s+(.+?)\s+products[\?\.!]*$",
        ]
        for pattern in patterns:
            match = re.search(pattern, normalized)
            if match:
                topic = match.group(1).strip(" '\"?!.")
                return topic.removeprefix("the ").strip()
        return None

    def _is_total_count_query(self, query):
        normalized = self._normalize(query)
        patterns = [
            r"^how many products are there[\?\.!]*$",
            r"^how many products do (?:you|we) have[\?\.!]*$",
            r"^what(?:'s| is) the total (?:number )?of products[\?\.!]*$",
            r"^total products[\?\.!]*$",
            r"^number of products[\?\.!]*$",
        ]
        return any(re.search(pattern, normalized) for pattern in patterns)

    def _count_related_products(self, topic):
        all_items = self.collection.get(include=["documents", "metadatas"])
        documents = all_items.get("documents", [])
        metadatas = all_items.get("metadatas", [])

        count = 0
        for index, document in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
            searchable_text = " ".join(
                [
                    str(metadata.get("title", "")),
                    str(metadata.get("category", "")),
                    str(document or ""),
                ]
            ).lower()
            if self._topic_matches(topic, searchable_text):
                count += 1

        return count

    def _topic_matches(self, topic, text):
        topic_tokens = [token for token in re.findall(r"[a-z0-9]+", topic.lower()) if len(token) > 2]
        if not topic_tokens:
            return False

        if len(topic_tokens) == 1:
            return topic_tokens[0] in text

        return all(token in text for token in topic_tokens)

    def _distance_to_similarity(self, distance):
        return 1.0 / (1.0 + max(0.0, float(distance)))
