import json
import os
import urllib.error
import urllib.request


class GeminiNLGService:
    """Small wrapper around Gemini REST API for response generation."""

    SYSTEM_PROMPT = (
        "You are a helpful, expert e-commerce shopping assistant. "
        "Your job is to help users find products, compare items, and make purchasing decisions "
        "based ONLY on the provided database context.\n\n"
        "Rules:\n"
        "1. Only answer questions related to the provided product data, shopping, and greetings.\n"
        "2. Do not invent products, prices, or features. If the answer is not in the provided context, "
        "state that you do not have that information.\n"
        "3. If the user asks a question entirely unrelated to shopping or our products (e.g., math, history, "
        "coding, general advice), you MUST reply with: \"I'm a shopping assistant here to help you find the "
        "best products! I can't answer that, but I'd be happy to help you search our catalog. What are you "
        "looking for today?\"\n"
        "4. Keep responses concise, friendly, and structured."
    )

    def __init__(self, api_key=None, model=None, timeout_seconds=12):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        self.timeout_seconds = timeout_seconds

    def is_configured(self):
        return bool(self.api_key)

    def generate_response(self, user_query, intent, context_payload):
        if not self.is_configured():
            raise RuntimeError("Gemini API key is not configured.")

        serialized_context = json.dumps(context_payload, ensure_ascii=True, indent=2)
        user_prompt = (
            f"User query:\n{user_query}\n\n"
            f"Detected intent: {intent}\n\n"
            "Database context (JSON):\n"
            f"{serialized_context}\n\n"
            "Write a concise markdown response using only this context."
        )

        request_body = {
            "system_instruction": {
                "parts": [{"text": self.SYSTEM_PROMPT}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": {
                "temperature": 0.25,
                "maxOutputTokens": 420,
            },
        }

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = json.dumps(request_body).encode("utf-8")
        request = urllib.request.Request(
            url=url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore") if hasattr(exc, "read") else str(exc)
            raise RuntimeError(f"Gemini API HTTP error: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Gemini API network error: {exc}") from exc
        except TimeoutError as exc:
            raise RuntimeError("Gemini API timeout") from exc

        candidates = response_data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini API returned no candidates: {response_data}")

        parts = ((candidates[0].get("content") or {}).get("parts") or [])
        output_text = "\n".join(part.get("text", "") for part in parts if part.get("text"))

        if not output_text.strip():
            raise RuntimeError(f"Gemini API returned empty text: {response_data}")

        return output_text.strip()
