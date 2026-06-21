"""LLM Gemini cho lớp agent (sinh câu trả lời, tool-calling)."""
from functools import lru_cache

from src.config import settings


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.0):
    from langchain_google_genai import ChatGoogleGenerativeAI

    if not settings.google_api_key:
        raise RuntimeError("Thiếu GOOGLE_API_KEY trong .env.")
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=temperature,
        google_api_key=settings.google_api_key,
    )
