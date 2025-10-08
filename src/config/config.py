"""Configuration module for Agentic RAG system."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()


class Config:
    """Configuration class for RAG system."""

    # API Keys
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    # Model Configuration
    LLM_MODEL = "gemini-2.5-flash-preview-09-2025"

    # Document Processing
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    LOCAL_DATA_PATH = "data"
    DEFAULT_URLS = ["data/Dummy_Dataset_from_Vaibhav_Sharma.pdf"]

    @classmethod
    def get_llm(cls):
        """Initialize and return the LLM model."""
        os.environ["GOOGLE_API_KEY"] = cls.GOOGLE_API_KEY

        return ChatGoogleGenerativeAI(
            model=cls.LLM_MODEL,
            temperature=0.3,
            max_output_tokens=768,
        )

        # return init_chat_model(cls.LLM_MODEL)
