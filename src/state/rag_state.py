"""RAG state definition for LangGraph."""


from langchain.schema import Document
from pydantic import BaseModel


class RAGState(BaseModel):
    """State object for RAG workflow."""

    question: str
    retrieved_docs: list[Document] = []
    answer: str = ""
