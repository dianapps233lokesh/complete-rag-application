"""Vector store module for document embedding and retrieval."""

import os

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain_community.vectorstores import FAISS


class VectorStore:
    """Manages vector store operations using HuggingFace embeddings."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        persist_directory: str = "vectorstore_db",
    ):
        """
        Initialize vector store with HuggingFace embeddings.

        Args:
            model_name: Name of the HuggingFace model
            device: 'cpu' or 'cuda:0'
            persist_directory: Directory to save and load the vector store from.
        """
        self.embedding = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},  # ensures CPU or GPU usage
        )
        self.vectorstore = None
        self.retriever = None
        self.persist_directory = persist_directory

    def create_vectorstore(self, documents: list[Document]):
        """
        Create vector store from documents. If a local file exists, it will be loaded.

        Args:
            documents: List of documents to embed. Only used if a local file doesn't exist.
        """
        if os.path.exists(self.persist_directory):
            self.vectorstore = FAISS.load_local(
                self.persist_directory,
                self.embedding,
                allow_dangerous_deserialization=True,
            )
        else:
            self.vectorstore = FAISS.from_documents(documents, self.embedding)
            self.vectorstore.save_local(self.persist_directory)
        self.retriever = self.vectorstore.as_retriever()

    def get_retriever(self):
        """
        Get the retriever instance.

        Returns:
            Retriever instance
        """
        if self.retriever is None:
            raise ValueError(
                "Vector store not initialized. Call create_vectorstore first."
            )
        return self.retriever

    def retrieve(self, query: str) -> list[Document]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query
            k: Number of documents to retrieve

        Returns:
            List of relevant documents
        """
        if self.retriever is None:
            raise ValueError(
                "Vector store not initialized. Call create_vectorstore first."
            )
        return self.retriever.get_relevant_documents(query)
