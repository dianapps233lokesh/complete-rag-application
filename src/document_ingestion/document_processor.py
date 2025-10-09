"""Document processing module for loading and splitting documents."""

from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from langchain.schema import Document
from langchain_community.document_loaders import (
    TextLoader,
    WebBaseLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentProcessor:
    """Handles document loading and processing."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize document processor.

        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks

        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def load_from_url(self, url: str) -> list[Document]:
        """Load document(s) from a URL."""
        loader = WebBaseLoader(url)
        return loader.load()

    def load_with_docling(self, file_path: str | Path) -> Document:
        """Load document(s) from a PDF file using docling."""
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_code_enrichment = True
        pipeline_options.do_formula_enrichment = True
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        result = converter.convert(file_path)
        markdown = result.document.export_to_markdown()
        return Document(page_content=markdown)

    def load_from_txt(self, file_path: str | Path) -> list[Document]:
        """Load document(s) from a TXT file."""
        loader = TextLoader(str(file_path), encoding="utf-8")
        return loader.load()

    def load_from_pdf(self, file_path: str | Path) -> list[Document]:
        """Load document(s) from a PDF file."""
        return [self.load_with_docling(file_path)]

    def load_documents(self, sources: list[str]) -> list[Document]:
        """
        Load documents from URLs, PDF directories, or TXT files.

        Args:
            sources: List of URLs, PDF folder paths, or TXT file paths

        Returns:
            List of loaded documents

        """
        docs: list[Document] = []
        for src in sources:
            if src.startswith(("http://", "https://")):
                docs.extend(self.load_from_url(src))

            path = Path(src)
            if path.is_dir():
                for pdf_file in path.glob("*.pdf"):
                    docs.extend(self.load_from_pdf(pdf_file))
            elif path.suffix.lower() == ".txt":
                docs.extend(self.load_from_txt(path))
            elif path.suffix.lower() == ".pdf":
                docs.extend(self.load_from_pdf(path))
            else:
                msg = (
                    f"Unsupported source type: {src}. "
                    "Use URL, .txt file, or PDF directory."
                )
                raise ValueError(
                    msg,
                )
        return docs

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """
        Split documents into chunks.

        Args:
            documents: List of documents to split

        Returns:
            List of split documents

        """
        return self.splitter.split_documents(documents)

    def process_urls(self, urls: list[str]) -> list[Document]:
        """
        Complete pipeline to load and split documents.

        Args:
            urls: List of URLs to process

        Returns:
            List of processed document chunks

        """
        docs = self.load_documents(urls)
        return self.split_documents(docs)
