from utils.autonomous_generation.llm_api import BaseLLM
from utils.autonomous_generation.logger_wrapper import LoggerWrapper
from utils.autonomous_generation.prompt import CONCEPT_PROMPT_TEMPLATE
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer, util


class ConceptRAG:
    def __init__(
        self,
        concept_llm: BaseLLM,
        rag_type: str,
        logger: LoggerWrapper,
        exam_type: str,
        user_info_text: str,
        document_dir: Path | None = None,
    ):
        self.concept_llm = concept_llm
        self.logger = logger
        self.exam_type = exam_type
        self.user_info_text = user_info_text
        self.document_dir = document_dir or Path.cwd()

        if rag_type not in ["web", "document"]:
            raise ValueError("rag_type must be either 'web' or 'document'")

        self.rag_type = rag_type

        if self.rag_type == "document":
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            self.doc_chunks, self.chunk_embeddings = self.index_documents()

    def search_duckduckgo(self, query):
        """Fetch top DuckDuckGo result titles for a query."""
        self.logger.info("🌐 Searching the web...")
        url = f"https://duckduckgo.com/html/?q={query}"
        headers = {"User-Agent": "Mozilla/5.0"}
        res = requests.get(url, headers=headers)
        soup = BeautifulSoup(res.text, "html.parser")
        results = soup.find_all("a", class_="result__a")
        return [r.get_text() for r in results][:5]

    def index_documents(self):
        """Load and embed all PDF text chunks from the document directory."""
        self.logger.info(f"Indexing PDF documents from {self.document_dir}...")
        chunks = []
        if not self.document_dir.is_dir():
            self.logger.warning(
                f"Document directory does not exist: {self.document_dir}"
            )
            return [], None

        for file in self.document_dir.rglob("*.pdf"):
            try:
                doc = fitz.open(file)
                for page in doc:
                    text = page.get_text()
                    if not text:
                        continue
                    page_chunks = self.chunk_text(text, chunk_size=500)
                    chunks.extend(page_chunks)
            except Exception as e:
                self.logger.info(f"Failed to read {file}: {e}")

        if not chunks:
            self.logger.warning("No PDF chunks found for document RAG.")
            return [], None
        embeddings = self.embedder.encode(chunks, convert_to_tensor=True)
        return chunks, embeddings

    def chunk_text(self, text: str, chunk_size: int = 500) -> list[str]:
        """Split long text into fixed-size word chunks."""
        words = text.split()
        return [
            " ".join(words[i : i + chunk_size])
            for i in range(0, len(words), chunk_size)
        ]

    def get_document(self, query, top_k=5):
        """Return top semantically matched document chunks for a query."""
        self.logger.info("Semantic search in documents...")
        if not self.doc_chunks or self.chunk_embeddings is None:
            self.logger.warning("Document index is empty. Falling back to base concept prompt.")
            return []
        query_embedding = self.embedder.encode(query, convert_to_tensor=True)
        hits = util.semantic_search(
            query_embedding, self.chunk_embeddings, top_k=top_k
        )[0]
        return [self.doc_chunks[hit["corpus_id"]] for hit in hits]

    def build_prompt_from_results(self, results):
        """Build the concept prompt using shared template and retrieved snippets."""
        snippets = "\n".join(results).strip()
        user_info = self.user_info_text
        if snippets:
            user_info = (
                f"{user_info}\n\nAdditional retrieved context:\n{snippets}"
            )
        return CONCEPT_PROMPT_TEMPLATE.format(
            exam_type=self.exam_type,
            user_info=user_info,
        )

    def query_llm(self, prompt):
        """Send the assembled concept prompt to the concept LLM."""
        messages = [{"role": "user", "content": prompt}]
        response = self.concept_llm.completion(messages)
        return response

    def run(self, query):
        """Run retrieval, construct prompt, and return generated concepts."""
        if self.rag_type == "document":
            results = self.get_document(query)
        else:
            results = self.search_duckduckgo(query)

        prompt = self.build_prompt_from_results(results)
        answer = self.query_llm(prompt)

        self.logger.info(f"{answer}")
        return answer
