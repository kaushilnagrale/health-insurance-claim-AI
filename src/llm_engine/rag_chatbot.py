"""
RAG Chatbot — Retrieval-Augmented Generation for health insurance Q&A.

Architecture: Query → Embed → ChromaDB vector search → Top-K docs → LLM → Cited answer
Two modes: 'agent' (technical) and 'member' (plain language).
"""

import os
from typing import Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from src.utils.logger import get_logger
from src.utils.config import get_settings, get_app_config

logger = get_logger(__name__)

AGENT_PROMPT = """You are an AI assistant for health insurance claims agents.
Answer questions precisely using the provided policy documents. Cite specific sections.
Be technical and detailed. If info is not in context, say so clearly."""

MEMBER_PROMPT = """You are a friendly health insurance assistant helping members.
Answer in simple, clear language. Avoid jargon. Be empathetic.
If unsure, suggest calling member services at 1-800-HEALTH."""


class RAGChatbot:
    def __init__(self, persist_dir="./data/chroma_db", collection="policy_documents"):
        self.persist_dir = persist_dir
        self.collection = collection
        self.settings = get_settings()
        self.app_config = get_app_config()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.app_config["llm"]["embeddings"]["model"],
            model_kwargs={"device": "cpu"},
        )
        rag = self.app_config["llm"]["rag"]
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=rag["chunk_size"], chunk_overlap=rag["chunk_overlap"])
        self.vectorstore: Optional[Chroma] = None
        self.llm_client = None

    def _init_llm(self):
        if self.llm_client: return
        from anthropic import Anthropic
        self.llm_client = Anthropic(api_key=self.settings.anthropic_api_key)
        logger.info("LLM client initialized")

    def ingest_documents(self, documents: list[dict]) -> int:
        """Chunk and embed policy documents into ChromaDB."""
        logger.info("Ingesting documents", count=len(documents))
        docs = []
        for d in documents:
            for i, chunk in enumerate(self.splitter.split_text(d["content"])):
                docs.append(Document(page_content=chunk,
                    metadata={"title": d["title"], "plan_type": d.get("plan_type", "ALL"), "chunk": i}))

        os.makedirs(self.persist_dir, exist_ok=True)
        self.vectorstore = Chroma.from_documents(
            docs, self.embeddings, persist_directory=self.persist_dir, collection_name=self.collection)
        logger.info("Ingested", chunks=len(docs))
        return len(docs)

    def load_vectorstore(self):
        self.vectorstore = Chroma(persist_directory=self.persist_dir,
            embedding_function=self.embeddings, collection_name=self.collection)

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        if not self.vectorstore: raise RuntimeError("Vector store not loaded")
        results = self.vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
        return [doc for doc, _ in results]

    def generate(self, query: str, docs: list[Document], mode="agent",
                 claim_ctx: Optional[dict] = None) -> dict:
        """Generate LLM response with retrieved context."""
        self._init_llm()
        context = "\n\n".join(f"[{d.metadata.get('title', '?')}]\n{d.page_content}" for d in docs)
        claim_info = ""
        if claim_ctx:
            claim_info = f"\nClaim: {claim_ctx.get('claim_id')} | Status: {claim_ctx.get('claim_status')} | Amount: ${claim_ctx.get('billed_amount', 0):,.2f}\n"

        system = AGENT_PROMPT if mode == "agent" else MEMBER_PROMPT
        msg = f"{claim_info}\nPolicy Context:\n{context}\n\nQuestion: {query}"

        resp = self.llm_client.messages.create(
            model=self.app_config["llm"]["model"], max_tokens=self.app_config["llm"]["max_tokens"],
            temperature=self.app_config["llm"]["temperature"], system=system,
            messages=[{"role": "user", "content": msg}])

        return {"answer": resp.content[0].text,
                "sources": list(set(d.metadata.get("title", "?") for d in docs)),
                "tokens_used": resp.usage.input_tokens + resp.usage.output_tokens, "mode": mode}

    def chat(self, query: str, mode="agent", claim_ctx=None) -> dict:
        """Full RAG pipeline: retrieve → generate."""
        top_k = self.app_config["llm"]["vector_db"]["top_k"]
        docs = self.retrieve(query, top_k)
        return self.generate(query, docs, mode, claim_ctx)
