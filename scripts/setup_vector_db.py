#!/usr/bin/env python3
"""Ingest policy documents into ChromaDB for RAG chatbot."""
import sys
sys.path.insert(0, ".")
from src.pipeline.synthetic_data import SyntheticDataGenerator
from src.llm_engine.rag_chatbot import RAGChatbot

if __name__ == "__main__":
    docs = SyntheticDataGenerator().generate_policy_documents()
    chatbot = RAGChatbot()
    n = chatbot.ingest_documents(docs)
    print(f"\n✅ Vector DB ready: {len(docs)} docs → {n} chunks")
