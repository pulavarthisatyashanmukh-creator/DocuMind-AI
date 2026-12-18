"""Streamlit resource and data caches for DocuMind AI.

The ONNX embedding model is loaded once per process and backend, not for
every rerun. The Ollama status check is cached for a few seconds so an
unreachable local server does not slow down each interaction.
"""

import streamlit as st

from documind.embeddings.embedder import EmbeddingModel
from documind.generation.ollama_client import DEFAULT_BASE_URL, OllamaClient
from documind.ui.service import ollama_status


@st.cache_resource(show_spinner=False)
def get_embedding_model(backend: str) -> EmbeddingModel:
    """Return the cached EmbeddingModel for a backend value."""
    return EmbeddingModel(backend=backend)


@st.cache_data(ttl=15, show_spinner=False)
def get_ollama_status_cached(base_url: str = DEFAULT_BASE_URL) -> dict:
    """Return a cached local Ollama status dictionary."""
    return ollama_status(base_url=base_url)


@st.cache_resource(show_spinner=False)
def get_ollama_client(base_url: str = DEFAULT_BASE_URL) -> OllamaClient:
    """Return the shared Ollama client."""
    return OllamaClient(base_url=base_url)


__all__ = [
    "get_embedding_model",
    "get_ollama_client",
    "get_ollama_status_cached",
]
