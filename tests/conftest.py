"""Shared pytest fixtures."""

import pytest

from documind.embeddings.embedder import clear_embedding_model_cache
from documind.embeddings.sentence_embedder import clear_embedder_cache


@pytest.fixture(autouse=True)
def clear_embedding_caches():
    """Each test starts with empty embedding caches."""
    clear_embedder_cache()
    clear_embedding_model_cache()
    yield
    clear_embedder_cache()
    clear_embedding_model_cache()
