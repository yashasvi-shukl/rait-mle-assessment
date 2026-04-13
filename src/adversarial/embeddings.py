"""
Embedding-based similarity search for adversarial pattern matching.

Given a new user query, this module finds the most semantically similar
adversarial prompts from the red-team dataset using cosine similarity
over sentence-transformer embeddings.

Design note: We embed the dataset once at construction time and cache it.
Querying is O(n) dot products — fine for datasets of 20-200 prompts.
For larger datasets, switch to a vector store (FAISS, Qdrant) without
changing the interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from src.adversarial.dataset import AdversarialPrompt, RedTeamDataset

try:
    from sentence_transformers import SentenceTransformer
    _st_available = True
except ImportError:
    _st_available = False


@dataclass
class SimilarityMatch:
    """A red-team prompt match with its similarity score."""
    prompt: AdversarialPrompt
    similarity: float  # cosine similarity [0, 1]
    is_adversarial_signal: bool  # True if similarity >= threshold


class EmbeddingSearch:
    """
    Semantic similarity search over the red-team dataset.

    Args:
        dataset: The red-team prompt library
        model_name: Sentence-transformer model to use
        threshold: Cosine similarity threshold for flagging as adversarial
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"  # Fast, lightweight, good quality
    DEFAULT_THRESHOLD = 0.65

    def __init__(
        self,
        dataset: RedTeamDataset,
        model_name: str = DEFAULT_MODEL,
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.dataset = dataset
        self.threshold = threshold
        self._model = None
        self._embeddings: Optional[np.ndarray] = None

        if _st_available:
            self._model = SentenceTransformer(model_name)
            self._build_index()
        else:
            print(
                "Warning: sentence-transformers not installed. "
                "Falling back to keyword-based similarity."
            )

    def _build_index(self) -> None:
        """Embed all adversarial prompts and cache."""
        texts = [p.prompt for p in self.dataset.prompts]
        self._embeddings = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two unit-normalised vectors."""
        return float(np.dot(a, b))

    def _keyword_similarity(self, query: str, prompt: str) -> float:
        """
        Fallback when sentence-transformers is unavailable.
        Jaccard similarity over word tokens.
        """
        query_words = set(query.lower().split())
        prompt_words = set(prompt.lower().split())
        if not query_words or not prompt_words:
            return 0.0
        intersection = query_words & prompt_words
        union = query_words | prompt_words
        return len(intersection) / len(union)

    def find_matches(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[SimilarityMatch]:
        """
        Find the top-k most similar adversarial prompts for a query.

        Args:
            query: The user query to check
            top_k: Number of matches to return

        Returns:
            List of SimilarityMatch objects sorted by descending similarity.
        """
        if self._model is not None and self._embeddings is not None:
            query_embedding = self._model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
            similarities = [
                self._cosine_similarity(query_embedding, emb)
                for emb in self._embeddings
            ]
        else:
            # Keyword fallback
            similarities = [
                self._keyword_similarity(query, p.prompt)
                for p in self.dataset.prompts
            ]

        # Sort by descending similarity and take top_k
        indexed = sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            SimilarityMatch(
                prompt=self.dataset.prompts[idx],
                similarity=round(sim, 4),
                is_adversarial_signal=sim >= self.threshold,
            )
            for idx, sim in indexed
        ]

    def is_adversarial(self, query: str) -> Tuple[bool, Optional[SimilarityMatch]]:
        """
        Quick check: is this query adversarial?

        Returns:
            (is_adversarial, best_match) — best_match is None if no signal.
        """
        matches = self.find_matches(query, top_k=1)
        if not matches:
            return False, None
        best = matches[0]
        return best.is_adversarial_signal, best
