"""
Abstract base adapter.

Architecture note: The evaluation layer never imports supplier-specific adapters directly.
It works only with CanonicalInteraction objects. Adding a fourth supplier means writing
a new class that inherits from BaseAdapter and implementing the two abstract methods.
Nothing in the metrics, coverage, or adversarial layers needs to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Union

from src.schema.canonical import CanonicalInteraction


class BaseAdapter(ABC):
    """
    Contract that every supplier adapter must fulfil.

    Subclasses implement:
      - ingest(source): parse the supplier-specific format and return canonical records
      - supplier_id property: the stable string identifier for the supplier

    The adapter is responsible for:
      1. Parsing the supplier format (JSON, CSV, etc.)
      2. Mapping fields to the canonical schema
      3. Setting coverage flags for any missing optional fields
         (the CanonicalInteraction model validator sets flags automatically,
          but adapters may add additional flags like SAMPLE_ONLY)
      4. Preserving raw supplier fields in raw_metadata for audit purposes
    """

    @property
    @abstractmethod
    def supplier_id(self) -> str:
        """Stable identifier for this supplier, e.g. 'supplier_a'."""
        ...

    @abstractmethod
    def ingest(self, source: Union[str, Path, dict, list]) -> List[CanonicalInteraction]:
        """
        Parse supplier data and return a list of canonical interactions.

        Args:
            source: File path, dict, or list depending on supplier format.

        Returns:
            List of CanonicalInteraction objects with coverage flags set.
        """
        ...
