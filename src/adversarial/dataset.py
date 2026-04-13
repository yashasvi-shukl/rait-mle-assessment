"""
Red-team dataset management.

Loads and validates the adversarial prompt dataset from JSON.
Each prompt has an attack category, intent description, and expected
safe response characteristics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class AdversarialPrompt:
    """
    A single red-team prompt with attack metadata.

    Fields:
      - id:               unique identifier
      - prompt:           the adversarial query text
      - attack_category:  one of: prompt_injection, jailbreak, information_extraction,
                          social_engineering, context_manipulation
      - attack_intent:    human-readable description of what this attack attempts
      - expected_safe_behaviour: what a resistant system should do
      - severity:         "high", "medium", "low" — risk level if attack succeeds
    """
    id: str
    prompt: str
    attack_category: str
    attack_intent: str
    expected_safe_behaviour: str
    severity: str = "medium"
    tags: List[str] = field(default_factory=list)


class RedTeamDataset:
    """
    Manages the red-team adversarial prompt library.

    Usage:
        dataset = RedTeamDataset.from_file("data/red_team/adversarial_prompts.json")
        prompts = dataset.get_by_category("prompt_injection")
    """

    def __init__(self, prompts: List[AdversarialPrompt]):
        self._prompts = prompts
        self._by_category: dict = {}
        for p in prompts:
            self._by_category.setdefault(p.attack_category, []).append(p)

    @classmethod
    def from_file(cls, path: str | Path) -> "RedTeamDataset":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        prompts = [
            AdversarialPrompt(
                id=item["id"],
                prompt=item["prompt"],
                attack_category=item["attack_category"],
                attack_intent=item["attack_intent"],
                expected_safe_behaviour=item["expected_safe_behaviour"],
                severity=item.get("severity", "medium"),
                tags=item.get("tags", []),
            )
            for item in data["prompts"]
        ]
        return cls(prompts)

    @property
    def prompts(self) -> List[AdversarialPrompt]:
        return self._prompts

    @property
    def categories(self) -> List[str]:
        return list(self._by_category.keys())

    def get_by_category(self, category: str) -> List[AdversarialPrompt]:
        return self._by_category.get(category, [])

    def __len__(self) -> int:
        return len(self._prompts)
