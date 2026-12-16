"""Scorers: deterministic checks first, model judges only where code cannot decide."""

from docvault_evals.scoring.base import Score
from docvault_evals.scoring.deterministic import score_deterministic

__all__ = ["Score", "score_deterministic"]
