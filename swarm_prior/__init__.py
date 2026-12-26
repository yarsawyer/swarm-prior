"""Swarm Prior V3: Externalized, live-retrained Daughter-style micro-LM priors with standalone formal relational discovery."""

from .descriptors import DomainOntology, build_default_ontology
from .micro_prior import MicroPrior, MicroPriorConfig
from .codec import (
    ArithmeticCodec,
    fixed_field_schema_bits,
    compute_token_residuals,
    collective_residual_metrics,
)
from .record_store import SharedRecord, SharedRecordStore
from .discovery import DiscoveredDistinction, discover_separating_observation

__all__ = [
    "DomainOntology",
    "build_default_ontology",
    "MicroPrior",
    "MicroPriorConfig",
    "ArithmeticCodec",
    "fixed_field_schema_bits",
    "compute_token_residuals",
    "collective_residual_metrics",
    "SharedRecord",
    "SharedRecordStore",
    "DiscoveredDistinction",
    "discover_separating_observation",
]
