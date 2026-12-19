"""SafeMinCache: risk-controlled hierarchical caching for LLM chatbots."""
from .cache import SafeMinCache
from .crc import calibrate, crc_threshold, run_cascade, select_budget_split
from .minhash import LSHIndex, MinHasher

__all__ = ["SafeMinCache", "calibrate", "crc_threshold", "run_cascade",
           "select_budget_split", "LSHIndex", "MinHasher"]
__version__ = "1.0.0"
