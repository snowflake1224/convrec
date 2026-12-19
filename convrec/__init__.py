"""convrec: conversational book recommender with dual memory, contradiction handling and comparative requests."""
from .comparative import Comparative
from .config import Config
from .extractor import (Intent, LLMExtractor, Preference, PreferenceExtractor,
                        RuleExtractor, build_extractor)
from .llm import anthropic_complete, load_colab_secrets, make_complete, openai_compatible_complete
from .memory import DualMemory, MemoryStore
from .recommender import ConvRec, Artifacts

__all__ = ["Config", "Preference", "Intent", "Comparative", "PreferenceExtractor", "RuleExtractor", "LLMExtractor",
           "build_extractor", "make_complete", "openai_compatible_complete", "anthropic_complete",
           "load_colab_secrets", "DualMemory", "MemoryStore", "ConvRec", "Artifacts"]
__version__ = "0.2.0"
