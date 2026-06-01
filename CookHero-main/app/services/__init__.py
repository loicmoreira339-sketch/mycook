"""Service package exports.

Keep package imports lightweight so tests and utility modules can import
submodules without eagerly initializing LLM- or RAG-backed singletons.
"""

__all__ = []
