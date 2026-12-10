"""Compatibilité avec l'ancien point d'entrée de l'agent."""

from maintidoc.workflow import DocumentWorkflow


class DocumentAgent(DocumentWorkflow):
    """Alias rétrocompatible; le moteur réel est désormais un graphe LangGraph explicite."""
