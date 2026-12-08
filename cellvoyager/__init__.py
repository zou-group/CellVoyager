"""CellVoyager — AI-powered single-cell transcriptomics analysis."""

__all__ = ["AnalysisAgentV2", "HypothesisGenerator"]


def __getattr__(name):
    # Imported lazily so light modules (cellvoyager.llm, the GUI helpers, the MCP server)
    # don't pull in anndata/scanpy just by importing the package.
    if name == "AnalysisAgentV2":
        from cellvoyager.agent import AnalysisAgentV2

        return AnalysisAgentV2
    if name == "HypothesisGenerator":
        from cellvoyager.hypothesis import HypothesisGenerator

        return HypothesisGenerator
    raise AttributeError(f"module 'cellvoyager' has no attribute {name!r}")
