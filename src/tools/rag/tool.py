from src.tools.rag.leo_system import retrieve
from langchain_core.tools import tool


@tool
def rag_search(query: str) -> dict:
    """
    Search internal documents from corpus, passed through entire retrieval pipeine
    """

    print(f"Called rag search tool with query: {query}")
    result = retrieve(question=query, verbose=False)
    print(result)
    return result
