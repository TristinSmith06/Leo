from tools.rag.rag_system import retrieve
from langchain_core.tools import tool


@tool
def rag_search(query: str) -> dict:
    """
    Search internal FHU policies, procedures, and knowledge documents.

    This tool doesn't work well with searching straight nouns or very short phrases. It works far better when the search is formatted like a question or a statement. 
    All documents this tool searches are Freed-Hardeman related, there is no need to include any variant of the term Freed-Hardeman in the search.

    This tool does not provide information like daily announcements and new information is not immediately added to this tool's database.

    Args:
        query: the question/statement to be searched

    Returns:
        The most relevant information chunks to the query, alongside relevant metadata
    """

    print(f"Called rag search tool with query: {query}")
    result = retrieve(question=query, verbose=False)
    print(result)
    return result
