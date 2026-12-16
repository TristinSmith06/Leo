from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage
from langsmith import tracing_context


def ask(
    graph,
    question: str,
    config: dict | None = None,
    enable_tracing: bool = True,
) -> str:
    """Wrapper method for answering a query with Leo"""

    current_time = datetime.now(
        ZoneInfo("America/Chicago")
    ).isoformat()

    initial_state = {
        "messages": [HumanMessage(content=question)],
        "original_query": question,
        "current_time": current_time,
        "retrieval_history": [],
        "retrieved_sources": [],
        "iteration_count": 0,
        "tool_call_count": 0,
        "evidence_sufficient": False,
        "unresolved_questions": [],
        "final_answer": None,
    }

    with tracing_context(enabled=enable_tracing):
        result = graph.invoke(initial_state, config=config)

    final_message = result["messages"][-1]

    if isinstance(final_message.content, str):
        return final_message.content

    return "\\n".join(
        block["text"]
        for block in final_message.content
        if isinstance(block, dict)
        and block.get("type") == "text"
    )
