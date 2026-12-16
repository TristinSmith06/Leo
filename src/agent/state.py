from typing import TypedDict, Optional, Annotated
from langgraph.graph import MessagesState


class AgentState(MessagesState):
    original_query: str
    current_time: str

    retrieval_history: list
    retrieved_sources: list

    iteration_count: int
    tool_call_count: int

    evidence_sufficient: bool
    unresolved_questions: list

    final_answer: Optional[str]