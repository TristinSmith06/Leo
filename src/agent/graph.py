from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

from agent.state import AgentState
from agent.nodes import call_agent
from tools.registry import ALL_TOOLS


def build_graph():

    builder = StateGraph(AgentState)

    builder.add_node("agent", call_agent)

    builder.add_node(
        "tools",
        ToolNode(ALL_TOOLS)
    )

    builder.add_edge(START, "agent")

    builder.add_conditional_edges(
        "agent",
        tools_condition,
    )

    builder.add_edge("tools", "agent")

    checkpointer = InMemorySaver()

    return builder.compile(
        checkpointer=checkpointer
    )