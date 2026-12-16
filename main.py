from datetime import datetime
from zoneinfo import ZoneInfo
from uuid import uuid4

from langchain_core.messages import HumanMessage

from src.agent.graph import build_graph

from src.tools.rag.leo_system import retrieve


def main():

    from dotenv import load_dotenv

    load_dotenv()

    # Build the graph once when the application starts.
    graph = build_graph()

    # One thread ID represents one conversation.
    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 12,
    }

    print("Agentic RAG system started.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        current_time = datetime.now(
            ZoneInfo("America/Chicago")
        ).isoformat()

        try:
            print("Invoking graph")
            result = graph.invoke(
                {
                    "messages": [
                        HumanMessage(content=question)
                    ],
                    "original_query": question,
                    "current_time": current_time,
                    "retrieval_history": [],
                    "retrieved_sources": [],
                    "iteration_count": 0,
                    "tool_call_count": 0,
                    "evidence_sufficient": False,
                    "unresolved_questions": [],
                    "final_answer": None,
                },
                config=config,
            )

            
            # Extract the final AI message
            final_message = result["messages"][-1]

            # Extract only text content
            if isinstance(final_message.content, str):
                answer = final_message.content
            else:
                answer = "\n".join(
                    block["text"]
                    for block in final_message.content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                )

            print(f"\nAssistant: {answer}\n")

        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
    