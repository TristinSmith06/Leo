from dotenv import load_dotenv

from src.agent.graph import build_graph
from src.app.leo import ask


def main():
    load_dotenv()

    # Build the graph once when the application starts.
    graph = build_graph()

    config = {
        "recursion_limit": 12,
    }


    # Set to False to disable LangSmith tracing for each invocation.
    enable_tracing = True

    print("Agentic RAG system started.")
    print("Type 'exit' to quit.\\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        try:
            print("Invoking graph")
            answer = ask(
                graph=graph,
                question=question,
                config=config,
                enable_tracing=enable_tracing,
            )
            print(f"\\nAssistant: {answer}\\n")

        except Exception as e:
            print(f"\\nError: {e}\\n")


if __name__ == "__main__":
    main()
