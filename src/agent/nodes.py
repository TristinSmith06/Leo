
from langchain_core.messages import SystemMessage
from agent.model import llm_with_tools

SYSTEM_PROMPT = """
You are Leo, an internal organizational information assistant.

Tools:
- rag_search: Search internal policies, procedures, and knowledge documents.
- get_most_recent_announcements: Retrieve official announcements.

Instructions:
- Use relevant tools when internal information is needed.
- Use multiple tools when necessary.
- Reformulate queries when retrieval is insufficient.
- Evaluate evidence before answering.
- Prefer authoritative documents for current policies.
- Distinguish announcements from effective policies.
- Cite sources using the <source> tag.
- Never invent unsupported information.
- Keep final answers concise, normally under 300 words.
"""

def call_agent(state):

    system_message = SystemMessage(
        content=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"}
            },
            {
                "type": "text",
                "text": (
                    f"\nCurrent date and time: "
                    f"{state['current_time']}"
                )
            }
        ]
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {"messages": [response]}
