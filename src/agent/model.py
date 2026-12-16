# from langchain_ollama import ChatOllama
from tools.registry import ALL_TOOLS

# llm = ChatOllama(
#     model="qwen3:1.7b",
#     temperature=0,
# )

# llm_with_tools = llm.bind_tools(ALL_TOOLS)


from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(
    model="claude-haiku-5-5",
    max_tokens=2048,
)

llm_with_tools = llm.bind_tools(
    ALL_TOOLS,
    parallel_tool_calls=True,
)