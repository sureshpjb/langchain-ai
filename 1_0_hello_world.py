# https://docs.langchain.com/oss/python/langchain/quickstart
from langchain.agents import create_agent
from rich import print

agent = create_agent(
    model="ollama:qwen3.5:9b", system_prompt="You are a helpful assistant"
)

result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "Who are you ?"},
        ]
    }
)

print(result["messages"])
