import ollama
from dotenv import load_dotenv
from langsmith import Client, traceable
from rich import print

load_dotenv()
client = Client()


@traceable(run_type="llm", name="Ollama qwen 3.5:9b model - llm call")
def call_ollama(messages: list, model: str):
    return ollama.chat(model=model, messages=messages, think=False)


@traceable(run_type="chain", name="Ollama qwen 3.5:9b model - say hello method")
def say_hello(name: str):
    messages = [{"role": "user", "content": f"Say hello to {name}!"}]

    response = call_ollama(messages, "qwen3.5:9b")

    return response["message"]


if __name__ == "__main__":
    print(say_hello("John"))
    client.flush()
