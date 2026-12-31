from dotenv import load_dotenv
from groq import Groq
from langsmith import traceable
from rich import print

load_dotenv()
# Initialize the official Groq client (reads GROQ_API_KEY automatically)
client = Groq()


@traceable(run_type="llm", name="Groq allam-2-7b model - llm call")
def call_groq(messages: list, model: str):
    return client.chat.completions.create(
        model=model,
        messages=messages,
    )


@traceable(run_type="chain", name="Groq allam-2-7b model - say hello method")
def say_hello(name: str):
    messages = [{"role": "user", "content": f"Say hello to {name}!"}]

    response = call_groq(messages, "allam-2-7b")

    return response.choices[0].message


if __name__ == "__main__":
    print(say_hello("John"))
