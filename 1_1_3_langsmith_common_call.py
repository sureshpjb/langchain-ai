from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from rich import print

load_dotenv()

llm = init_chat_model("allam-2-7b", model_provider="groq")

response = llm.invoke("Say hello to World!")
print(response.content)
