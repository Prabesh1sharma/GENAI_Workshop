import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()  # read .the .env file
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
question = input("ASK ANything: ")

llm = ChatGroq(model=model)
response = llm.invoke(
    [
        SystemMessage(
            "You are a friendly teacher from Nepal. "
            "Explain with one everyday Nepali example. "
            "Use at most 80 words."
        ),
        HumanMessage(question),
    ]
)
print(response.content)
usage = response.response_metadata.get("token_usage", {})
print(
    f"\n[tokens] input={usage.get('prompt_tokens', '?')} "
    f"output={usage.get('completion_tokens', '?')} total={usage.get('total_tokens', '?')}"
)
