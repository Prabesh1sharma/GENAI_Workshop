import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()  # read .the .env file
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
llm = ChatGroq(model=model)
prompt = "Explain what an API is to a 10 year olad in 3 sentences"
response = llm.invoke(prompt)

print(response.content)
