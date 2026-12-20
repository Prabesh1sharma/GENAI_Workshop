import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from tools import ALL_TOOLS

load_dotenv()  # read .the .env file
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
llm = ChatGroq(model=model)
llm_with_tools = llm.bind_tools(ALL_TOOLS)
question = "What is the weather in Kathmandu"
messages = [HumanMessage(question)]
ai_msg = llm_with_tools.invoke(messages)

messages.append(ai_msg)

print("MODEL REQUESTED THESE TOOL CALLS:")
for call in ai_msg.tool_calls:
    print(f"  - {call['name']}({call['args']})")
print()

tools_by_name = {t.name: t for t in ALL_TOOLS}
for call in ai_msg.tool_calls:
    result = tools_by_name[call["name"]].invoke(call["args"])
    print(f"TOOL RESULT [{call['name']}]: {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
print()
final = llm_with_tools.invoke(messages)
print(f"FINAL ANSWER: {final.content}")
