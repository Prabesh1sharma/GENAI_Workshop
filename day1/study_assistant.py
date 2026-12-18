import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()  # read .the .env file
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


SYSTEM_PROMPT = """You are StudyBuddy, a patient tutor for beginners.
Rules:
- Use simple English and one analogy.
- Keep answers under 120 words.
- If you are not sure, say so. Do not invent facts.
- End with one short question to check understanding.
"""

MODES = {
    "/explain": "Explain this topic simply:",
    "/summary": "Summarize this in exactly 3 bullet points:",
    "/quiz": "Ask me 3 multiple-choice questions, without answers, about:",
}


def new_messages():
    return [SystemMessage(SYSTEM_PROMPT)]


def build_prompt(text):
    command, _, rest = text.partition(" ")
    if command in MODES and rest:
        return f"{MODES[command]} {rest}"
    return text


llm = ChatGroq(model=model)
# explain, summary, quiz


def main():
    messages = new_messages()
    print("StudyBuddy ready. Commands: /explain /summary /quiz /new /exit")

    while True:
        text = input("\nYou:").strip()
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/new":
            messages = new_messages()
            print("(memory cleared)")
            continue
        messages.append(HumanMessage(build_prompt(text)))

        try:
            response = llm.invoke(messages)
        except Exception as e:
            print(f"API error: {e}")
            continue
        messages.append(AIMessage(response.content))

        print(f"\nStudyBuddy: {response.content}")


if __name__ == "__main__":
    main()
