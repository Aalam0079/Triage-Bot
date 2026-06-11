import os
import json
import datetime
from openai import OpenAI
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Build the vector store from policy documents ───────
print("Loading policy documents...")

loader = TextLoader("policies/department_policy.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40
)
chunks = splitter.split_documents(documents)

embeddings = OpenAIEmbeddings(
    api_key=os.getenv("OPENAI_API_KEY")
)
vectorstore = Chroma.from_documents(chunks, embeddings)

print(f"Loaded {len(chunks)} policy chunks into vector store.")
print("-" * 50)

# ── Tools ──────────────────────────────────────────────

def log_case(category, summary):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = {
        "timestamp": timestamp,
        "category": category,
        "summary": summary
    }
    with open("cases.json", "a") as f:
        f.write(json.dumps(entry) + "\n")
    return f"Case logged at {timestamp}"

def escalate(reason):
    print(f"\n🚨 ESCALATION TRIGGERED: {reason}")
    return f"Escalated to human operator. Reason: {reason}"

def lookup_policy(topic):
    docs = vectorstore.similarity_search(topic, k=2)
    if docs:
        return "\n".join([doc.page_content for doc in docs])
    return "No relevant policy found."

# ── Tool definitions for the LLM ───────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "log_case",
            "description": "Log an enquiry case to the system",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "summary": {"type": "string"}
                },
                "required": ["category", "summary"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "escalate",
            "description": "Escalate urgent or sensitive enquiries to a human operator",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"}
                },
                "required": ["reason"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_policy",
            "description": "Search department policy documents for relevant information",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"}
                },
                "required": ["topic"]
            }
        }
    }
]

SYSTEM_PROMPT = """You are a triage assistant for a government department.
For every enquiry:
1. Log the case using log_case
2. Search policy documents using lookup_policy
3. Escalate using escalate if urgent or sensitive
4. Give a professional response grounded in the policy you found"""

conversation_history = []

def run_tool(tool_name, tool_args):
    if tool_name == "log_case":
        return log_case(**tool_args)
    elif tool_name == "escalate":
        return escalate(**tool_args)
    elif tool_name == "lookup_policy":
        return lookup_policy(**tool_args)
    return "Tool not found"

def chat(user_message):
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    while True:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history,
            tools=TOOLS,
            tool_choice="auto"
        )

        message = response.choices[0].message

        if message.tool_calls:
            conversation_history.append(message)
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                print(f"  → Using tool: {tool_name}({tool_args})")
                result = run_tool(tool_name, tool_args)
                conversation_history.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })
        else:
            final_reply = message.content.strip()
            conversation_history.append({
                "role": "assistant",
                "content": final_reply
            })
            return final_reply

print("Triage Bot: Hello! Paste an enquiry, or type 'quit' to exit.")
print("-" * 50)

while True:
    enquiry = input("You: ")

    if enquiry.lower() == "quit":
        print("Triage Bot: Goodbye!")
        break

    if len(enquiry.strip()) == 0:
        print("Triage Bot: Please enter an enquiry.")
        continue

    print()
    reply = chat(enquiry)
    print(f"\nBot: {reply}")
    print("-" * 50)