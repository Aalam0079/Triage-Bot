import os
import json
import datetime
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Vector store ───────────────────────────────────────
print("Loading policy documents...")
loader = TextLoader("policies/department_policy.txt")
documents = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_documents(documents)
embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
vectorstore = Chroma.from_documents(chunks, embeddings)
print(f"Loaded {len(chunks)} policy chunks.")
print("-" * 50)

# ── State — this flows through every node ─────────────
class TriageState(TypedDict):
    enquiry: str
    category: str
    policy: str
    response: str
    urgent: bool
    human_approved: bool
    case_logged: bool

# ── Nodes — each one does one job ─────────────────────

def classify_node(state: TriageState) -> TriageState:
    """Read the enquiry and decide the category and urgency."""
    print("  [Node] Classifying enquiry...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """Classify this government department enquiry.
Reply in this exact JSON format:
{
  "category": "one of: URGENT, COMPLAINT, MEDIA, FINANCIAL, GENERAL",
  "urgent": true or false
}
Only reply with JSON, nothing else."""
            },
            {"role": "user", "content": state["enquiry"]}
        ]
    )
    result = json.loads(response.choices[0].message.content.strip())
    state["category"] = result["category"]
    state["urgent"] = result["urgent"]
    return state

def lookup_policy_node(state: TriageState) -> TriageState:
    """Search policy documents for relevant information."""
    print("  [Node] Looking up policy...")
    docs = vectorstore.similarity_search(state["enquiry"], k=2)
    state["policy"] = "\n".join([doc.page_content for doc in docs])
    return state

def log_case_node(state: TriageState) -> TriageState:
    """Save the case to disk."""
    print("  [Node] Logging case...")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = {
        "timestamp": timestamp,
        "category": state["category"],
        "urgent": state["urgent"],
        "enquiry": state["enquiry"]
    }
    with open("cases.json", "a") as f:
        f.write(json.dumps(entry) + "\n")
    state["case_logged"] = True
    return state

def human_review_node(state: TriageState) -> TriageState:
    """Pause and wait for a human to approve before continuing."""
    print("\n" + "🚨 " * 20)
    print("HUMAN REVIEW REQUIRED")
    print(f"Enquiry  : {state['enquiry']}")
    print(f"Category : {state['category']}")
    print("🚨 " * 20)
    approval = input("\nApprove this response? (yes/no): ").strip().lower()
    state["human_approved"] = approval == "yes"
    return state

def draft_response_node(state: TriageState) -> TriageState:
    """Draft a professional response grounded in policy."""
    print("  [Node] Drafting response...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": f"""You are a government department triage assistant.
Draft a professional response to this enquiry.
Base your response on this policy information:
{state['policy']}
Keep it concise and professional."""
            },
            {"role": "user", "content": state["enquiry"]}
        ]
    )
    state["response"] = response.choices[0].message.content.strip()
    return state

def blocked_response_node(state: TriageState) -> TriageState:
    """Response when human rejected the draft."""
    state["response"] = "This enquiry has been flagged for manual review. A staff member will be in touch shortly."
    return state

# ── Routing functions — decide which node comes next ──

def route_after_classify(state: TriageState) -> Literal["human_review", "lookup_policy"]:
    """Urgent enquiries go to human review. Everything else looks up policy."""
    if state["urgent"]:
        return "human_review"
    return "lookup_policy"

def route_after_human_review(state: TriageState) -> Literal["draft_response", "blocked_response"]:
    """If human approved, draft a response. Otherwise block it."""
    if state["human_approved"]:
        return "draft_response"
    return "blocked_response"

# ── Build the graph ────────────────────────────────────

graph = StateGraph(TriageState)

# Add nodes
graph.add_node("classify", classify_node)
graph.add_node("lookup_policy", lookup_policy_node)
graph.add_node("log_case", log_case_node)
graph.add_node("human_review", human_review_node)
graph.add_node("draft_response", draft_response_node)
graph.add_node("blocked_response", blocked_response_node)

# Set entry point
graph.set_entry_point("classify")

# Add edges (the flow)
graph.add_conditional_edges("classify", route_after_classify)
graph.add_edge("lookup_policy", "draft_response")
graph.add_conditional_edges("human_review", route_after_human_review)
graph.add_edge("draft_response", "log_case")
graph.add_edge("blocked_response", "log_case")
graph.add_edge("log_case", END)

# Compile
app = graph.compile()

# ── Run ───────────────────────────────────────────────

print("Triage Graph: Hello! Paste an enquiry or type 'quit'.")
print("-" * 50)

while True:
    enquiry = input("\nYou: ").strip()

    if enquiry.lower() == "quit":
        print("Goodbye!")
        break

    if not enquiry:
        continue

    initial_state: TriageState = {
        "enquiry": enquiry,
        "category": "",
        "policy": "",
        "response": "",
        "urgent": False,
        "human_approved": False,
        "case_logged": False
    }

    print()
    final_state = app.invoke(initial_state)

    print(f"\nCategory : {final_state['category']}")
    print(f"Urgent   : {final_state['urgent']}")
    print(f"Approved : {final_state['human_approved']}")
    print(f"\nBot: {final_state['response']}")
    print("-" * 50)