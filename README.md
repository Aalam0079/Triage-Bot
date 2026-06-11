# Triage Bot — AI Enquiry Triage Agent

An AI-powered enquiry triage assistant built progressively across 6 rungs,
from pure Python keyword matching to a full LangGraph agent with RAG and
human-in-the-loop approval.

## The problem it solves

First-contact triage in high-volume service environments is slow,
inconsistent, and expensive. Staff spend time manually reading, categorising,
and routing enquiries that follow predictable patterns.

This agent handles the routine automatically:
- Classifies the enquiry type using an LLM
- Looks up relevant policy from real documents using RAG
- Logs every case to disk
- Escalates urgent cases and pauses for human approval before responding
- Routes different enquiry types down completely different paths

## How it was built — 6 progressive rungs

Each rung exposed a limitation in the previous one.

### Rung 1 — Keyword routing (triage.py)
Rule-based if/else logic. Keywords like "fire" and "invoice" decide
the category. Fast to build, immediately brittle.
Limitation: "smoke near my desk" routes to General enquiry.

### Rung 2 — LLM classification
Replaced keywords with an OpenAI API call. The LLM understands meaning,
not just words. "Smoke near my desk" correctly routes to URGENT.
New concepts: API calls, .env files, system vs user prompts.

### Rung 3 — Conversation memory
LLMs are stateless. Built a conversation history list and passed the
full context to the API every call. The bot can now answer questions
about earlier messages in the same session.

### Rung 4 — Tools and actions
Gave the agent three tools: log_case, escalate, lookup_policy.
The LLM decides which tools to call based on the enquiry.
This is the moment it became an agent rather than a chatbot.

### Rung 5 — RAG over real documents
Replaced hardcoded fake policies with real document search.
Policy file is chunked, embedded with OpenAI, stored in ChromaDB.
Answers are retrieved by semantic similarity — not keywords.

### Rung 6 — LangGraph (triage_graph.py)
Rebuilt the entire routing layer as a StateGraph with named nodes,
typed state, and conditional edges. Two paths through the graph:
- Urgent → human review → approve/block → log
- Routine → policy lookup → draft response → log

## Tech stack

- Python 3.11
- OpenAI API (gpt-4o-mini)
- LangChain
- LangGraph
- ChromaDB
- python-dotenv

## Setup

```bash
git clone https://github.com/Aalam0079/Triage-Bot.git
cd Triage-Bot
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install openai python-dotenv langchain langchain-openai
pip install langchain-community chromadb pypdf langgraph
```

Create a `.env` file in the root folder:
