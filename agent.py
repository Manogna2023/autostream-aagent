import json
import os
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ---------- Load Knowledge Base ----------
with open("knowledge_base.json") as f:
    KB = json.load(f)

KB_TEXT = f"""
AutoStream Pricing:
- Basic Plan: {KB['pricing']['basic']['price']}, {KB['pricing']['basic']['videos']}, {KB['pricing']['basic']['resolution']} resolution
- Pro Plan: {KB['pricing']['pro']['price']}, {KB['pricing']['pro']['videos']}, {KB['pricing']['pro']['resolution']} resolution, {KB['pricing']['pro']['extras']}

Policies:
- Refund Policy: {KB['policies']['refund']}
- Support Policy: {KB['policies']['support']}
"""

# ---------- Mock Lead Capture Tool ----------
def mock_lead_capture(name, email, platform):
    print(f"\n✅ Lead captured successfully: {name}, {email}, {platform}\n")
    return f"Lead captured: {name}, {email}, {platform}"

# ---------- State ----------
class AgentState(TypedDict):
    messages: list
    intent: str
    name: str
    email: str
    platform: str
    lead_captured: bool
    collecting: str

# ---------- LLM Setup ----------
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

SYSTEM_PROMPT = f"""You are a helpful sales assistant for AutoStream, a SaaS video editing tool for content creators.

Use ONLY this knowledge base to answer product questions:
{KB_TEXT}

Your job:
1. Greet users warmly
2. Answer pricing and feature questions accurately using the knowledge base above
3. Detect when a user is ready to sign up
4. Collect their name, email, and creator platform
5. Do NOT ask for personal info unless the user clearly wants to sign up

Be friendly, helpful, and concise.
"""

# ---------- Node 1: Detect Intent ----------
def intent_detector(state: AgentState):
    last_user_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            last_user_msg = m.content.lower()
            break

    high_intent_keywords = [
        "sign up", "subscribe", "buy", "try", "get started",
        "want the pro", "want the basic", "purchase", "join",
        "i'm in", "let's do it", "sounds good", "i want to"
    ]

    inquiry_keywords = [
        "price", "cost", "plan", "feature", "resolution",
        "how much", "what is", "tell me", "explain", "difference"
    ]

    if any(kw in last_user_msg for kw in high_intent_keywords):
        return {"intent": "high_intent"}
    elif any(kw in last_user_msg for kw in inquiry_keywords):
        return {"intent": "inquiry"}
    else:
        return {"intent": "greeting"}

# ---------- Node 2: Chat ----------
def chat_node(state: AgentState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": state["messages"] + [AIMessage(content=response.content)]}

# ---------- Node 3: Lead Collection ----------
def lead_collection_node(state: AgentState):
    name = state.get("name", "")
    email = state.get("email", "")
    platform = state.get("platform", "")
    collecting = state.get("collecting", "")
    messages = state["messages"]

    last_user_msg = ""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            last_user_msg = m.content.strip()
            break

    if collecting == "name" and not name:
        name = last_user_msg
    elif collecting == "email" and not email:
        email = last_user_msg
    elif collecting == "platform" and not platform:
        platform = last_user_msg

    if not name:
        reply = "That's awesome! I'd love to get you started. Could I have your name first?"
        collecting = "name"
    elif not email:
        reply = f"Nice to meet you, {name}! What's your email address?"
        collecting = "email"
    elif not platform:
        reply = "Perfect! And which platform do you mainly create content on? For example YouTube, Instagram, or TikTok?"
        collecting = "platform"
    else:
        mock_lead_capture(name, email, platform)
        reply = (
            f"🎉 Amazing, {name}! You're all set. "
            f"We'll reach out to {email} very soon. "
            f"Welcome to AutoStream Pro — your {platform} content is about to level up!"
        )
        return {
            "messages": messages + [AIMessage(content=reply)],
            "name": name,
            "email": email,
            "platform": platform,
            "lead_captured": True,
            "collecting": ""
        }

    return {
        "messages": messages + [AIMessage(content=reply)],
        "name": name,
        "email": email,
        "platform": platform,
        "collecting": collecting
    }

# ---------- Router ----------
def router(state: AgentState):
    if state.get("lead_captured"):
        return "end"
    if state.get("collecting") or state.get("name") or state.get("email") or state.get("platform"):
        return "lead_collection"
    if state.get("intent") == "high_intent":
        return "lead_collection"
    return "chat"

# ---------- Build Graph ----------
graph = StateGraph(AgentState)
graph.add_node("intent_detector", intent_detector)
graph.add_node("chat", chat_node)
graph.add_node("lead_collection", lead_collection_node)

graph.set_entry_point("intent_detector")
graph.add_conditional_edges("intent_detector", router, {
    "chat": "chat",
    "lead_collection": "lead_collection",
    "end": END
})
graph.add_edge("chat", END)
graph.add_edge("lead_collection", END)

agent = graph.compile()

# ---------- Run ----------
def run():
    print("=" * 50)
    print("🎬 AutoStream AI Assistant")
    print("Type 'quit' to exit")
    print("=" * 50)
    print()

    state = {
        "messages": [],
        "intent": "",
        "name": "",
        "email": "",
        "platform": "",
        "lead_captured": False,
        "collecting": ""
    }

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        state["messages"].append(HumanMessage(content=user_input))
        state = agent.invoke(state)

        last_ai = [m for m in state["messages"] if isinstance(m, AIMessage)]
        if last_ai:
            print(f"\nBot: {last_ai[-1].content}\n")

        if state.get("lead_captured"):
            break

if __name__ == "__main__":
    run()