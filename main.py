"""
Application entry point.

This module provides a simple command-line
interface for interacting with the agent.
"""

from agent import Agent
from llm_client import LLMClient
from conversation_context import ConversationContext
from tools.tools import tools
from bootstrap import build_knowledge_base
from retriever import Retriever


def main():
    print("Loading knowledge base...")
    facts_registry, procedures_registry, embeddings_client = build_knowledge_base()
    print(
        f"Knowledge base ready: {len(facts_registry.all_entries())} facts, "
        f"{len(procedures_registry.all_entries())} procedure chunks embedded."
    )

    retriever = Retriever(embeddings_client, facts_registry, procedures_registry)

    context = ConversationContext()

    llm_client = LLMClient()

    agent = Agent(llm_client, context, tools=tools, retriever=retriever)

    print("AI Assistant started. Type 'exit' to quit.")

    while True:
        user_input = input(
            "\nYou: "
        )

        if user_input.lower() == "exit":
            break

        response = agent.process_message(user_input)

        print(f"\nAI: {response}")

        summary = agent.token_tracker.get_summary()
        cost = summary["estimated_cost_usd"]
        cost_str = f"${cost:.4f}" if cost is not None else "n/a"
        print(
            f"[session tokens — prompt: {summary['prompt_tokens']}, "
            f"completion: {summary['completion_tokens']}, "
            f"total: {summary['total_tokens']} | est. cost: {cost_str}]"
        )


if __name__ == "__main__":
    main()
