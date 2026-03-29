import json
import uuid

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.types import Command

from agent import graph


def display_interrupt(tool_name: str, tool_args: dict):
    print("\n" + "-" * 50)
    print("  INTERRUPT — tool call pending approval")
    print("-" * 50)
    print(f"  Tool : {tool_name}")
    print(f"  Args : {json.dumps(tool_args, indent=4)}")
    print("-" * 50)


def get_decision(tool_name: str, tool_args: dict) -> dict:
    display_interrupt(tool_name, tool_args)
    print("\n  [a] Approve   [e] Edit args   [r] Reject")

    while True:
        choice = input("  Decision: ").strip().lower()

        if choice == "a":
            print("  Approved.")
            return {"action": "approve", "tool_args": tool_args}

        elif choice == "e":
            print(f"  Current args: {json.dumps(tool_args)}")
            print('  Enter new args as JSON e.g. {"query": "new search"}')
            raw = input("  > ").strip()
            try:
                new_args = json.loads(raw)
                print(f"  Updated args: {json.dumps(new_args)}")
                return {"action": "edit", "tool_args": new_args}
            except json.JSONDecodeError:
                print("  Invalid JSON. Approving with original args.")
                return {"action": "approve", "tool_args": tool_args}

        elif choice == "r":
            reason = input("  Reason (optional): ").strip()
            print("  Rejected.")
            return {"action": "reject", "reason": reason or "none"}

        else:
            print("  Please type a, e, or r.")


def get_pending_tool(config):
    state = graph.get_state(config)
    if not state.next:
        return None, None
    messages = state.values.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            tc = msg.tool_calls[0]
            return tc["name"], tc["args"]
    return None, None


def run(query: str):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"\n  Query: {query}\n")

    for event in graph.stream(
        {"messages": [HumanMessage(content=query)]},
        config=config,
        stream_mode="values"
    ):
        msg = event["messages"][-1]
        if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
            print(f"\n  Agent: {msg.content}")

    while True:
        state = graph.get_state(config)
        if not state.next:
            break

        tool_name, tool_args = get_pending_tool(config)
        if not tool_name:
            break

        decision = get_decision(tool_name, tool_args)

        if decision["action"] == "reject":
            messages = state.values.get("messages", [])
            last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage) and m.tool_calls), None)
            if last_ai:
                fake_result = ToolMessage(
                    content=f"[Tool `{tool_name}` was rejected. Reason: {decision['reason']}]",
                    tool_call_id=last_ai.tool_calls[0]["id"]
                )
                graph.update_state(config, {"messages": [fake_result]}, as_node="tools")

        else:
            if decision["action"] == "edit":
                messages = state.values.get("messages", [])
                last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage) and m.tool_calls), None)
                if last_ai:
                    updated_tool_calls = [{**tc, "args": decision["tool_args"]} for tc in last_ai.tool_calls]
                    updated_ai = last_ai.model_copy(update={"tool_calls": updated_tool_calls})
                    graph.update_state(config, {"messages": [updated_ai]}, as_node="agent")

            for event in graph.stream(
                Command(resume={}),
                config=config,
                stream_mode="values"
            ):
                msg = event["messages"][-1]
                if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
                    print(f"\n  Agent: {msg.content}")

    print("\n" + "-" * 50)
    print("  Session complete.")
    print("-" * 50 + "\n")


def main():
    print("\n" + "=" * 50)
    print("   Research Agent Pro  |  HITL Agentic AI")
    print("=" * 50)

    while True:
        try:
            query = input("\n  Research question: ").strip()
            if not query:
                continue
            run(query)
            if input("  Another query? [y/n]: ").strip().lower() != "y":
                print("\n  Goodbye!\n")
                break
        except KeyboardInterrupt:
            print("\n\n  Goodbye!\n")
            break


if __name__ == "__main__":
    main()