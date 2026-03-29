from typing import Annotated, TypedDict
import sqlite3

from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


search = DuckDuckGoSearchRun()
arxiv  = ArxivQueryRun()
wiki   = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2))
tools    = [search, arxiv, wiki]
tool_map = {t.name: t for t in tools}

llm            = ChatOllama(model="llama3.2", temperature=0)
llm_with_tools = llm.bind_tools(tools)


def agent_node(state: AgentState):
    system = SystemMessage(content=(
        "You are a research assistant. "
        "You MUST always use one of your tools to answer the user's question. "
        "Never answer from memory. Always search first."
    ))
    messages = [system] + state["messages"]
    return {"messages": [llm_with_tools.invoke(messages)]}


def should_continue(state: AgentState):
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "end"


def tool_node(state: AgentState):
    """Executes tool calls from the last AIMessage."""
    results = []
    for tc in state["messages"][-1].tool_calls:
        tool_name = tc["name"]
        tool_args = tc["args"]
        result = tool_map[tool_name].invoke(tool_args)
        results.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    return {"messages": results}


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.set_entry_point("agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    builder.add_edge("tools", "agent")

    memory = SqliteSaver(sqlite3.connect("checkpoints.db", check_same_thread=False))
    # interrupt_before=["tools"] pauses the graph BEFORE tools node runs
    # main.py reads the pending tool call from state and asks the human
    return builder.compile(checkpointer=memory, interrupt_before=["tools"])


graph = build_graph()