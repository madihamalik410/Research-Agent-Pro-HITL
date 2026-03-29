import uuid
from langchain_core.messages import HumanMessage
from agent import graph

config = {"configurable": {"thread_id": str(uuid.uuid4())}}

events = list(graph.stream(
    {"messages": [HumanMessage(content="What is quantum computing?")]},
    config=config,
    stream_mode="values"
))

print("Events count:", len(events))
state = graph.get_state(config)
print("Next nodes:", state.next)
print("Tasks:", state.tasks)