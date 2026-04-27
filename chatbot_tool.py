import os
from typing import Annotated, TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

os.environ["GROQ_API_KEY"] = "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"

def multiply(a: int, b: int) -> int:
    """Multiplies a and b. Use this for any math multiplication."""
    return a * b

tools = [multiply]

llm = ChatGroq(model="llama-3.1-8b-instant")
llm_with_tools = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]} 

builder = StateGraph(State)

builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

app = builder.compile()
 
current_state = {"messages": []}
while True:
    user_input = input("User: ")
    if user_input.lower() in ["quit", "exit"]: 
        break
    current_state["messages"].append(HumanMessage(content=user_input))
    result = app.invoke(current_state)
    current_state = result
    
    print(f"AI: {result['messages'][-1].content}")     