import os
from typing import Annotated, TypedDict
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch 
from langchain_core.messages import HumanMessage, BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

os.environ["GROQ_API_KEY"] = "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"
os.environ["TAVILY_API_KEY"] = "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"

search_tool = TavilySearch(max_results=2)
tools = [search_tool]

llm = ChatGroq(model="llama-3.1-8b-instant")
llm_with_tools = llm.bind_tools(tools) 


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def call_model(state: AgentState):
    prompt = [
        SystemMessage(content="""
You are a weather assistant.

Rules:
- Use ONLY the information returned by the search tool.
- Do NOT mix multiple locations.
- Do NOT add external knowledge.
- If multiple results exist, pick only the most relevant one.
- Never mention cities not in the user query.

Output must strictly match the user’s location.
""")
    ] + state["messages"]
    
    response = llm_with_tools.invoke(prompt)
    return {"messages": [response]}

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent") 

app = workflow.compile()

# 7. Run the Weather Agent
current_state = {"messages": []}
print("Weather Agent is live! (e.g., 'What's the weather in Paris?')")

while True:
    user_input = input("User: ")
    if user_input.lower() in ["quit", "exit"]: break
    
    current_state["messages"].append(HumanMessage(content=user_input))
    result = app.invoke(current_state)
    current_state = result
    
    print(f"AI: {result['messages'][-1].content}") 