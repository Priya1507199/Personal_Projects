import os
from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

os.environ["GROQ_API_KEY"] = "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" 

llm = ChatGroq(model="llama-3.1-8b-instant")

class BasicChatState(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: BasicChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]} 


graph = StateGraph(BasicChatState) 
graph.add_node("chatbot", chatbot)
graph.set_entry_point("chatbot")
graph.add_edge("chatbot", END)
app = graph.compile()
current_state = {"messages": []}

print("Chatbot initialized. Type 'exit' to quit.")

while True:
    user_input = input("User: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    current_state["messages"].append(HumanMessage(content=user_input))
    result = app.invoke(current_state) 
    current_state = result
    print(f"AI: {result['messages'][-1].content}")