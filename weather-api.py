import os
import requests
from typing import Annotated, TypedDict

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, BaseMessage, SystemMessage
from langchain.tools import tool

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

os.environ["GROQ_API_KEY"] = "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"
os.environ["OPENWEATHER_API_KEY"] = "2cbbb741a0ad3b7e681d249b561447f7"

def get_weather(city: str):
    api_key = os.environ["OPENWEATHER_API_KEY"]
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"

    try:
        response = requests.get(url)
        data = response.json()

        if response.status_code != 200:
            return f"Error: {data.get('message', 'Unable to fetch weather')}"

        return {
            "location": data["name"],
            "temperature": data["main"]["temp"],
            "feels_like": data["main"]["feels_like"],
            "description": data["weather"][0]["description"],
            "humidity": data["main"]["humidity"],
            "wind_speed": data["wind"]["speed"]
        }

    except Exception as e:
        return f"Error: {str(e)}"


@tool
def weather_tool(city: str):
    """Get current weather for a given city"""
    return get_weather(city)


tools = [weather_tool]


llm = ChatGroq(model="llama-3.1-8b-instant")
llm_with_tools = llm.bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def call_model(state: AgentState):
    prompt = [
        SystemMessage(content="""
You are a weather assistant.

Rules:
- Always call the weather_tool for weather queries.
- Use ONLY the tool output.
- Do NOT add external knowledge.
- Format response clearly:
  Temperature: <value>°C
  Feels Like: <value>°C
  Condition: <description>
  Humidity: <value>%
  Wind Speed: <value> m/s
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


current_state = {"messages": []}

print("Weather Agent is initialized! (type 'exit' to quit)")

while True:
    user_input = input("\nUser: ")

    if user_input.lower() in ["exit", "quit"]:
        break

    current_state["messages"].append(HumanMessage(content=user_input))

    result = app.invoke(current_state)
    current_state = result

    print(f"Bot: {result['messages'][-1].content}") 