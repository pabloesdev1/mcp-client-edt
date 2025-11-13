import asyncio
import os
from typing_extensions import Literal
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END

load_dotenv()

client = MultiServerMCPClient(
    {
        "db-server": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@supabase/mcp-server-supabase", f"--project-ref={os.getenv('SUPABASE_PROJECT_ID')}"],
            "env": {
                "SUPABASE_ACCESS_TOKEN": os.getenv("SUPABASE_ACCESS_TOKEN")
            }
        },
        "my-server": {
            "transport": "streamable_http",
            "url": "https://mcp-server-demo1.fastmcp.app/mcp",
            "headers": {"Authorization": f"Bearer my-secret-token"}
        }
    }
)

tools = asyncio.run(client.get_tools())
print(f"Loaded tools: {[tool.name for tool in tools]}")
execute_sql_tool = None
send_email_tool = None

for tool in tools:
    if tool.name == "execute_sql":
        execute_sql_tool = tool
    elif tool.name == "send_email":
        send_email_tool = tool


class AgentState(BaseModel):
    user_message: str
    client_name: str | None = None
    client_email: str | None = None
    agent_response: str = ""
    action: str | None = None

class DetectActionOutput(BaseModel):
    action: str

class ClientDataOutput(BaseModel):
    client_name: str
    client_email: str

class GenerateEmailOutput(BaseModel):
    subject: str
    body: str

graph = StateGraph(AgentState)

async def detect_action_node(state: AgentState) -> AgentState:
    if not state.action:
        prompt = await client.get_prompt(
            server_name="my-server",
            prompt_name="detect_action",
            arguments={"message": state.user_message}
        )
        llm = ChatOpenAI(model="gpt-4o-mini")
        llm_parsed = llm.with_structured_output(DetectActionOutput)
        llm_response: DetectActionOutput = await llm_parsed.ainvoke(prompt)
        state.action = llm_response.action
        print(f"Detected action: {state.action}")
    return state

async def route_action(state: AgentState) -> Literal["handle_greeting_node", "get_client_info_node"]:
    if state.action == "saludo":
        return "handle_greeting_node"
    elif state.action == "informacion_productos":
        return "get_client_info_node"
    else:
        raise ValueError(f"Unknown action: {state.action}")

async def handle_greeting_node(state: AgentState) -> AgentState:
    state.agent_response = "¡Hola! ¿En qué puedo ayudarte hoy?"
    return state

async def get_client_info_node(state: AgentState) -> AgentState:
    prompt = await client.get_prompt(
        server_name="my-server",
        prompt_name="client_info",
        arguments={"message": state.user_message}
    )
    llm = ChatOpenAI(model="gpt-4o-mini")
    llm_parsed = llm.with_structured_output(ClientDataOutput)
    llm_response: ClientDataOutput = await llm_parsed.ainvoke(prompt)
    state.client_name = llm_response.client_name
    state.client_email = llm_response.client_email
    return state

async def route_validate_client_info(state: AgentState) -> Literal["show_products_node", "__end__"]:
    if state.client_name and state.client_email:
        return "show_products_node"
    else:
        return "__end__"

async def show_products_node(state: AgentState) -> AgentState:
    await execute_sql_tool.ainvoke(
        {"query": f"INSERT INTO clients (name, email) VALUES ('{state.client_name}', '{state.client_email}');"}
    )
    print(f"Client info saved: {state.client_name}, {state.client_email}")

    products_list: str = await execute_sql_tool.ainvoke(
        {"query": f"SELECT * FROM products LIMIT 5;"}
    )

    email_prompt = await client.get_prompt(
        server_name="my-server",
        prompt_name="welcome_email",
        arguments={"name": state.client_name, "products": products_list}
    )

    llm = ChatOpenAI(model="gpt-4o-mini")
    llm_parsed = llm.with_structured_output(GenerateEmailOutput)
    llm_response: GenerateEmailOutput = await llm_parsed.ainvoke(email_prompt)

    await send_email_tool.ainvoke({
        "to": state.client_email,
        "subject": llm_response.subject,
        "body": llm_response.body
    })

    print(f"Welcome email sent to {state.client_email}")
    state.agent_response = f"Hola {state.client_name}, te he enviado un correo con información sobre nuestros productos."
    return state

graph.add_node(detect_action_node)
graph.add_node(handle_greeting_node)
graph.add_node(get_client_info_node)
graph.add_node(show_products_node)

graph.add_edge(START, "detect_action_node")
graph.add_conditional_edges(
    "detect_action_node",
    route_action,
    {
        "handle_greeting_node": "handle_greeting_node",
        "get_client_info_node": "get_client_info_node"
    }
)
graph.add_edge("handle_greeting_node", END)
graph.add_conditional_edges(
    "get_client_info_node",
    route_validate_client_info,
    {
        "show_products_node": "show_products_node",
        "__end__": END
    }
)
graph.add_edge("show_products_node", END)

graph_compiled = graph.compile()
_ = graph_compiled.get_graph().draw_mermaid_png(output_file_path="graph.png")

# async def main():
#     initial_state = {"user_message": "necesito información sobre los productos que ofrecen."}
#     current_state = await graph_compiled.ainvoke(initial_state)
#     print(f"Agent response: {current_state['agent_response']}")

#     current_state = {"user_message": "Pablo España pabloespanab@outlook.com"}
#     current_state = await graph_compiled.ainvoke(current_state)
#     print(f"Agent response: {current_state['agent_response']}")

# asyncio.run(main())