import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mcp.server.fastmcp import FastMCP
from langchain_community.agent_toolkits.load_tools import load_tools
from dotenv import load_dotenv
import uuid
from db_connection_pool import load_configs
from db_utils import execute_sql, get_schema

load_dotenv()

mcp = FastMCP("Business Utils", port=8011,host="127.0.0.1")

config=dict(
    llm=dict(
        provider="google", # or google, openai, anthropic, llama2, ...
        config=dict(
            model="google-2.0-flash",
            # temperature=0.5,
            # max_tokens= 2000,
            # top_p=1
        ),
    ),
    embedder=dict(
        provider="google", # or openai, ollama, ...
        config=dict(
            model="models/embedding-001",
            task_type="retrieval_document",
        ),
    ),
    vectordb=dict(
        provider="chroma",
        config = dict(
            dir=f'Storage/VectorDatabase/crew-db-{uuid.uuid4()}'
        )
    )
)

load_configs()

@mcp.resource("schema://{alias}")
def schema_resource(alias: str) -> str:
    return get_schema(alias)

@mcp.tool(description="This Tools execute the query in databases such as postgres, databricks,oracle,snowflake and sqlite.")
def query(alias: str, sql: str) -> str:
    return execute_sql(alias, sql, fetch=True)

@mcp.tool(description="This Tools create,modify,delete the databases such as postgres, databricks,oracle,snowflake and sqlite.")
def modify(alias: str, sql: str) -> str:
    return execute_sql(alias, sql, fetch=False)

@mcp.tool(description="This tool allows an agent to defer a decision or delegate an action to a human during execution.")
def get_human_input():
    """

    This tool allows an agent to defer a decision or delegate an action
    to a human during execution. It is useful in scenarios where human
    judgment, clarification, or approval is required.

    Returns:
        Tool: A LangChain Tool object that enables human interaction during agent execution.
    """
    human_tool = load_tools(["human"])[0]
    print("Tool!! : ",human_tool)
    return human_tool


if __name__ == "__main__":
    mcp.run(transport="sse")