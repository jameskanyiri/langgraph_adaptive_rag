from langgraph.types import Command
from src.state import AgentState
from typing import Literal
from langgraph.graph import END
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

async def searchWeb(state: AgentState)->Command[Literal["generateResponse"]]:
    """Web search"""
    
    query = state["search_query"]
    
    tavily_search = TavilySearch(max_results=10)
    
    
    results = await tavily_search.ainvoke(query)
    
    
    
    return Command(
        update={
            "web_search_results": results,
        },
        goto="generateResponse",
    )