from langgraph.graph import MessagesState
from typing import Literal, List, Annotated
import operator

class AgentState(MessagesState):
    """State for the agent"""
    notes: str
    next_node: Literal["draftUserResponse", "searchKnowledgeBase"]
    steps: str
    documents: List[str]
    query: Annotated[list[str], operator.add]
    search_query: str
    web_search_results: List[str]