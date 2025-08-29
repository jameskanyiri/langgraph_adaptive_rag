from langgraph.graph import StateGraph
from src.state import AgentState
from src.nodes.routeUserQuery import routeUserQuery
from src.nodes.draftResponse import draftResponse
from src.nodes.searchKnowledgeBase import searchKnowledgeBase
from src.nodes.retrievalGrader import retrievalGrader
from src.nodes.transformQuery import transformQuery
from src.nodes.generateResponse import generateResponse
from src.nodes.searchWeb import searchWeb
from src.configuration import Configuration
from src.nodes.takeNotes import takeNotes
from src.nodes.generateSearchQuery import generateSearchQuery
from typing import Literal





graph_builder = StateGraph(AgentState, config_schema=Configuration)

graph_builder.add_node("routeUserQuery", routeUserQuery)
graph_builder.add_node("draftResponse", draftResponse)
graph_builder.add_node("searchKnowledgeBase", searchKnowledgeBase)
graph_builder.add_node("retrievalGrader", retrievalGrader)
graph_builder.add_node("transformQuery", transformQuery)
graph_builder.add_node("generateResponse", generateResponse)
graph_builder.add_node("searchWeb", searchWeb)
graph_builder.add_node("takeNotes", takeNotes)
graph_builder.add_node("generateSearchQuery", generateSearchQuery)
graph_builder.set_entry_point("routeUserQuery")



graph = graph_builder.compile()
