import asyncio
from src.state import AgentState
from src.utils.qdrant_client import vector_store
from langgraph.types import Command
from typing import Literal


async def searchKnowledgeBase(state: AgentState) -> Command[Literal["retrievalGrader"]]:
    """Search the knowledge base for the user query"""

    user_query = state["messages"][-1].content

    # Use asyncio.to_thread to handle the blocking vector store operation
    retrieved_documents = await asyncio.to_thread(
        vector_store.similarity_search_with_score, user_query, k=5
    )

    return Command(
        update={"documents": retrieved_documents},
        goto="retrievalGrader",
    )
