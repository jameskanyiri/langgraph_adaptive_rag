from src.state import AgentState
from langgraph.types import Command
from typing import Literal
from langchain.chat_models import init_chat_model

llm = init_chat_model(model="gpt-4", temperature=0.0)


# Prompt
GENERATE_SEARCH_QUERY_PROMPT = """
#Identity
You are a helpful assistant that can generate a search query based on the user query.

#Instructions
- You are given a user query.
- You need to generate a search query based on the user query.
- The search query should be a question optimized for web search.
- The search query should be a single question.

Use the user query to generate a search query.

#User Query
{user_query}

#Output Format
- The search query should be in the same language as the user query.
- The search query should be a single question.
- It should maintain the same intent as the user query.
"""


async def generateSearchQuery(
    state: AgentState,
) -> Command[Literal["searchWeb"]]:
    """Generate a search query"""

    user_query = state["messages"][-1].content
    
    system_prompt = GENERATE_SEARCH_QUERY_PROMPT.format(user_query=user_query)
    
    response = await llm.ainvoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Generate a search query"},
        ] + state["messages"]
    )

    return Command(
        update={"search_query": response.content}, goto="searchWeb"
    )
