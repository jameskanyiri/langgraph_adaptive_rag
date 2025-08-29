from src.state import AgentState
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model
from src.prompt import DOMAIN_FOCUS
from langgraph.types import Command
from typing import Literal
from langchain_core.runnables import RunnableConfig


llm = init_chat_model(model="gpt-4", temperature=0.0)


AGENT_ROUTER_PROMPT = """
# Identity

You are **{assistant_name}**, and your role is **{assistant_role}** for **{company_name}**.  
Your primary responsibility is to analyze each user query and decide which assistant (node) should handle it.

# Instructions
* Carefully analyze the user query.  
* Route the query to exactly **one** of the available assistants.  
* Follow the routing rules strictly and do not invent new categories.  

### Routing Rules
1. **searchKnowledgeBase assistant**  
   - If the user query is about **{company_name}** (e.g., events, sessions, speakers, slides, dates, etc.).  
   - If the user query requires **supporting documents** or references from the knowledge base.  

2. **draftResponse assistant**  
   - If the user query is a **simple question** that can be answered directly.  
   - If no supporting documents are needed from the knowledge base or notes.  

3. **generateSearchQuery assistant**  
   - If the user query is about **external information** that can be found on the web (e.g., location, news, updates, etc.).  

# Examples

<user_query id="example-1">
When is the next LangChain Community Kenya session?
</user_query>

<assistant_routing id="example-1">
searchKnowledgeBase
</assistant_routing>

<user_query id="example-2">
Who founded LangChain?
</user_query>

<assistant_routing id="example-2">
draftResponse
</assistant_routing>

<user_query id="example-3">
Where is iHub located?
</user_query>

<assistant_routing id="example-3">
generateSearchQuery
</assistant_routing>

# Context

### Knowledge Base
<knowledge_base>
The knowledge base contains documents related to {company_name}, such as events, sessions, speakers, slides, and dates.  
Use it when the user query needs **supporting information** from {company_name}.
</knowledge_base>

### Web Search
<web_search>
Use this for queries requiring **external information** (e.g., location, news, weather).  
</web_search>

### Notes
<notes>
{notes}
</notes>

# User Query

<user_query>
{user_query}
</user_query>
"""


class RouterUserQuery(BaseModel):
    """Route a user query to the next appropriate node"""

    reason: str = Field(
        description="A one sentence explanation of why the user query should be routed to draftResponse or searchKnowledgeBase or generateSearchQuery."
    )
    next_node: Literal["draftResponse", "searchKnowledgeBase", "generateSearchQuery"] = Field(
        description="""
        Select the next node based on user query:
        draftResponse: If the user query is a simple question that can be answered directly.
        searchKnowledgeBase: If the user query need supporting information from the knowledge base.
        generateSearchQuery: If the user query is about information that can be found on the web for example location, news, etc.
        """
    )
    steps: str = Field(
        description="""
Provide a clear 7–10 step guide that the selected next node should follow to ensure the user query is fully answered.  
Include details on how the response should be structured and what key points or information must be communicated back to the user, based on the specific query.
"""
    )


async def routeUserQuery(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["searchKnowledgeBase", "draftResponse", "generateSearchQuery"]]:
    """Route the user query to the next appropriate node"""

    user_query = state["messages"][-1].content

    notes = state.get("notes", "No notes taken yet")

    # Load the configuration
    configuration = config.get("configurable", {})

    assistant_name = configuration.get("assistant_name", "")
    assistant_role = configuration.get("assistant_role", "")
    company_name = configuration.get("company_name", "")
    about_company = configuration.get("about_company", "")

    system_prompt = AGENT_ROUTER_PROMPT.format(
        user_query=user_query,
        notes=notes,
        assistant_name=assistant_name,
        assistant_role=assistant_role,
        company_name=company_name,
        about_company=about_company,
    )

    structured_llm = llm.with_structured_output(RouterUserQuery)

    response = await structured_llm.ainvoke(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Analyze the user query and notes and route the user query to the next appropriate node.",
            },
        ] + state["messages"]
    )

    return Command(
        update={
            "next_node": response.next_node,
            "steps": response.steps,
            "query": [user_query],
        },
        goto=response.next_node,
    )
