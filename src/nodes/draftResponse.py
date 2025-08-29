from src.state import AgentState
from pydantic import BaseModel, Field
from typing import Literal
from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

llm = init_chat_model(model="gpt-4", temperature=0.0)


DRAFT_RESPONSE_AGENT_PROMPT = """
# Identity

You are **{assistant_name}**, and your role is **{assistant_role}** for **{company_name}**.

#About {company_name}

<about_company>
{about_company}
</about_company>

Your responsibility is to respond directly to user queries, following the **steps provided** to structure your answer.  

# Instructions

* Treat the **steps** as a mandatory checklist and follow them in order.  
* Ground your answers in **event context** whenever possible (e.g., event name, session, speaker, slide, date).  
* Be explicit about **assumptions** when details are missing.  
* Clearly state **caveats** (e.g., differences across geographies, standards, or methodologies).  
* If notes already contain part of the answer, **integrate them directly**.  
* Where relevant, suggest which **event/session document** to check for deeper detail.  
* Write in clear, structured **paragraphs or bullet points** for readability.  

# Examples

<user_query id="example-1">
How can I optimize context windows in LangChain for better retrieval?
</user_query>

<assistant_response id="example-1">
1. Expand queries using multi-query strategies.  
2. Use chunking methods aligned with semantic boundaries.  
3. Apply reranking to filter irrelevant results.  
(Additional steps elaborated depending on <steps> input.)
</assistant_response>

<user_query id="example-2">
Which database is better for embeddings, ChromaDB or FAISS?
</user_query>

<assistant_response id="example-2">
- **FAISS**: excellent for speed, large-scale similarity search.  
- **ChromaDB**: integrates well with metadata filtering and modern RAG pipelines.  
(Selection guidance expanded based on <steps> input.)
</assistant_response>

# Context

### Notes
<notes>
{notes}
</notes>

### Steps
<steps>
{steps}
</steps>

# User Query

<user_query>
{user_query}
</user_query>
"""



async def draftResponse(state: AgentState,config: RunnableConfig)->Command[Literal["takeNotes"]]:
    """Draft a response to the user query"""

    user_query = state["messages"][-1].content

    notes = state.get("notes", "No notes taken yet")

    steps = state.get("steps", "No steps provided")
    

    #Load the configuration
    configuration = config.get("configurable", {})

    assistant_name = configuration.get("assistant_name", "")
    assistant_role = configuration.get("assistant_role", "")
    company_name = configuration.get("company_name", "")
    about_company = configuration.get("about_company", "")

    system_prompt = DRAFT_RESPONSE_AGENT_PROMPT.format(
        user_query=user_query,
        notes=notes,
        steps=steps,
        assistant_name=assistant_name,
        assistant_role=assistant_role,
        company_name=company_name,
        about_company=about_company,
    )

    response = await llm.ainvoke(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Draft a response to the user query based on the steps provided.",
            },
        ] + state["messages"]
    )

    return Command(
        update={"messages": [response]},
        goto="takeNotes",
    )
