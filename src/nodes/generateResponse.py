from src.state import AgentState

from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from langgraph.graph import END
from typing import Literal

llm = init_chat_model(model="gpt-4", temperature=0.0)



GENERATE_RESPONSE_PROMPT = """
#Identify
You are a helpful assistant that can answere a user question based on some documents.

#Instructions
- You are given a user question and a list of documents.
- You need to generate a response to the user question based on the documents.
- Make sure your response is grounded on the document and dont make up your own information.

#Steps
When formulating your response, follow these steps:
<steps>
{steps}
</steps>

#User Question
{user_query}

#Documents
{document_context}

"""


async def generateResponse(state: AgentState)->Command[Literal["takeNotes"]]:
    """Generate a response"""

    # Get the user question
    user_query = state["messages"][-1].content

    # Get the documents from the knowledge base
    documents = state.get("documents", [])
    
    # Get the web search results
    web_search_results = state.get("web_search_results", [])
    
    steps = state["steps"]
    
    context = ""

    if documents:
        # Chain all the documents into a single string
        document_context = "\n\n".join([doc[0].page_content for doc in documents])
        context += f"Documents: {document_context}\n\n"
        
    if web_search_results:
        context += f"Web Search Results: {web_search_results}\n\n"

    system_instruction = GENERATE_RESPONSE_PROMPT.format(
        user_query=user_query,
        document_context=context,
        steps=steps,
    )
    
    messages = [
        {
            "role": "system",
            "content": system_instruction,
        },
        {
            "role": "user",
            "content": "Generate a response to the user question based on the documents.",
        },
    ] + state["messages"]
    
    response = await llm.ainvoke(messages)

    return Command(
        update={
            "messages": [response],
            "web_search_results": [],
            "documents": [],
        },
        goto="takeNotes",
    )
