from src.state import AgentState
from langchain.chat_models import init_chat_model
from langgraph.types import Command
from typing import Literal
from langgraph.graph import END


llm = init_chat_model(model="gpt-4", temperature=0.0)


# Prompt
TAKE_NOTES_PROMPT = """
# Identity
You are a diligent assistant whose role is to maintain and progressively build comprehensive notes based on user queries and assistant responses over time.

# Instructions
- Review both the user query and the assistant's response carefully.
- IMPORTANT: Always preserve existing notes and add new information to them.
- When adding new information:
  * If it's related to existing content, integrate it naturally
  * If it's new information, add it as a new section
  * If it contradicts existing notes, update the existing notes with a note about the update
- Use clear section headers and bullet points for organization
- Include timestamps for when information was added or updated
- Maintain chronological order of information where relevant
- Keep the notes factual, neutral, and well organized

# Current Notes
{notes}

# User Query
{user_query}

# Response
{response}

# Output Format
Please structure the notes with:
1. Clear section headers
2. Bullet points for key information
3. Timestamps for new additions
4. Preserve all relevant existing information
"""


async def takeNotes(state: AgentState) -> Command[Literal[END]]:
    """Take notes and maintain a growing knowledge base"""

    # Get the current conversation context
    user_query = state["messages"][-2].content
    response = state["messages"][-1].content

    # Get existing notes, with empty default if none exist
    existing_notes = state.get("notes", "")

    # If no existing notes, initialize with a timestamp
    if not existing_notes:
        from datetime import datetime

        existing_notes = f"# LangChain Community Kenya Notes\nInitialized: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    # Format the prompt with current context
    system_prompt = TAKE_NOTES_PROMPT.format(
        notes=existing_notes,
        user_query=user_query,
        response=response,
    )

    # Generate updated notes
    response = await llm.ainvoke(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Please update the notes by incorporating new information while preserving existing knowledge. Ensure proper formatting and timestamps.",
            },
        ] + state["messages"]
    )

    # Update the state with accumulated notes
    return Command(
        update={"notes": response.content},
        goto=END,
    )
