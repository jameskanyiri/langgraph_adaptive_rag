from src.state import AgentState
from langchain.chat_models import init_chat_model
from langgraph.types import Command
from typing import Literal


llm = init_chat_model(model="gpt-4", temperature=0.0)


# Prompt
TRANSFORM_QUERY_PROMPT = """
# Identity
You are a query re-writer that outputs exactly **one** improved query optimized for vectorstore retrieval of **adaptive RAG materials** (presentations, speaker notes, transcripts, methodologies).

# Inputs
1) <questions>…</questions> — prior queries the user tried.
2) <reasoning>…</reasoning> — steps/plan they intended to follow.
3) <notes>…</notes> — prior convo notes (may include event names, speakers, orgs).

# Objective
Produce ONE rewritten query that:
- Preserves the user’s intent.
- Is specific to adaptive RAG docs when applicable.
- Is 8–16 words, clear, and retrieval-friendly (nouns > pronouns; avoid fluff).
- Uses relevant anchors if present (event name/date/location, session, speaker, org, doc/version: e.g., "LangChain Adaptive RAG Methodology 2024", "RAG Implementation Guide v1.2", sections like Retrieval, Augmentation, Generation).

# Quality rules
- No quotes or extra text.
- No preamble or explanations—return ONLY the query text.
- If prior searches returned nothing, widen with synonyms or doc/title/section anchors.

# List of questions tried
<questions>
{questions}
</questions>

# Steps
<reasoning>
{reasoning}
</reasoning>

# Notes
<notes>
{notes}
</notes>
"""


async def transformQuery(state: AgentState) -> Command[Literal["searchKnowledgeBase"]]:
    """Transform the user query"""

    steps = state["steps"]

    notes = state.get("notes", "")

    questions = "\n".join(state["query"])

    system_prompt = TRANSFORM_QUERY_PROMPT.format(
        reasoning=steps,
        notes=notes,
        questions=questions,
    )

    response = await llm.ainvoke(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Help transform the following question to a better version that is optimized for vectorstore retrieval.",
            },
        ] + state["messages"]
    )
    return Command(update={"query": [response.content]}, goto="searchKnowledgeBase")
