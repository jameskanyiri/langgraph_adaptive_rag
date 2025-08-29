from pydantic import BaseModel, Field
from src.state import AgentState
from langchain.chat_models import init_chat_model
from langgraph.types import Command
from typing import Literal

llm = init_chat_model(model="gpt-4", temperature=0.0)

# Prompt
GRADER_AGENT_PROMPT = """
You are a grader assessing relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.
"""


# Structured Output
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


async def retrievalGrader(state: AgentState)->Command[Literal["generateResponse", "transformQuery"]]:
    """Grade the retrieval of documents"""

    documents = state["documents"]
    question = state["messages"][-1].content

    filtered_documents = []

    structured_llm = llm.with_structured_output(GradeDocuments)

    for document in documents:
        response = await structured_llm.ainvoke(
            [
                {"role": "system", "content": GRADER_AGENT_PROMPT},
                {
                    "role": "user",
                    "content": f"Retrieved document: \n\n {document} \n\n User question: {question}",
                },
            ] + state["messages"]
        )

        if response.binary_score == "yes":
            filtered_documents.append(document)
        else:
            continue
        
    if len(filtered_documents) == 0:
        return Command(update={"documents": filtered_documents}, goto="transformQuery")
    else:
        return Command(update={"documents": filtered_documents}, goto="generateResponse")
