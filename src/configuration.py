from pydantic import BaseModel, Field


class Configuration(BaseModel):
    """Configuration for the agent"""

    assistant_name: str = Field(
        default="LangChain Community Assistant",
        description="The name of the assistant",
    )
    assistant_role: str = Field(
        default="To help users with any question related to LangChain Community Kenya",
        description="The role of the assistant",
    )
    company_name: str = Field(
        default="LangChain Community Kenya",
        description="The name of the company",
    )
    about_company: str = Field(
        default=(
            "LangChain Community Kenya is a hub to learn, build, and share everything "
            "about LangChain and AI agents. We host weekly sessions, engage in hands-on "
            "projects, and create opportunities for networking with AI enthusiasts. "
            "Let’s build the future of AI together!"
        ),
        description="The description of the company",
    )
