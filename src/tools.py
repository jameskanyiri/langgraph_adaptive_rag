from langchain_core.tools import tool
import httpx
from pydantic import BaseModel, Field
import os
from urllib.parse import urlparse
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define the correct external URL that should always be used
CORRECT_KNOWLEDGE_BASE_URL = (
    "https://clean-cooking-rag-pipeline-production.up.railway.app/api/v1/query"
)


class KnowledgeBaseTool(BaseModel):
    """Tool to search the knowledge base"""

    query: str = Field(description="The query to search the knowledge base")


@tool
def search_knowledge_base(query: KnowledgeBaseTool) -> dict:
    """
    Search the knowledge base for information

    Args:
        query: The query to search the knowledge base

    Returns:
        A dictionary containing the search results
    """

    # Ensure the URL has a valid protocol
    kb_url = CORRECT_KNOWLEDGE_BASE_URL

    # Log the URL being used for debugging
    logger.info(f"Attempting to connect to Knowledge Base at: {kb_url}")

    payload = {"query": query.query, "k": 5}

    try:
        # Add headers that might be needed for external API calls
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "CleanCookingAgent/1.0",
        }

        response = httpx.post(kb_url, json=payload, headers=headers, timeout=30.0)
        response.raise_for_status()
        return response.json()

    except httpx.ConnectError as e:
        logger.error(f"Connection failed to {kb_url}: {e}")

        # Provide Docker-specific troubleshooting advice
        error_msg = f"""Connection refused to Knowledge Base at {kb_url}. 

            This error commonly occurs in Docker environments. Please check:

            1. **Environment Variable**: Ensure KNOWLEDGE_BASE_URL is set correctly in your .env file
            2. **Network Access**: Verify the container can reach external URLs (Railway.app)
            3. **DNS Resolution**: Check if the container can resolve the domain name
            4. **Firewall**: Ensure no firewall is blocking outbound HTTPS connections

            Current KNOWLEDGE_BASE_URL: {kb_url}
            Error details: {e}

            To test connectivity from inside the container, you can run:
            docker exec -it cleancooking_agent curl -v {kb_url}
            """
        raise ValueError(error_msg)

    except httpx.TimeoutException as e:
        logger.error(f"Request timeout to {kb_url}: {e}")
        raise ValueError(
            f"Request to Knowledge Base at {kb_url} timed out. Please check if the service is responding. Error: {e}"
        )

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error from {kb_url}: {e}")
        raise ValueError(f"Knowledge Base at {kb_url} returned an error: {e}")

    except Exception as e:
        logger.error(f"Unexpected error connecting to {kb_url}: {e}")
        raise ValueError(
            f"Unexpected error connecting to Knowledge Base at {kb_url}: {e}"
        )


tool_list = [search_knowledge_base]
