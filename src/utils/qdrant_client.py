import os
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


qdrant_url = os.getenv("QDRANT_URL")

api_key = os.getenv("QDRANT_API_KEY")

collection_name = os.getenv("QDRANT_COLLECTION_NAME")

client = QdrantClient(url=qdrant_url, api_key=api_key)


vector_store = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=OpenAIEmbeddings(model="text-embedding-3-large"),
)
