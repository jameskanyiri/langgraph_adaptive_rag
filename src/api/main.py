import os
import re
import requests
from fastapi import FastAPI, HTTPException
from typing import Union
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from uuid import uuid4
import tempfile

from src.api.models import DocumentURL, Success, Error
from src.utils.qdrant_client import vector_store

app = FastAPI()


def get_google_drive_file_id(url: str) -> str:
    """Extract file ID from Google Drive URL."""
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",  # /file/d/ format
        r"id=([a-zA-Z0-9_-]+)",  # id= format
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Invalid Google Drive URL format")


def download_file(url: str) -> str:
    """Download file from URL and return path to temporary file."""
    if "drive.google.com" in url:
        file_id = get_google_drive_file_id(url)
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    else:
        download_url = url

    response = requests.get(download_url, stream=True)
    if response.status_code != 200:
        raise ValueError(f"Failed to download file: HTTP {response.status_code}")

    # Create a temporary file with .pdf extension
    temp_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    for chunk in response.iter_content(chunk_size=8192):
        if chunk:
            temp_file.write(chunk)
    temp_file.close()
    return temp_file.name


@app.post("/ingest", response_model=Union[Success, Error], status_code=200)
def ingest(document_url: DocumentURL):
    try:
        # Validate environment variables
        required_env_vars = [
            "QDRANT_URL",
            "QDRANT_API_KEY",
            "QDRANT_COLLECTION_NAME",
            "OPENAI_API_KEY",
        ]
        missing_vars = [var for var in required_env_vars if not os.getenv(var)]
        if missing_vars:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing_vars)}"
            )

        results = []
        for url in document_url.document_url:
            try:
                # Download and load PDF document
                print(f"Processing document: {url}")
                temp_file_path = download_file(url)
                try:
                    loader = PyPDFLoader(temp_file_path)
                    documents = loader.load()
                    print(f"Successfully loaded document with {len(documents)} pages")
                finally:
                    # Clean up temporary file
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)

                # Split the documents into chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000, chunk_overlap=200
                )
                chunks = text_splitter.split_documents(documents)
                print(f"Split document into {len(chunks)} chunks")

                # Generate UUIDs for each chunk
                uuids = [str(uuid4()) for _ in range(len(chunks))]

                # Store the chunks in Qdrant
                response_ids = vector_store.add_documents(documents=chunks, ids=uuids)
                print(f"Successfully stored {len(response_ids)} chunks in Qdrant")
                results.append({"document_url": url, "ids": response_ids})

            except Exception as doc_error:
                print(f"Error processing document {url}: {str(doc_error)}")
                raise ValueError(f"Failed to process document {url}: {str(doc_error)}")

        return Success(
            success=True,
            message="Data ingested successfully",
            data={"results": results},
        )

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        print(f"Unexpected error during ingestion: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
