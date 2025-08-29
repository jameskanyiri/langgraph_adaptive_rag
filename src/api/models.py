from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class DocumentURL(BaseModel):
    document_url: List[str]  # List of PDF URLs to process


class Success(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None


class Error(BaseModel):
    success: bool
    message: str
    error: str
