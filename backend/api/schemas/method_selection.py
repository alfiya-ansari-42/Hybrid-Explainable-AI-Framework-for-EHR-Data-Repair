from pydantic import BaseModel
from typing import Dict, Any


class MethodSelectionResponse(BaseModel):
    column_name: str
    clinical_entity: str
    detected_taxonomy: str
    recommended_method: str
    confidence: float
    reasoning: str
    metadata: Dict[str, Any]