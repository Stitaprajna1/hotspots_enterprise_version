from pydantic import BaseModel

class TopKPlotsRecommedations(BaseModel):
    user_embedding: list[float]
    user_metadata: list[float]
    item_embedding: list[float]
    item_metadata: list[float]
    k: int