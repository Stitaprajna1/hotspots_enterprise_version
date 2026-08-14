from pydantic import BaseModel

class TopKPlotsRecommedations(BaseModel):
    user_embedding: list[list[float]]
    user_metadata: list[list[float]]
    item_embedding: list[list[float]]
    item_metadata: list[list[float]]
    k: int