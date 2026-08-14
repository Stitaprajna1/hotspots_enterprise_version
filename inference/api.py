from fastapi import FastAPI
from .get_top_plot_ranking import get_top_k_plot_recommendations
from pydantic import BaseModel
import torch

app = FastAPI()

class TopKPlotsRecommedations(BaseModel):
    user_embedding: torch.tensor
    user_metadata: torch.tensor
    item_embedding: torch.tensor
    item_metadata: torch.tensor
    k: int

@app.post("/top_k_plots")
def get_top_k_plot_recommendations_for_user(request) -> TopKPlotsRecommedations: 
    user_embedding = request.user_embedding
    user_metadata = request.user_metadata
    item_embedding = request.item_embedding
    item_metadata = request.item_metadata
    k = request.k

    get_top_k_plot_recommendations(user_embedding, user_metadata, item_embedding, item_metadata, k)
    pass