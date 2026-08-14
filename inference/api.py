from fastapi import APIRouter, HTTPException
from .get_top_plot_ranking import get_top_k_plot_recommendations
from .schema import TopKPlotsRecommedations

router = APIRouter()

@router.post("/top_k_plots")
async def get_top_k_plot_recommendations_for_user(request:TopKPlotsRecommedations): 
    user_embedding = request.user_embedding
    user_metadata = request.user_metadata
    item_embedding = request.item_embedding
    item_metadata = request.item_metadata
    k = request.k

    try:
        top_k_plots = get_top_k_plot_recommendations(user_embedding, user_metadata, item_embedding, item_metadata, k)
        response_lst = [{"plot_id":int(row[1]), "relevance_score": float(row[0])} for row in top_k_plots]
        response_body = {"status": 200,"top_k_plots": response_lst}
        return {"response": response_body}

    except Exception:
        raise HTTPException(status_code=500)
    