
from fastapi import APIRouter
from app.models.schema import LocationRequest

router = APIRouter(prefix="/recommend", tags=["recommendations"])

@router.post("recommend/")
def recommend(request: LocationRequest):
    return get_recommendations(request)