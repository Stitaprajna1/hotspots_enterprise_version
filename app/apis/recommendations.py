
from fastapi import APIRouter
from app.models.schema import LocationRequest
from app.services.recommendation import Recommendations

router = APIRouter(prefix="/recommend", tags=["recommendations"])
recommender = Recommendations()
@router.post("/")
def recommend(request: LocationRequest):
    
    return recommender.recommend(request)