from fastapi import FastAPI
from app.apis.recommendations import router as recommendation_router

app = FastAPI(title="Recommendation Service",
    version="1.0.0")

app.include_router(recommendation_router)

@app.get("/")
def health_check():
    return {"status": "ok"}
