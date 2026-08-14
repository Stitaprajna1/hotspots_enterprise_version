from fastapi import FastAPI
from inference.api import router as recommendation_router

app = FastAPI(title="Hotplots Service",
             version="1.0.0")

app.include_router(recommendation_router)

@app.get("/")
def health_check():
    return {"status": "ok"}
