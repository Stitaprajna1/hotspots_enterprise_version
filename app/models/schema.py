from pydantic import BaseModel

def LocationRequest(BaseModel):
    lat: float
    long: float