import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
    "http://localhost:10000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class FeelingCheckRequest(BaseModel):
    message: str

class FeelingCheckResponse(BaseModel):
    feeling: str

@app.post("/api/feeling-check", response_model=FeelingCheckResponse)
async def check_feeling(request: FeelingCheckRequest):
    """
        감정 분류기
    """
    print(request, request.message, sep='\n')
    m_nb_pipe = joblib.load('feeling_model.pkl')
    encoder_feeling = joblib.load('encoder_feeling.pkl')
    prediction = m_nb_pipe.predict([request.message])

    return {"feeling": str(encoder_feeling.classes_[prediction[0]])}

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}
