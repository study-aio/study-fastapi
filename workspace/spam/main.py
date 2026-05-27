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


class SpamCheckRequest(BaseModel):
    message: str

class SpamCheckResponse(BaseModel):
    isSpam: bool

@app.post("/api/spam-check", response_model=SpamCheckResponse)
async def check_spam(request: SpamCheckRequest):
    """
        스팸 분류기
    """
    print(request, request.message, sep='\n')
    m_nb_pipe = joblib.load('spam_model.pkl')
    prediction = m_nb_pipe.predict([request.message])
    return {"isSpam": bool(prediction)}

@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}
