from fastapi import FastAPI, Depends
from langchain_openai import ChatOpenAI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

from ai import *
import json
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

class StreamRequest(BaseModel):
    message: str

@app.post("/api/stream")
async def stream(req: StreamRequest, llm: ChatOpenAI = Depends(get_llm_nano)):
    def generate():
        for chunk in llm.stream(req.message):
            content = chunk.content.replace("\n", "[BR]")
            payload = json.dumps({"text": content}, ensure_ascii=False)
            # "data:내용\n\n": \n\n은 내용의 끝을 의미!
            yield f"data:{payload}\n\n"
    return StreamingResponse(generate(), media_type="text/event-stream")
@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}
