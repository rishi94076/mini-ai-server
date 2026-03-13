from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import torch
from mini_gpt2 import model, encode, decode

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat")
async def chat(request: Request):

    data = await request.json()

    message = data.get("message", "")

    context = torch.tensor([encode(message)], dtype=torch.long)

    generated = model.generate(context, 50)

    response = decode(generated[0].tolist())

    return {"response": response}