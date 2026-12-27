from collections import defaultdict
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag import answer

app = FastAPI(title="Kestrel Nova HR Policy RAG Bot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)
SESSIONS = defaultdict(list)

class ChatIn(BaseModel):
    session_id : str = "default"
    message : str

@app.post("/chat")
def chat(body : ChatIn):
    hist = SESSIONS[body.session_id]
    reply, sources = answer(body.message, hist)
    hist.append(("Staff", body.message))
    hist.append(("Assistant", reply))
    return {"reply":reply, "sources":sources}

@app.get("/")
def health():
    return {"status":"running"}
    
