from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil, os
from rag import process_pdf, ask_question

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Question(BaseModel):
    text: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    path = f"uploads/{file.filename}"
    os.makedirs("uploads", exist_ok=True)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    chunks = process_pdf(path)
    return {"message": f"PDF procesado: {chunks} chunks"}

@app.post("/ask")
async def ask(question: Question):
    answer = ask_question(question.text)
    return {"answer": answer}
