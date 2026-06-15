from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

CHROMA_PATH = "chroma_db"
MODEL = "llama3.2"

def process_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=MODEL)
    db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_PATH)
    db.persist()
    return len(chunks)

def ask_question(question: str) -> str:
    embeddings = OllamaEmbeddings(model=MODEL)
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    # Buscar chunks relevantes
    docs = db.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    # Construir prompt y enviar a Ollama
    llm = Ollama(model=MODEL)
    prompt = f"""Usa el siguiente contexto para responder la pregunta.
Si no encuentras la respuesta en el contexto, di que no lo sabes.

Contexto:
{context}

Pregunta: {question}

Respuesta:"""

    return llm.invoke(prompt)
