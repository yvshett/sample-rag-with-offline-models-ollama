import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from werkzeug.utils import secure_filename

from readers import FILE_EXTRACTORS, SUPPORTED_EXTENSIONS, is_supported

UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
Settings.llm = Ollama(model="qwen3.5:4b", request_timeout=300.0, thinking=False)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

state = {"chat_engine": None}
lock = threading.Lock()


def uploaded_files():
    return sorted(p.name for p in UPLOAD_DIR.iterdir() if p.is_file() and is_supported(p.name))


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/files")
def list_files():
    return jsonify(files=uploaded_files(), vectorized=state["chat_engine"] is not None)


@app.post("/upload")
def upload():
    files = request.files.getlist("files")
    saved, rejected = [], []
    for f in files:
        name = secure_filename(f.filename or "")
        if not name or not is_supported(name):
            rejected.append(f.filename)
            continue
        f.save(UPLOAD_DIR / name)
        saved.append(name)
    with lock:
        # New files make the existing index stale.
        state["chat_engine"] = None
    return jsonify(saved=saved, rejected=rejected, files=uploaded_files())


@app.post("/clear")
def clear():
    with lock:
        for p in UPLOAD_DIR.iterdir():
            if p.is_file():
                p.unlink()
        state["chat_engine"] = None
    return jsonify(files=[])


@app.post("/vectorize")
def vectorize():
    if not uploaded_files():
        return jsonify(error="Upload at least one supported file first."), 400
    documents = SimpleDirectoryReader(
        str(UPLOAD_DIR), required_exts=SUPPORTED_EXTENSIONS, file_extractor=FILE_EXTRACTORS
    ).load_data()
    if not documents:
        return jsonify(error="No readable text found (scanned/image-only files are not supported)."), 400
    vector_index = VectorStoreIndex.from_documents(documents)
    chat_engine = vector_index.as_chat_engine(
        chat_mode="condense_plus_context",
        memory=ChatMemoryBuffer.from_defaults(token_limit=3000),
        similarity_top_k=4,
        system_prompt=(
            "You are a helpful assistant. Answer using only the provided context from the user's documents. "
            "If the answer is not in the context, say you don't know."
        ),
    )
    with lock:
        state["chat_engine"] = chat_engine
    files = len({d.metadata.get("file_name") for d in documents})
    return jsonify(message="Vectorization Complete", documents=files, sections=len(documents))


@app.post("/chat")
def chat():
    query = (request.get_json(silent=True) or {}).get("query", "").strip()
    if not query:
        return jsonify(error="Query is empty."), 400
    chat_engine = state["chat_engine"]
    if chat_engine is None:
        return jsonify(error="Please vectorize your files first."), 400
    with lock:
        response = chat_engine.chat(query)
    sources = sorted({n.metadata.get("file_name", "unknown") for n in response.source_nodes})
    return jsonify(answer=str(response), sources=sources)


@app.post("/reset")
def reset():
    if state["chat_engine"] is not None:
        state["chat_engine"].reset()
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
