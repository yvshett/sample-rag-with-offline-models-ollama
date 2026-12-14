from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from readers import FILE_EXTRACTORS, SUPPORTED_EXTENSIONS

# 1. Configure Ollama models
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
Settings.llm = Ollama(model="qwen3.5:4b", request_timeout=300.0, thinking=False)

# 2. Load documents from the 'data' folder and build the vector index
documents = SimpleDirectoryReader(
    "data", required_exts=SUPPORTED_EXTENSIONS, file_extractor=FILE_EXTRACTORS
).load_data()
index = VectorStoreIndex.from_documents(documents)

# 3. Query your documents
query_engine = index.as_query_engine()
response = query_engine.query("Summarize the key points from my documents.")

print(response)
