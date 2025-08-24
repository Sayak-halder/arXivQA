import os 

class Config:
    EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
    RERANKER_MODEL="BAAI/bge-reranker-base"
    LLM_MODEL="Qwen/Qwen-1.5B-Chat"

    DEVICE="cuda"
    DTYPE="float16"
    CHECKPOINT_DIR="checkpoints"

    TOP_K=5
    MAX_DOCS=10000

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)