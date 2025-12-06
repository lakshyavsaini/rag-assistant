from typing import List
from sentence_transformers import SentenceTransformer

# Small, fast model. Output dim = 384.
_model = SentenceTransformer("all-MiniLM-L6-v2")


def get_embedding(text: str) -> List[float]:
    text = text.strip()
    if not text:
        return []

    # SentenceTransformers returns a numpy array, convert to list
    emb = _model.encode(text)
    return emb.tolist()
