import os

from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():
    """
    Load the local embedding model.
    """

    model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
        encode_kwargs={"normalize_embeddings": True}
    )

    return model
