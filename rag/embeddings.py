from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embeddings_model():
    """Returns a fast, local HuggingFace embeddings model."""
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
