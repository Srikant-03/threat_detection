import os
import sys

# Ensure data module can be found
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from rag.embeddings import get_embeddings_model
from data.data_loader import HybridDataLoader

class RAGSystem:
    def __init__(self):
        self.persist_directory = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")
        self.embeddings = get_embeddings_model()
        self.vectorstore = None
        self._initialize_db()

    def _initialize_db(self):
        """Initializes ChromaDB and populates with mock research data if empty."""
        self.vectorstore = Chroma(
            collection_name="micro_doppler_knowledge",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        # Populate if empty
        if self.vectorstore._collection.count() == 0:
            loader = HybridDataLoader()
            texts = loader.get_research_texts()
            docs = [Document(page_content=t['text'], metadata={"id": t['id'], "type": "research_paper"}) for t in texts]
            self.vectorstore.add_documents(docs)
            print("Populated vector store with mock research data.")

    def retrieve_context(self, query, k=2):
        """Retrieves top k relevant documents based on the query."""
        results = self.vectorstore.similarity_search(query, k=k)
        return [res.page_content for res in results]

if __name__ == "__main__":
    rag = RAGSystem()
    print("Test retrieval:")
    context = rag.retrieve_context("drone rotor")
    print(context)
