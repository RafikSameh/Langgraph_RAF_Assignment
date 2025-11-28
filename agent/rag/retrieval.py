"""RAG retrieval system using BM25."""
from pathlib import Path
from typing import List, Dict, Any
import re
from rank_bm25 import BM25Okapi


class Document:
    """Document chunk with metadata."""
    def __init__(self, content: str, source: str, chunk_id: str):
        self.content = content
        self.source = source
        self.chunk_id = chunk_id
        self.score = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "source": self.source,
            "chunk_id": self.chunk_id,
            "score": self.score
        }


class Retriever:
    """BM25-based document retriever."""
    
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = Path(docs_dir)
        self.documents: List[Document] = []
        self.bm25 = None
        self.tokenized_corpus = []
        self._load_documents()
        self._build_index()
    
    def _load_documents(self):
        """Load and chunk all markdown documents."""
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")
        
        for md_file in self.docs_dir.glob("*.md"):
            content = md_file.read_text(encoding="utf-8")
            source_name = md_file.stem
            
            # Split into chunks (by paragraph or section)
            chunks = self._chunk_document(content)
            
            for idx, chunk in enumerate(chunks):
                if chunk.strip():
                    doc = Document(
                        content=chunk.strip(),
                        source=source_name,
                        chunk_id=f"{source_name}::chunk{idx}"
                    )
                    self.documents.append(doc)
    
    def _chunk_document(self, text: str) -> List[str]:
        """Split document into chunks."""
        # Split by double newline (paragraphs) or headers
        chunks = re.split(r'\n\n+|\n(?=#+\s)', text)
        return [c.strip() for c in chunks if c.strip()]
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        # Lowercase and split on non-alphanumeric
        tokens = re.findall(r'\w+', text.lower())
        return tokens
    
    def _build_index(self):
        """Build BM25 index."""
        self.tokenized_corpus = [
            self._tokenize(doc.content) for doc in self.documents
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
    
    def search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        Search for relevant documents.
        query: Search query
        top_k: Number of results to return
        """
        if not self.documents:
            return []
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = sorted(
            range(len(scores)), 
            key=lambda i: scores[i], 
            reverse=True
        )[:top_k]
        
        # Create result documents with scores
        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            doc.score = float(scores[idx])
            results.append(doc)
        
        return results
    
    def get_all_sources(self) -> List[str]:
        """Get list of all source document names."""
        return list(set(doc.source for doc in self.documents))