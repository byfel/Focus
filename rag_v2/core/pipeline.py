from typing import Dict, List, Optional
from .retriever import retrieve
from .generator import generate_answer
from .catalog import (
    format_catalog_as_context,
    get_corpus_catalog,
    is_catalog_or_structure_query,
)
from .self_structure import (
    format_structure_as_context,
    get_application_structure,
    is_self_structure_query,
)
from .config import DEFAULT_LLM_MODEL

class RAGPipeline:
    def __init__(self, model: str = DEFAULT_LLM_MODEL):
        self.model = model
        self._cache = {}
        self._stats = {"total_queries": 0, "cache_hits": 0}
    
    def query(self, question: str, top_k: int = None, threshold: float = None) -> Dict:
        cache_key = f"{question}_{top_k}_{threshold}"
        if cache_key in self._cache:
            self._stats["cache_hits"] += 1
            return self._cache[cache_key]
        
        self._stats["total_queries"] += 1

        if is_self_structure_query(question):
            structure = get_application_structure()
            structure_text = format_structure_as_context(structure, active_model=self.model)
            answer = generate_answer(
                question, [], self.model, structure_context=structure_text
            )
            sources = [
                {
                    "document": "Arquitetura da Aplicação (FOCUS AI v2)",
                    "page": 1,
                    "chunk": 0,
                    "score": 1.0,
                    "text": structure_text,
                }
            ]
            result = {
                "answer": answer,
                "sources": sources,
                "contexts_used": len(structure.get("components", [])),
                "model": self.model,
            }
            self._cache[cache_key] = result
            return result

        if is_catalog_or_structure_query(question):
            catalog = get_corpus_catalog()
            catalog_text = format_catalog_as_context(catalog)
            answer = generate_answer(question, [], self.model, catalog_context=catalog_text)
            sources = [
                {
                    "document": f"Catálogo da Base ({catalog['collection']})",
                    "page": 1,
                    "chunk": 0,
                    "score": 1.0,
                    "text": catalog_text,
                }
            ]
            result = {
                "answer": answer,
                "sources": sources,
                "contexts_used": catalog.get("total_documents", 0),
                "model": self.model,
            }
            self._cache[cache_key] = result
            return result
        
        results = retrieve(question, top_k=top_k, threshold=threshold)
        answer = generate_answer(question, results, self.model)
        
        sources = [
            {
                "document": r["chunk"]["document"],
                "page": r["chunk"]["page"],
                "chunk": r["chunk"].get("chunk"),
                "score": round(r["score"], 4),
                "text": r["chunk"].get("text", ""),
            }
            for r in results
        ]
        
        result = {
            "answer": answer,
            "sources": sources,
            "contexts_used": len(results),
            "model": self.model
        }
        
        self._cache[cache_key] = result
        return result

def ask(question: str, model: str = DEFAULT_LLM_MODEL) -> Dict:
    pipeline = RAGPipeline(model)
    return pipeline.query(question)
