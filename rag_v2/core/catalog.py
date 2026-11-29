"""
Catálogo e introspecção estrutural da base de conhecimento (RAG v2).

Permite que a aplicação inspecione todos os documentos, manuais, guias e
diretórios indexados no Qdrant (com fallback para chunks.json e sistema de
arquivos local) para responder com precisão a perguntas sobre sua própria
estrutura e inventário.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

from qdrant_client import QdrantClient

from .config import DATA_ROOT, PROJECT_ROOT, QDRANT_COLLECTION, QDRANT_URL

_CATALOG_CACHE_TTL_SECONDS = 60.0
_catalog_cache: Optional[Dict] = None
_catalog_cache_time: float = 0.0

_qdrant_client: Optional[QdrantClient] = None

_SUPPORTED_LOCAL_EXTENSIONS = {".pdf", ".md", ".txt", ".docx", ".doc", ".json", ".jsonl"}


def _get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(url=QDRANT_URL)
    return _qdrant_client


def classify_document(doc_name: str) -> str:
    """Classifica um documento indexado pelo nome/extensão."""
    lower = (doc_name or "").lower()
    if lower.startswith("tshoot_kb"):
        return "Base TSHOOT_KB"
    if lower.endswith(".pdf"):
        return "Manual / PDF"
    if lower.endswith((".md", ".txt")):
        return "Guia TSHOOT (.md/.txt)"
    if lower.endswith((".docx", ".doc")):
        return "Documento Word"
    return "Outro Documento"


def is_catalog_or_structure_query(query: str) -> bool:
    """
    Identifica se a pergunta do usuário pede inventário, listagem, contagem
    ou informações sobre a estrutura da base de conhecimento carregada.
    """
    if not query or not query.strip():
        return False

    q = query.strip().lower()

    # Padrões diretos sobre estrutura / inventário / base carregada
    structure_phrases = [
        r"\bestrutura\s+(da\s+base|d[ao]\s+aplica[çc][ãa]o|d[eo]\s+sistema|de\s+documentos|de\s+manuais|de\s+pastas|dos\s+arquivos)\b",
        r"\bbase\s+de\s+conhecimento\b",
        r"\bcat[áa]logo\b",
        r"\bo\s+que\s+(tem|existe|h[áa]|est[áa])\s+(carregado|indexado|dispon[íi]vel|na\s+base)\b",
        r"\bquais\s+(s[ãa]o\s+)?(os\s+|as\s+)?(manuais|documentos|arquivos|pdfs|guias|fontes|t[íi]tulos)\b",
        r"\btodos\s+os\s+(manuais|documentos|arquivos|pdfs|guias|t[íi]tulos)\b",
        r"\bquantos\s+(manuais|documentos|arquivos|pdfs|guias|chunks)\b",
        r"\b(listar|liste|lista|enumere|enumerar|mostre|mostrar|exiba|exibir|fale|diga)\b.*\b(manuais|documentos|arquivos|pdfs|guias|t[íi]tulos)\b",
        r"\b(manuais|documentos|arquivos|pdfs|guias)\b.*\b(carregados|indexados|dispon[íi]veis|na\s+base|armazenados)\b",
        r"\b(tem|existe|h[áa])\s+(algum|alguns)?\s*(manual|manuais|documento|documentos|pdf|pdfs|guia|guias)\b.*\b(carregad[oa]s?|indexad[oa]s?|dispon[íi]ve(l|is)|sobre)\b",
    ]

    return any(re.search(pattern, q) for pattern in structure_phrases)


def _scroll_qdrant_documents() -> Dict[str, Dict]:
    """
    Percorre todos os pontos da coleção no Qdrant via paginação (scroll)
    e agrega metadados por documento.
    """
    client = _get_qdrant_client()
    docs_map: Dict[str, Dict] = {}
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=1000,
            offset=offset,
            with_payload=["document", "page", "chunk"],
            with_vectors=False,
        )

        for record in records:
            payload = record.payload or {}
            doc_name = payload.get("document")
            if not doc_name:
                continue

            entry = docs_map.setdefault(
                doc_name,
                {
                    "name": doc_name,
                    "category": classify_document(doc_name),
                    "chunks": 0,
                    "_pages": set(),
                    "max_page": None,
                },
            )
            entry["chunks"] += 1

            page = payload.get("page")
            if isinstance(page, int):
                entry["_pages"].add(page)
                if entry["max_page"] is None or page > entry["max_page"]:
                    entry["max_page"] = page

        if next_offset is None:
            break
        offset = next_offset

    return docs_map


def _load_chunks_json_documents() -> Dict[str, Dict]:
    """Fallback para ler metadados de documentos a partir do chunks.json local."""
    chunks_path = os.path.join(DATA_ROOT, "database", "chunks.json")
    if not os.path.exists(chunks_path):
        return {}

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    docs_map: Dict[str, Dict] = {}
    for c in chunks:
        doc_name = c.get("document")
        if not doc_name:
            continue
        entry = docs_map.setdefault(
            doc_name,
            {
                "name": doc_name,
                "category": classify_document(doc_name),
                "chunks": 0,
                "_pages": set(),
                "max_page": None,
            },
        )
        entry["chunks"] += 1
        page = c.get("page")
        if isinstance(page, int):
            entry["_pages"].add(page)
            if entry["max_page"] is None or page > entry["max_page"]:
                entry["max_page"] = page

    return docs_map


def _scan_local_directories() -> List[Dict]:
    """Escaneia diretórios locais de documentos para mapear a estrutura de arquivos."""
    candidate_dirs = [
        Path(PROJECT_ROOT) / "data" / "documents",
        Path(DATA_ROOT) / "documents",
    ]
    visited: Set[str] = set()
    directories: List[Dict] = []

    for base_dir in candidate_dirs:
        if not base_dir.exists() or not base_dir.is_dir():
            continue
        resolved = str(base_dir.resolve())
        if resolved in visited:
            continue
        visited.add(resolved)

        files = []
        for fp in sorted(base_dir.rglob("*")):
            if not fp.is_file():
                continue
            if fp.suffix.lower() not in _SUPPORTED_LOCAL_EXTENSIONS:
                continue
            try:
                rel = str(fp.relative_to(base_dir)).replace("\\", "/")
                size_bytes = fp.stat().st_size
            except OSError:
                continue
            files.append(
                {
                    "name": fp.name,
                    "relative_path": rel,
                    "size_bytes": size_bytes,
                }
            )

        directories.append(
            {
                "path": str(base_dir).replace("\\", "/"),
                "files": files,
            }
        )

    return directories


def _finalize_docs_list(docs_map: Dict[str, Dict]) -> List[Dict]:
    result = []
    for entry in docs_map.values():
        pages = entry.pop("_pages", set())
        entry["pages_count"] = len(pages)
        result.append(entry)
    result.sort(key=lambda d: (d["category"], d["name"].lower()))
    return result


def get_corpus_catalog(force_refresh: bool = False) -> Dict:
    """
    Retorna o catálogo completo da base de conhecimento (documentos indexados,
    contagem de chunks/páginas, categorias e estrutura de diretórios locais).
    """
    global _catalog_cache, _catalog_cache_time

    now = time.monotonic()
    if (
        not force_refresh
        and _catalog_cache is not None
        and (now - _catalog_cache_time) < _CATALOG_CACHE_TTL_SECONDS
    ):
        return _catalog_cache

    source = "qdrant"
    docs_map: Dict[str, Dict] = {}

    try:
        docs_map = _scroll_qdrant_documents()
    except Exception:
        docs_map = {}

    if not docs_map:
        try:
            docs_map = _load_chunks_json_documents()
            if docs_map:
                source = "chunks.json"
        except Exception:
            docs_map = {}

    if not docs_map:
        source = "filesystem"

    documents = _finalize_docs_list(docs_map)
    categories: Dict[str, int] = {}
    total_chunks = 0
    for doc in documents:
        cat = doc["category"]
        categories[cat] = categories.get(cat, 0) + 1
        total_chunks += doc["chunks"]

    local_dirs = _scan_local_directories()

    catalog = {
        "collection": QDRANT_COLLECTION,
        "source": source,
        "total_documents": len(documents),
        "total_chunks": total_chunks,
        "categories": categories,
        "documents": documents,
        "local_directories": local_dirs,
    }

    _catalog_cache = catalog
    _catalog_cache_time = now
    return catalog


def get_all_document_names() -> Set[str]:
    """Retorna o conjunto de todos os nomes de documentos conhecidos na base."""
    catalog = get_corpus_catalog()
    return {doc["name"] for doc in catalog.get("documents", []) if doc.get("name")}


def format_catalog_as_context(catalog: Dict) -> str:
    """Formata o catálogo estrutural como texto legível para o contexto do LLM."""
    lines = [
        f"=== ESTRUTURA E CATÁLOGO DA BASE DE CONHECIMENTO ({catalog.get('collection', QDRANT_COLLECTION)}) ===",
        f"Fonte de inventário: {catalog.get('source', 'qdrant')}",
        f"Total de documentos/manuais indexados: {catalog.get('total_documents', 0)}",
        f"Total de chunks indexados: {catalog.get('total_chunks', 0)}",
    ]

    categories = catalog.get("categories") or {}
    if categories:
        lines.append("\nResumo por categoria:")
        for cat, count in sorted(categories.items()):
            lines.append(f"- {cat}: {count} documento(s)")

    documents = catalog.get("documents") or []
    if documents:
        lines.append("\nLista completa de títulos/documentos indexados:")
        for idx, doc in enumerate(documents, 1):
            meta_parts = [doc.get("category", "Documento"), f"{doc.get('chunks', 0)} chunks"]
            if doc.get("pages_count"):
                meta_parts.append(f"{doc['pages_count']} páginas")
            lines.append(f"{idx}. {doc['name']} ({', '.join(meta_parts)})")
    else:
        lines.append("\nNenhum documento indexado foi encontrado no banco vetorial.")

    local_dirs = catalog.get("local_directories") or []
    has_local_files = any(d.get("files") for d in local_dirs)
    if has_local_files:
        lines.append("\nArquivos encontrados nos diretórios locais:")
        for d in local_dirs:
            files = d.get("files") or []
            if not files:
                continue
            lines.append(f"- Diretório `{d['path']}` ({len(files)} arquivo(s)):")
            for f in files:
                size_kb = max(1, round(f["size_bytes"] / 1024))
                lines.append(f"  - {f['relative_path']} ({size_kb} KB)")

    return "\n".join(lines)
