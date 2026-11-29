"""
Autoconsciência arquitetural e introspecção estrutural da aplicação FOCUS AI (RAG v2).

Inspeciona dinamicamente em tempo de execução a árvore real de diretórios/arquivos,
docstrings dos módulos Python, configurações ativas (modelos, Qdrant, SQLite, Ollama),
rotas da API FastAPI e resumo da base de conhecimento para responder perguntas sobre
a própria estrutura e funcionamento interno da aplicação.
"""

import ast
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from .catalog import get_corpus_catalog
from .config import (
    AUTH_MODE,
    CONVERSATIONS_DB_PATH,
    DATA_ROOT,
    DEFAULT_LLM_MODEL,
    EMBEDDING_MODEL,
    FINAL_CONTEXTS,
    MAX_CHUNKS_PER_DOCUMENT,
    OLLAMA_BASE_URL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
    QUERY_EXPANSION_ENABLED,
    SUPPORTED_MODELS,
    THRESHOLD,
    TOP_K,
    WEB_HOST,
    WEB_PORT,
)

_STRUCTURE_CACHE_TTL_SECONDS = 60.0
_structure_cache: Optional[Dict] = None
_structure_cache_time: float = 0.0

_IGNORED_DIRS = {
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "output",
    "merged_model",
}

_IGNORED_FILES = {
    ".DS_Store",
    "Thumbs.db",
    "database",
    "documents",
}

_IGNORED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".so", ".dll", ".gguf", ".safetensors", ".bin"}

# Descrições concisas para pastas e arquivos que não possuem docstring própria
_COMPONENT_DESCRIPTIONS: Dict[str, str] = {
    "api": "Camada HTTP/REST (FastAPI), autenticação de sessão e histórico de conversas",
    "api/server.py": "Servidor FastAPI principal, rotas web, endpoints /ask, /documents, /structure e conversas",
    "api/auth.py": "Autenticação de usuários e gerenciamento de sessões via cookie",
    "api/conversations.py": "Persistência de conversas e mensagens em banco SQLite",
    "api/middleware": "Middlewares HTTP da API",
    "api/routes": " Submódulos de rotas adicionais da API",
    "core": "Núcleo de inteligência RAG v2 (pipeline, busca híbrida, geração, catálogo e autoestrutura)",
    "core/config.py": "Configurações centralizadas de ambiente, modelos, Qdrant, Ollama, RAG e servidor",
    "core/pipeline.py": "Orquestrador RAGPipeline com roteamento inteligente (autoestrutura, catálogo e busca RAG)",
    "core/retriever.py": "Busca vetorial multi-query no Qdrant com RRF, taxonomia de entidades e score híbrido",
    "core/generator.py": "Construção de contexto e geração de respostas via Ollama (Solver, Técnico, Catálogo e Estrutura)",
    "core/embeddings.py": "Geração de embeddings assimétricos com nomic-embed-text via Ollama",
    "core/catalog.py": "Introspecção completa do inventário de documentos/manuais indexados no Qdrant e disco",
    "core/self_structure.py": "Autoconsciência arquitetural: mapeia árvore de código, módulos, rotas e stack em tempo real",
    "data": "Armazenamento local da v2 (banco SQLite de conversas e documentos locais)",
    "data/database": "Diretório de bancos locais e metadados",
    "data/documents": "Documentos técnicos locais (.pdf, .md, .txt) para indexação direta",
    "fine_tuning": "Pipeline de Fine-Tuning incremental (LoRA/SFT) e exportação do modelo focus-media-solver",
    "fine_tuning/train.py": "Treinamento incremental LoRA/SFT em GPU para especialização técnica",
    "fine_tuning/generate_dataset.py": "Geração automatizada de pares sintéticos de treinamento a partir dos manuais",
    "fine_tuning/export_to_ollama.py": "Merge de pesos LoRA com modelo base, geração de Modelfile e registro no Ollama",
    "fine_tuning/dataset": "Datasets JSONL estruturados de troubleshooting para fine-tuning",
    "scripts": "Scripts operacionais de ingestão, diagnóstico, benchmark e inicialização",
    "scripts/populate_v2.py": "Indexação completa no Qdrant v2 (PDF chunks, guias .md/.txt e casos TSHOOT)",
    "scripts/run_web.py": "Inicializador CLI do servidor web FastAPI/Uvicorn",
    "scripts/run_full_pipeline.py": "Execução ponta a ponta do pipeline de ingestão e atualização",
    "scripts/train_new_docs.py": "Automação para treinar incrementalmente novos documentos adicionados",
    "scripts/benchmark.py": "Avaliação de performance e qualidade de recuperação/geração",
    "scripts/benchmark_ft_vs_rag.py": "Benchmark comparativo entre modelo Fine-Tuned vs RAG puro",
    "web": "Frontend da interface web conversacional do FOCUS AI v2",
    "web/templates": "Templates HTML das páginas de Login e Chat principal",
    "web/templates/index.html": "Interface principal de chat, seletor de modelos e barra lateral de conversas",
    "web/templates/login.html": "Tela de autenticação de acesso ao sistema",
    "web/static": "Ativos estáticos do frontend (CSS e JavaScript)",
    "web/static/js/app.js": "Lógica cliente: envio de perguntas, renderização Markdown, fontes indexadas e histórico",
    "web/static/css/style.css": "Estilização visual moderna (tema escuro inspirado na identidade Globo/Focus)",
}

_API_ENDPOINTS: List[Dict[str, str]] = [
    {"method": "GET", "path": "/", "description": "Página principal do chat (ou redireciona para login)"},
    {"method": "GET", "path": "/login", "description": "Página HTML de login"},
    {"method": "POST", "path": "/login", "description": "Autentica credenciais e cria cookie de sessão"},
    {"method": "POST", "path": "/logout", "description": "Encerra a sessão ativa do usuário"},
    {"method": "GET", "path": "/me", "description": "Retorna o usuário autenticado na sessão atual"},
    {"method": "GET", "path": "/health", "description": "Status de saúde, versão, modelo de embedding e coleção Qdrant"},
    {"method": "GET", "path": "/models", "description": "Lista modelos LLM suportados e o modelo padrão"},
    {"method": "GET", "path": "/documents", "description": "Catálogo completo de manuais/documentos indexados na base"},
    {"method": "GET", "path": "/structure", "description": "Mapa estrutural e arquitetural completo da própria aplicação"},
    {"method": "POST", "path": "/ask", "description": "Processa pergunta no RAGPipeline (estrutura, catálogo ou RAG híbrido) e salva histórico"},
    {"method": "GET", "path": "/conversations", "description": "Lista conversas salvas do usuário no SQLite"},
    {"method": "POST", "path": "/conversation", "description": "Cria uma nova conversa"},
    {"method": "GET", "path": "/conversation/{id}", "description": "Recupera mensagens e fontes de uma conversa"},
    {"method": "PATCH", "path": "/conversation/{id}", "description": "Renomeia o título de uma conversa"},
    {"method": "DELETE", "path": "/conversation/{id}", "description": "Remove uma conversa do histórico"},
]


def is_self_structure_query(query: str) -> bool:
    """
    Detecta perguntas em que o usuário pede para a aplicação reconhecer, montar,
    explicar ou exibir sua própria estrutura interna, arquitetura, pastas, módulos,
    código, fluxo do pipeline ou rotas da API.
    """
    if not query or not query.strip():
        return False

    q = query.strip().lower()

    # Se mencionar explicitamente manuais/PDFs carregados sem pedir arquitetura do sistema,
    # deixa para o roteador de catálogo de documentos (catalog.py).
    mentions_only_manuals = bool(
        re.search(r"\b(manuais|pdfs)\b", q)
        and not re.search(
            r"\b(sua\s+estrutura|pr[óo]pria\s+estrutura|arquitetura|pastas|diret[óo]rios|m[óo]dulos|c[óo]digo|aplica[çc][ãa]o|projeto|endpoints|rotas|pipeline)\b",
            q,
        )
    )
    if mentions_only_manuals:
        return False

    self_structure_patterns = [
        # "monte a sua estrutura", "qual a sua estrutura", "sua própria estrutura", "estrutura dele/sua"
        r"\b(sua|pr[óo]pria)\s+(estrutura|arquitetura|organiza[çc][ãa]o|composi[çc][ãa]o)\b",
        r"\b(monte|montar|mostre|mostrar|exiba|exibir|descreva|descrever|explique|explicar|apresente|detalhe|mapeie|mapear|liste|listar)\b.*\b(estrutura|arquitetura|[áa]rvore\s+de\s+(diret[óo]rios|pastas|arquivos))\b",
        r"\bestrutura\s+(dele|dela|interna|completa|d[ao]\s+aplica[çc][ãa]o|d[eo]\s+sistema|d[eo]\s+projeto|d[eo]\s+focus|de\s+pastas|de\s+diret[óo]rios|de\s+c[óo]digo|de\s+m[óo]dulos|dos\s+arquivos)\b",
        r"\barquitetura\s+(dele|dela|interna|d[ao]\s+aplica[çc][ãa]o|d[eo]\s+sistema|d[eo]\s+projeto|d[eo]\s+focus|d[eo]\s+rag)\b",
        r"\b[áa]rvore\s+de\s+(diret[óo]rios|pastas|arquivos|c[óo]digo)\b",
        r"\bcomo\s+(voc[êe]|o\s+focus|a\s+aplica[çc][ãa]o|o\s+sistema)\s+(foi\s+(constru[íi]d[oa]|estruturad[oa]|arquitetad[oa])|[ée]\s+(estruturad[oa]|organizad[oa]|arquitetad[oa])|funciona\s+por\s+dentro)\b",
        r"\bquais\s+(s[ãa]o\s+)?(os\s+|as\s+)?(seus\s+|suas\s+)?(m[óo]dulos|pastas|diret[óo]rios|camadas|endpoints|rotas\s+da\s+api|arquivos\s+do\s+projeto|componentes\s+internos)\b",
    ]

    return any(re.search(pattern, q) for pattern in self_structure_patterns)


def _extract_python_summary(file_path: Path) -> Optional[str]:
    """Extrai a primeira linha útil da docstring de um módulo Python sem importá-lo."""
    try:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(source)
        doc = ast.get_docstring(tree)
        if not doc:
            return None
        for line in doc.splitlines():
            clean = line.strip()
            if clean:
                return clean.rstrip(".")
    except Exception:
        return None
    return None


def _describe_rel_path(rel_posix: str, full_path: Path) -> str:
    """Obtém a descrição funcional de uma pasta ou arquivo relativo ao rag_v2."""
    if rel_posix in _COMPONENT_DESCRIPTIONS:
        return _COMPONENT_DESCRIPTIONS[rel_posix].strip()
    if full_path.is_file() and full_path.suffix == ".py" and full_path.name != "__init__.py":
        doc_line = _extract_python_summary(full_path)
        if doc_line:
            return doc_line
    return ""


def _build_directory_tree(root_dir: Path, max_depth: int = 3, max_files_per_dir: int = 20) -> Dict:
    """
    Constrói a árvore ASCII real e a lista de módulos do diretório `rag_v2`
    a partir do sistema de arquivos em tempo de execução.
    """
    tree_lines: List[str] = [f"{root_dir.name}/"]
    modules_summary: List[Dict[str, str]] = []

    def _walk(current: Path, prefix: str, depth: int):
        if depth > max_depth:
            return
        try:
            entries = list(current.iterdir())
        except OSError:
            return

        filtered: List[Path] = []
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir() and entry.name in _IGNORED_DIRS:
                continue
            if entry.is_file():
                if entry.name in _IGNORED_FILES or entry.name == "__init__.py":
                    continue
                if entry.suffix.lower() in _IGNORED_SUFFIXES:
                    continue
            filtered.append(entry)

        # Diretórios primeiro, depois arquivos em ordem alfabética
        filtered.sort(key=lambda p: (0 if p.is_dir() else 1, p.name.lower()))

        truncated_count = 0
        if len(filtered) > max_files_per_dir:
            truncated_count = len(filtered) - max_files_per_dir
            filtered = filtered[:max_files_per_dir]

        total_items = len(filtered) + (1 if truncated_count > 0 else 0)

        for idx, entry in enumerate(filtered):
            is_last = idx == (total_items - 1)
            connector = "└── " if is_last else "├── "
            rel_posix = entry.relative_to(root_dir).as_posix()
            desc = _describe_rel_path(rel_posix, entry)

            display_name = f"{entry.name}/" if entry.is_dir() else entry.name
            comment = f"  # {desc}" if desc else ""
            tree_lines.append(f"{prefix}{connector}{display_name}{comment}")

            if desc:
                modules_summary.append(
                    {
                        "path": f"{root_dir.name}/{rel_posix}",
                        "type": "directory" if entry.is_dir() else "file",
                        "description": desc,
                    }
                )

            if entry.is_dir():
                extension_prefix = "    " if is_last else "│   "
                _walk(entry, prefix + extension_prefix, depth + 1)

        if truncated_count > 0:
            tree_lines.append(f"{prefix}└── ... (+{truncated_count} arquivos adicionais)")

    _walk(root_dir, "", 1)
    return {
        "ascii_tree": "\n".join(tree_lines),
        "components": modules_summary,
    }


def _inspect_workspace_siblings(v2_root: Path) -> List[Dict[str, str]]:
    """Identifica diretórios irmãos no workspace principal (ex: /opt/ai ou Focus-main)."""
    workspace_root = v2_root.parent
    known_siblings = {
        "rag": "Versão V1 legada e diretório compartilhado de dados brutos/PDFs (DATA_ROOT)",
        "rag_v2": "Aplicação principal ativa FOCUS AI v2 (FastAPI + Hybrid RAG + Fine-Tuning)",
        "qdrant": "Armazenamento/serviço local do banco vetorial Qdrant",
        "quiz": "Aplicação complementar de Quiz técnico integrado ao RAG",
        "testes": "Suíte de testes automatizados unitários e smoke tests",
    }
    siblings: List[Dict[str, str]] = []
    if not workspace_root.exists():
        return siblings

    try:
        for item in sorted(workspace_root.iterdir(), key=lambda p: p.name.lower()):
            if item.is_dir() and item.name in known_siblings:
                siblings.append(
                    {
                        "name": f"{item.name}/",
                        "description": known_siblings[item.name],
                    }
                )
    except OSError:
        pass
    return siblings


def get_application_structure(force_refresh: bool = False) -> Dict:
    """
    Coleta e retorna a estrutura completa da aplicação FOCUS AI v2 em tempo real.
    """
    global _structure_cache, _structure_cache_time

    now = time.monotonic()
    if (
        not force_refresh
        and _structure_cache is not None
        and (now - _structure_cache_time) < _STRUCTURE_CACHE_TTL_SECONDS
    ):
        return _structure_cache

    v2_root = Path(__file__).resolve().parent.parent
    workspace_root = v2_root.parent

    tree_data = _build_directory_tree(v2_root)
    siblings = _inspect_workspace_siblings(v2_root)

    try:
        kb_catalog = get_corpus_catalog(force_refresh=force_refresh)
        kb_summary = {
            "collection": kb_catalog.get("collection", QDRANT_COLLECTION),
            "source": kb_catalog.get("source", "qdrant"),
            "total_documents": kb_catalog.get("total_documents", 0),
            "total_chunks": kb_catalog.get("total_chunks", 0),
            "categories": kb_catalog.get("categories", {}),
        }
    except Exception:
        kb_summary = {
            "collection": QDRANT_COLLECTION,
            "source": "indisponível",
            "total_documents": 0,
            "total_chunks": 0,
            "categories": {},
        }

    structure = {
        "application": "FOCUS AI - RAG v2",
        "version": "2.0.0",
        "workspace_root": str(workspace_root).replace("\\", "/"),
        "project_root": str(v2_root).replace("\\", "/"),
        "data_root": str(DATA_ROOT).replace("\\", "/"),
        "workspace_modules": siblings,
        "ascii_tree": tree_data["ascii_tree"],
        "components": tree_data["components"],
        "architecture_layers": [
            {
                "layer": "1. Interface Web & API REST (web/ + api/)",
                "details": (
                    f"FastAPI servindo em {WEB_HOST}:{WEB_PORT} com autenticação de sessão ({AUTH_MODE}), "
                    "persistência de histórico de conversas em SQLite e frontend SPA em HTML/CSS/JS."
                ),
            },
            {
                "layer": "2. Orquestração & Roteamento Inteligente (core/pipeline.py)",
                "details": (
                    "RAGPipeline analisa a intenção da pergunta e roteia entre: "
                    "(a) Autoconsciência estrutural (self_structure.py), "
                    "(b) Catálogo completo de manuais indexados (catalog.py), ou "
                    "(c) Busca vetorial híbrida + geração técnica especializada."
                ),
            },
            {
                "layer": "3. Recuperação Vetorial Híbrida (core/retriever.py + core/embeddings.py)",
                "details": (
                    f"Embeddings assimétricos ({EMBEDDING_MODEL}, {QDRANT_VECTOR_SIZE}d), busca no Qdrant "
                    f"(coleção '{QDRANT_COLLECTION}'), fusão Multi-Query RRF, taxonomia dinâmica de entidades/SO, "
                    "boost para guias TSHOOT e controle de diversidade por documento."
                ),
            },
            {
                "layer": "4. Geração Especializada & Fine-Tuning (core/generator.py + fine_tuning/)",
                "details": (
                    f"Integração com Ollama ({OLLAMA_BASE_URL}), modelo padrão '{DEFAULT_LLM_MODEL}' "
                    "(treinado via LoRA/SFT incremental em fine_tuning/) e suporte a múltiplos LLMs "
                    "(Gemma 4, Qwen 3.6, Gemma 3)."
                ),
            },
        ],
        "runtime_config": {
            "web_host": WEB_HOST,
            "web_port": WEB_PORT,
            "auth_mode": AUTH_MODE,
            "ollama_url": OLLAMA_BASE_URL,
            "default_llm_model": DEFAULT_LLM_MODEL,
            "supported_models": SUPPORTED_MODELS,
            "embedding_model": EMBEDDING_MODEL,
            "vector_size": QDRANT_VECTOR_SIZE,
            "qdrant_url": QDRANT_URL,
            "qdrant_collection": QDRANT_COLLECTION,
            "conversations_db": str(CONVERSATIONS_DB_PATH).replace("\\", "/"),
            "rag_top_k": TOP_K,
            "rag_final_contexts": FINAL_CONTEXTS,
            "rag_max_chunks_per_doc": MAX_CHUNKS_PER_DOCUMENT,
            "rag_threshold": THRESHOLD,
            "query_expansion_enabled": QUERY_EXPANSION_ENABLED,
        },
        "api_endpoints": _API_ENDPOINTS,
        "knowledge_base_summary": kb_summary,
    }

    _structure_cache = structure
    _structure_cache_time = now
    return structure


def format_structure_as_context(structure: Dict, active_model: Optional[str] = None) -> str:
    """Formata o mapa arquitetural completo para consumo pelo LLM."""
    cfg = structure.get("runtime_config", {})
    kb = structure.get("knowledge_base_summary", {})
    current_model = active_model or cfg.get("default_llm_model", DEFAULT_LLM_MODEL)

    lines = [
        f"=== MAPA ARQUITETURAL E ESTRUTURA INTERNA DO {structure.get('application', 'FOCUS AI v2')} (v{structure.get('version', '2.0.0')}) ===",
        f"Diretório raiz do workspace: {structure.get('workspace_root')}",
        f"Diretório da aplicação ativa (v2): {structure.get('project_root')}",
        f"Diretório de dados compartilhados (DATA_ROOT): {structure.get('data_root')}",
        f"Modelo LLM ativo nesta conversa: {current_model}",
    ]

    siblings = structure.get("workspace_modules") or []
    if siblings:
        lines.append("\n--- ECOSSISTEMA NO WORKSPACE RAIZ ---")
        for s in siblings:
            lines.append(f"- {s['name']}: {s['description']}")

    lines.append("\n--- ÁRVORE DE DIRETÓRIOS E ARQUIVOS (INSPEÇÃO EM TEMPO REAL) ---")
    lines.append("```text")
    lines.append(structure.get("ascii_tree", "rag_v2/"))
    lines.append("```")

    layers = structure.get("architecture_layers") or []
    if layers:
        lines.append("\n--- CAMADAS DA ARQUITETURA E FLUXO DE FUNCIONAMENTO ---")
        for layer in layers:
            lines.append(f"- **{layer['layer']}**: {layer['details']}")

    lines.append("\n--- STACK E CONFIGURAÇÕES DE EXECUÇÃO ATIVAS ---")
    lines.append(f"- Servidor Web: FastAPI / Uvicorn em `{cfg.get('web_host')}:{cfg.get('web_port')}` (Autenticação: `{cfg.get('auth_mode')}`)")
    lines.append(f"- Banco de Conversas (Relacional): SQLite em `{cfg.get('conversations_db')}`")
    lines.append(f"- Banco Vetorial (RAG): Qdrant em `{cfg.get('qdrant_url')}` | Coleção: `{cfg.get('qdrant_collection')}` ({cfg.get('vector_size')} dimensões, Cosine)")
    lines.append(f"- Motor de Inferência e Embeddings: Ollama em `{cfg.get('ollama_url')}` | Embedding: `{cfg.get('embedding_model')}`")
    lines.append(f"- Modelo LLM Padrão: `{cfg.get('default_llm_model')}` | Modelos suportados: {', '.join(cfg.get('supported_models', []))}")
    lines.append(
        f"- Parâmetros RAG: TOP_K={cfg.get('rag_top_k')}, FINAL_CONTEXTS={cfg.get('rag_final_contexts')}, "
        f"MAX_CHUNKS_PER_DOC={cfg.get('rag_max_chunks_per_doc')}, THRESHOLD={cfg.get('rag_threshold')}, "
        f"Query Expansion={'Ativo' if cfg.get('query_expansion_enabled') else 'Inativo'}"
    )

    lines.append("\n--- ESTADO ATUAL DA BASE DE CONHECIMENTO ---")
    lines.append(
        f"- Total indexado em `{kb.get('collection')}`: {kb.get('total_documents', 0)} documentos/manuais "
        f"({kb.get('total_chunks', 0)} chunks, fonte: {kb.get('source')})"
    )
    if kb.get("categories"):
        cats_str = ", ".join(f"{k}: {v}" for k, v in sorted(kb["categories"].items()))
        lines.append(f"- Categorias indexadas: {cats_str}")

    endpoints = structure.get("api_endpoints") or []
    if endpoints:
        lines.append("\n--- ROTAS / ENDPOINTS DA API FASTAPI ---")
        for ep in endpoints:
            lines.append(f"- `{ep['method']} {ep['path']}`: {ep['description']}")

    return "\n".join(lines)
