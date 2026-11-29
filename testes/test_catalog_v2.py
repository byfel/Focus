"""
Testes unitários para o módulo de catálogo estrutural (rag_v2/core/catalog.py)
e roteamento de perguntas de inventário/estrutura no RAGPipeline.
"""

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Stub de dependências externas caso o ambiente local não tenha o venv de produção
for mod_name in ("qdrant_client", "requests", "numpy"):
    if mod_name not in sys.modules:
        stub = types.ModuleType(mod_name)
        if mod_name == "qdrant_client":
            stub.QdrantClient = MagicMock
        elif mod_name == "numpy":
            stub.ndarray = list
        sys.modules[mod_name] = stub

RAG_V2_ROOT = Path(__file__).resolve().parent.parent / "rag_v2"
if str(RAG_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(RAG_V2_ROOT))

from core import catalog, self_structure
from core.pipeline import RAGPipeline


class TestCatalogQueryDetection(unittest.TestCase):
    def test_detects_screenshot_question_and_variations(self):
        positives = [
            "você consegue listar aqui , todos os manuais que temos carregados, falo o titulo deles ?",
            "Quais manuais temos carregados na base?",
            "Liste todos os documentos indexados",
            "Quantos manuais existem no sistema?",
            "Qual a estrutura da base de conhecimento?",
            "O que tem disponível na base?",
            "Tem algum manual de Linux carregado?",
            "Mostre os títulos dos PDFs carregados",
        ]
        for q in positives:
            with self.subTest(query=q):
                self.assertTrue(catalog.is_catalog_or_structure_query(q))

    def test_ignores_regular_technical_questions(self):
        negatives = [
            "Como configurar o PCoIP no Rocky Linux?",
            "Qual a porta padrão do Dante?",
            "Erro Sapphire OFX missing no Autodesk Flame",
            "Crie um script bash para verificar logs do Kaspersky",
            "",
            "   ",
        ]
        for q in negatives:
            with self.subTest(query=q):
                self.assertFalse(catalog.is_catalog_or_structure_query(q))


class TestCatalogAggregation(unittest.TestCase):
    def setUp(self):
        catalog._catalog_cache = None
        catalog._catalog_cache_time = 0.0

    def test_paginated_qdrant_scroll_and_formatting(self):
        page1 = [
            SimpleNamespace(payload={"document": "Mac.pdf", "page": 1, "chunk": 1}),
            SimpleNamespace(payload={"document": "Mac.pdf", "page": 2, "chunk": 2}),
            SimpleNamespace(payload={"document": "TSHOOT-Flame.md", "page": 1, "chunk": 1}),
        ]
        page2 = [
            SimpleNamespace(payload={"document": "Linux-a-biblia-pt-br.pdf", "page": 10, "chunk": 1}),
            SimpleNamespace(payload={"document": "TSHOOT_KB_01", "page": None, "chunk": 1}),
        ]

        mock_client = MagicMock()
        mock_client.scroll.side_effect = [
            (page1, "cursor-1"),
            (page2, None),
        ]

        with patch.object(catalog, "_get_qdrant_client", return_value=mock_client):
            result = catalog.get_corpus_catalog(force_refresh=True)

        self.assertEqual(result["source"], "qdrant")
        self.assertEqual(result["total_documents"], 4)
        self.assertEqual(result["total_chunks"], 5)
        self.assertEqual(mock_client.scroll.call_count, 2)

        names = [d["name"] for d in result["documents"]]
        self.assertEqual(
            sorted(names),
            ["Linux-a-biblia-pt-br.pdf", "Mac.pdf", "TSHOOT-Flame.md", "TSHOOT_KB_01"],
        )

        formatted = catalog.format_catalog_as_context(result)
        for name in names:
            self.assertIn(name, formatted)
        self.assertIn("Total de documentos/manuais indexados: 4", formatted)


class TestPipelineCatalogRouting(unittest.TestCase):
    def test_pipeline_routes_catalog_question_without_vector_retrieve(self):
        fake_catalog = {
            "collection": "rag_documents_v2",
            "source": "qdrant",
            "total_documents": 2,
            "total_chunks": 12,
            "categories": {"Manual / PDF": 2},
            "documents": [
                {"name": "Mac.pdf", "category": "Manual / PDF", "chunks": 5, "pages_count": 3, "max_page": 3},
                {"name": "Linux.pdf", "category": "Manual / PDF", "chunks": 7, "pages_count": 5, "max_page": 5},
            ],
            "local_directories": [],
        }

        pipeline = RAGPipeline(model="focus-media-solver")
        with (
            patch("core.pipeline.get_corpus_catalog", return_value=fake_catalog) as mock_cat,
            patch("core.pipeline.retrieve") as mock_retrieve,
            patch("core.pipeline.generate_answer", return_value="Lista: Mac.pdf, Linux.pdf") as mock_gen,
        ):
            res = pipeline.query("você consegue listar todos os manuais que temos carregados?")

        mock_cat.assert_called_once()
        mock_retrieve.assert_not_called()
        mock_gen.assert_called_once()
        _, kwargs = mock_gen.call_args
        self.assertIn("Mac.pdf", kwargs["catalog_context"])
        self.assertIn("Linux.pdf", kwargs["catalog_context"])
        self.assertEqual(res["contexts_used"], 2)
        self.assertEqual(res["answer"], "Lista: Mac.pdf, Linux.pdf")

    def test_pipeline_routes_technical_question_to_retrieve(self):
        fake_results = [
            {"score": 0.88, "chunk": {"document": "Mac.pdf", "page": 1, "chunk": 1, "text": "Conteúdo"}}
        ]
        pipeline = RAGPipeline(model="focus-media-solver")
        with (
            patch("core.pipeline.retrieve", return_value=fake_results) as mock_retrieve,
            patch("core.pipeline.generate_answer", return_value="Resposta técnica") as mock_gen,
        ):
            res = pipeline.query("Como configurar rede no macOS?")

        mock_retrieve.assert_called_once()
        mock_gen.assert_called_once()
        self.assertEqual(res["answer"], "Resposta técnica")
        self.assertEqual(res["contexts_used"], 1)


class TestSelfStructureIntrospection(unittest.TestCase):
    def setUp(self):
        self_structure._structure_cache = None
        self_structure._structure_cache_time = 0.0

    def test_detects_self_structure_queries(self):
        positives = [
            "monte a sua estrutura",
            "qual é a sua própria estrutura?",
            "descreva a estrutura da aplicação",
            "como você funciona por dentro?",
            "mostre a árvore de diretórios do projeto",
            "quais são seus módulos e camadas?",
            "quais são as rotas da API?",
            "qual a arquitetura do FOCUS?",
        ]
        for q in positives:
            with self.subTest(query=q):
                self.assertTrue(self_structure.is_self_structure_query(q))

    def test_does_not_steal_manual_inventory_or_technical_queries(self):
        non_self = [
            "você consegue listar aqui , todos os manuais que temos carregados, falo o titulo deles ?",
            "quais manuais temos carregados?",
            "quantos PDFs estão indexados?",
            "Como configurar o PCoIP no Rocky Linux?",
            "Crie um script python para monitorar portas",
        ]
        for q in non_self:
            with self.subTest(query=q):
                self.assertFalse(self_structure.is_self_structure_query(q))

    def test_builds_live_application_structure_and_ascii_tree(self):
        fake_kb = {
            "collection": "rag_documents_v2",
            "source": "qdrant",
            "total_documents": 10,
            "total_chunks": 250,
            "categories": {"Manual / PDF": 10},
        }
        with patch.object(self_structure, "get_corpus_catalog", return_value=fake_kb):
            st = self_structure.get_application_structure(force_refresh=True)

        self.assertIn("rag_v2/", st["ascii_tree"])
        self.assertIn("self_structure.py", st["ascii_tree"])
        self.assertIn("catalog.py", st["ascii_tree"])
        self.assertIn("pipeline.py", st["ascii_tree"])
        self.assertIn("server.py", st["ascii_tree"])

        ctx = self_structure.format_structure_as_context(st, active_model="focus-media-solver")
        self.assertIn("ÁRVORE DE DIRETÓRIOS E ARQUIVOS", ctx)
        self.assertIn("GET /structure", ctx)
        self.assertIn("10 documentos/manuais", ctx)

    def test_pipeline_routes_self_structure_before_catalog_and_retrieve(self):
        fake_st = {
            "application": "FOCUS AI - RAG v2",
            "version": "2.0.0",
            "workspace_root": "/opt/ai",
            "project_root": "/opt/ai/rag_v2",
            "data_root": "/opt/ai/rag",
            "workspace_modules": [],
            "ascii_tree": "rag_v2/\n├── api/\n└── core/",
            "components": [{"path": "rag_v2/core", "type": "directory", "description": "Core"}],
            "architecture_layers": [],
            "runtime_config": {"default_llm_model": "focus-media-solver", "supported_models": ["focus-media-solver"]},
            "api_endpoints": [],
            "knowledge_base_summary": {"collection": "rag_documents_v2", "total_documents": 5, "total_chunks": 40, "source": "qdrant"},
        }
        pipeline = RAGPipeline(model="focus-media-solver")
        with (
            patch("core.pipeline.get_application_structure", return_value=fake_st) as mock_st,
            patch("core.pipeline.get_corpus_catalog") as mock_cat,
            patch("core.pipeline.retrieve") as mock_retrieve,
            patch("core.pipeline.generate_answer", return_value="## Estrutura do FOCUS AI") as mock_gen,
        ):
            res = pipeline.query("Monte a sua estrutura completa")

        mock_st.assert_called_once()
        mock_cat.assert_not_called()
        mock_retrieve.assert_not_called()
        mock_gen.assert_called_once()
        _, kwargs = mock_gen.call_args
        self.assertIn("rag_v2/", kwargs["structure_context"])
        self.assertEqual(res["answer"], "## Estrutura do FOCUS AI")
        self.assertEqual(res["sources"][0]["document"], "Arquitetura da Aplicação (FOCUS AI v2)")


if __name__ == "__main__":
    unittest.main()
