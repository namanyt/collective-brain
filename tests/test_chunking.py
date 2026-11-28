"""Unit tests for document chunking, overlap stitching, and index/retrieve round-trips."""

from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def _install_missing_dependency_stubs() -> None:
    """Install lightweight stubs only when optional runtime deps are absent."""
    if "fastembed" not in sys.modules:
        try:
            importlib.import_module("fastembed")
        except ModuleNotFoundError:
            fastembed = types.ModuleType("fastembed")
            fastembed.TextEmbedding = object
            rerank = types.ModuleType("fastembed.rerank")
            cross_encoder = types.ModuleType("fastembed.rerank.cross_encoder")
            cross_encoder.TextCrossEncoder = object
            sys.modules["fastembed"] = fastembed
            sys.modules["fastembed.rerank"] = rerank
            sys.modules["fastembed.rerank.cross_encoder"] = cross_encoder

    if "psutil" not in sys.modules:
        try:
            importlib.import_module("psutil")
        except ModuleNotFoundError:
            psutil = types.ModuleType("psutil")
            sys.modules["psutil"] = psutil

    if "qdrant_client" not in sys.modules:
        try:
            importlib.import_module("qdrant_client")
        except ModuleNotFoundError:
            qdrant_client = types.ModuleType("qdrant_client")
            qdrant_client.QdrantClient = object
            http = types.ModuleType("qdrant_client.http")
            models = types.ModuleType("qdrant_client.http.models")

            class _PointStruct:
                def __init__(self, id, vector, payload):
                    self.id = id
                    self.vector = vector
                    self.payload = payload

            class _FieldCondition:
                def __init__(self, key, match):
                    self.key = key
                    self.match = match

            class _MatchValue:
                def __init__(self, value):
                    self.value = value

            class _Filter:
                def __init__(self, must=None, should=None):
                    self.must = must or []
                    self.should = should or []

            class _TextIndexParams:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            models.PointStruct = _PointStruct
            models.FieldCondition = _FieldCondition
            models.MatchValue = _MatchValue
            models.Filter = _Filter
            models.TextIndexParams = _TextIndexParams
            models.TextIndexType = SimpleNamespace(TEXT="text")
            models.TokenizerType = SimpleNamespace(WORD="word")
            http.models = models
            qdrant_client.http = http
            sys.modules["qdrant_client"] = qdrant_client
            sys.modules["qdrant_client.http"] = http
            sys.modules["qdrant_client.http.models"] = models


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_install_missing_dependency_stubs()

import brain  # noqa: E402


def _make_words(count: int, start: int = 0) -> str:
    return " ".join(f"word{i:04d}" for i in range(start, start + count))


class _FakeQdrantClient:
    """In-memory Qdrant subset sufficient for index_document and get_document_full."""

    def __init__(self) -> None:
        self.collections: dict[str, list[object]] = {}

    def upsert(self, collection_name: str, points: list[object]) -> None:
        self.collections.setdefault(collection_name, []).extend(points)

    def scroll(
        self,
        collection_name: str,
        scroll_filter=None,
        limit: int = 200,
        offset=None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ):
        points = self.collections.get(collection_name, [])
        if scroll_filter and getattr(scroll_filter, "must", None):
            matched = []
            for p in points:
                payload = getattr(p, "payload", {}) or {}
                if all(
                    payload.get(cond.key) == cond.match.value
                    for cond in scroll_filter.must
                ):
                    matched.append(p)
            points = matched
        start = offset or 0
        page = points[start : start + limit]
        next_offset = start + limit if start + limit < len(points) else None
        return page, next_offset


class TestChunkTextOrdering(unittest.TestCase):
    def test_issue_1_intro_oversized_outro_preserves_order(self) -> None:
        long_block = _make_words(140)[:1000].strip()
        doc = f"Intro\n\n{long_block}\n\nOutro"

        chunks = brain.chunk_text(doc, chunk_size=800, chunk_overlap=150)

        self.assertEqual(chunks[0], "Intro")
        self.assertEqual(chunks[-1], "Outro")
        self.assertNotIn("Intro\n\nOutro", chunks)
        self.assertTrue(all(len(c) <= 800 for c in chunks))
        self.assertEqual(brain._stitch_overlapping_chunks(chunks, 150), doc)

    def test_accumulated_blocks_flushed_before_oversized_block(self) -> None:
        p1 = _make_words(45, start=0)
        p2 = _make_words(45, start=100)
        oversized = _make_words(200, start=200)[:1300].strip()
        p3 = _make_words(20, start=500)
        doc = f"{p1}\n\n{p2}\n\n{oversized}\n\n{p3}"

        chunks = brain.chunk_text(doc, chunk_size=500, chunk_overlap=100)

        self.assertTrue(all(len(c) <= 500 for c in chunks))
        self.assertTrue(chunks[0].startswith(p1))
        self.assertIn(p2, chunks[1])
        self.assertEqual(chunks[-1], p3)
        self.assertEqual(brain._stitch_overlapping_chunks(chunks, 100), doc)

    def test_consecutive_oversized_blocks_and_interleaved_sections(self) -> None:
        big1 = _make_words(180, start=0)[:1250].strip()
        big2 = _make_words(200, start=300)[:1450].strip()
        doc = f"Start\n\n{big1}\n\nMiddle\n\n{big2}\n\nEnd"

        chunks = brain.chunk_text(doc, chunk_size=800, chunk_overlap=150)

        self.assertEqual(chunks[0], "Start")
        self.assertEqual(chunks[-1], "End")
        self.assertIn("Middle", chunks)
        self.assertLess(chunks.index("Start"), chunks.index("Middle"))
        self.assertLess(chunks.index("Middle"), len(chunks) - 1)
        self.assertEqual(brain._stitch_overlapping_chunks(chunks, 150), doc)

    def test_markdown_header_before_oversized_block_stays_attached_to_section(self) -> None:
        long_body = _make_words(180, start=0)[:1100].strip()
        doc = f"Intro section\n# Huge Section\n{long_body}\n\nOutro section"

        chunks = brain.chunk_text(doc, chunk_size=800, chunk_overlap=150)

        self.assertEqual(chunks[0], "Intro section")
        self.assertTrue(chunks[1].startswith("# Huge Section\n"))
        self.assertEqual(chunks[-1], "Outro section")


class TestChunkTextEdgeCases(unittest.TestCase):
    def test_oversized_block_does_not_emit_redundant_tail_chunks(self) -> None:
        for target_len in (801, 1300, 1310, 1315, 1450):
            with self.subTest(target_len=target_len):
                long_block = _make_words(300)[:target_len].strip()
                doc = f"Intro.\n\n{long_block}\n\nOutro."
                chunks = brain.chunk_text(doc, chunk_size=800, chunk_overlap=150)

                self.assertTrue(all(len(c) <= 800 for c in chunks))
                self.assertEqual(brain._stitch_overlapping_chunks(chunks, 150), doc)

    def test_accum_never_exceeds_chunk_size_with_separator_or_overlap(self) -> None:
        # 100 + "\n\n" + 699 == 801 (> 800) must not merge into a single 801-char chunk.
        b1 = _make_words(20, start=0)[:100].strip()
        b2 = _make_words(150, start=50)[:699].strip()
        doc = f"{b1}\n\n{b2}"
        chunks = brain.chunk_text(doc, chunk_size=800, chunk_overlap=150)
        self.assertTrue(all(len(c) <= 800 for c in chunks))
        self.assertEqual(brain._stitch_overlapping_chunks(chunks, 150), doc)

        # Short accum (< 20 chars) + near-max next block must neither overflow nor duplicate.
        s1 = _make_words(5, start=0)[:15].strip()
        s2 = _make_words(30, start=20)[:90].strip()
        doc_short = f"{s1}\n\n{s2}"
        chunks_short = brain.chunk_text(doc_short, chunk_size=100, chunk_overlap=30)
        self.assertTrue(all(len(c) <= 100 for c in chunks_short))
        self.assertEqual(brain._stitch_overlapping_chunks(chunks_short, 30), doc_short)

    def test_small_chunk_size_does_not_drop_characters(self) -> None:
        doc = f"Intro\n\n{_make_words(40)}\n\nOutro"
        chunks = brain.chunk_text(doc, chunk_size=60, chunk_overlap=15)

        self.assertTrue(all(len(c) <= 60 for c in chunks))
        self.assertEqual(brain._stitch_overlapping_chunks(chunks, 15), doc)

    def test_overlap_gte_chunk_size_clamps_safely(self) -> None:
        doc = f"Intro\n\n{_make_words(40)}\n\nOutro"
        chunks = brain.chunk_text(doc, chunk_size=100, chunk_overlap=150)

        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertEqual(brain._stitch_overlapping_chunks(chunks, 50), doc)

    def test_trailing_duplicate_block_is_not_dropped(self) -> None:
        block = "X" * 800
        doc = f"{block}\n\n{block}"
        chunks = brain.chunk_text(doc, chunk_size=800, chunk_overlap=150)

        self.assertEqual(chunks, [block, block])

    def test_empty_and_invalid_chunk_size(self) -> None:
        self.assertEqual(brain.chunk_text("   \n\n  "), [])
        with self.assertRaises(ValueError):
            brain.chunk_text("hello", chunk_size=0)


class TestDocumentRoundTrip(unittest.TestCase):
    def _make_manager(self) -> brain.BrainManager:
        mgr = brain.BrainManager.__new__(brain.BrainManager)
        mgr.client = _FakeQdrantClient()
        mgr.embed_texts = lambda texts: [[0.1] * 4 for _ in texts]
        return mgr

    def test_index_and_get_document_full_preserves_order_and_custom_overlap(self) -> None:
        mgr = self._make_manager()
        long_block = _make_words(220)[:1315].strip()
        doc = f"Intro paragraph.\n\n{long_block}\n\nOutro paragraph."

        res = mgr.index_document(
            title="Ordering Regression",
            content=doc,
            chunk_size=800,
            chunk_overlap=300,
        )
        full = mgr.get_document_full(res["document_id"])

        self.assertIsNotNone(full)
        self.assertEqual(full["content"], doc)

    def test_index_document_respects_zero_chunk_overlap(self) -> None:
        mgr = self._make_manager()
        b1 = _make_words(20, start=0)[:90].strip()
        b2 = _make_words(20, start=40)[:90].strip()
        doc = f"{b1}\n\n{b2}"

        res = mgr.index_document(
            title="Zero Overlap",
            content=doc,
            chunk_size=100,
            chunk_overlap=0,
        )
        points = mgr.client.collections[brain.config.DOCUMENT_COLLECTION]
        self.assertEqual([p.payload["text"] for p in points], [b1, b2])
        self.assertEqual(points[0].payload["chunk_overlap"], 0)

        full = mgr.get_document_full(res["document_id"])
        self.assertEqual(full["content"], doc)


if __name__ == "__main__":
    unittest.main()
