import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
import config
import ingest
import query_logger
import rag


class FakeLLM:
    def __init__(self, reply="20 working days (Policy HR-01, Section 3).", rewritten="annual leave days"):
        self.reply = reply
        self.rewritten = rewritten
        self.calls = 0

    def invoke(self, prompt: str):
        self.calls += 1
        if "Standalone query:" in prompt:
            return SimpleNamespace(content=self.rewritten)
        return SimpleNamespace(content=self.reply)

    def stream(self, prompt: str):
        for piece in ["20 working ", "days."]:
            yield SimpleNamespace(content=piece)


class FakeDB:
    def __init__(self, scored_docs):
        self.scored_docs = scored_docs

    def similarity_search_with_relevance_scores(self, query: str, k: int):
        return self.scored_docs[:k]


class TestIngestAndSources(unittest.TestCase):
    def test_format_source_handles_paths_and_pdf_pages(self):
        self.assertEqual(
            rag.format_source({"source": r"data\01_annual_leave_policy.txt"}),
            "01_annual_leave_policy.txt",
        )
        self.assertEqual(
            rag.format_source({"source": "data/handbook.pdf", "page": 0}),
            "handbook.pdf (p. 1)",
        )
        self.assertEqual(
            rag.format_source({"source": "data/handbook.pdf", "page_number": 4}),
            "handbook.pdf (p. 4)",
        )

    def test_load_docs_normalizes_source_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample_path = os.path.join(tmp, "sample.txt")
            with open(sample_path, "w", encoding="utf-8") as handle:
                handle.write("Policy text")
            docs = ingest.load_docs(tmp)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["source"], "sample.txt")

    def test_load_docs_missing_dir_raises(self):
        with self.assertRaises(FileNotFoundError):
            ingest.load_docs("nonexistent_dir_xyz")


class TestRagPipeline(unittest.TestCase):
    def setUp(self):
        self.doc = SimpleNamespace(
            page_content="Full-time employees receive 20 working days.",
            metadata={"source": "01_annual_leave_policy.txt"},
        )

    def test_empty_question_refuses_without_calling_deps(self):
        out = rag.answer_with_details("   ", db=FakeDB([]), llm=FakeLLM())
        self.assertTrue(out["refused"])
        self.assertEqual(out["reply"], rag.FALLBACK_ANSWER)
        self.assertEqual(out["sources"], [])

    def test_low_relevance_refuses_without_calling_llm(self):
        llm = FakeLLM()
        out = rag.answer_with_details(
            "Do you sell cars?",
            db=FakeDB([(self.doc, 0.05)]),
            llm=llm,
        )
        self.assertTrue(out["refused"])
        self.assertEqual(out["sources"], [])
        self.assertEqual(llm.calls, 0)

    def test_followup_rewrites_and_returns_citations(self):
        llm = FakeLLM(rewritten="How many annual leave days after probation?")
        out = rag.answer_with_details(
            "And after probation?",
            history=[("Staff", "Tell me about annual leave"), ("Assistant", "Policy HR-01 applies.")],
            db=FakeDB([(self.doc, 0.85)]),
            llm=llm,
        )
        self.assertFalse(out["refused"])
        self.assertEqual(out["sources"], ["01_annual_leave_policy.txt"])
        self.assertEqual(out["rewritten_query"], "How many annual leave days after probation?")
        self.assertEqual(llm.calls, 2)

    def test_stream_reply_yields_fallback_when_ungrounded(self):
        prepared = rag.prepare_answer("Unknown?", db=FakeDB([(self.doc, 0.01)]), llm=FakeLLM())
        text = "".join(rag.stream_reply(prepared, llm=FakeLLM()))
        self.assertEqual(text, rag.FALLBACK_ANSWER)

    def test_stream_reply_yields_tokens_when_grounded(self):
        prepared = rag.prepare_answer("Annual leave?", db=FakeDB([(self.doc, 0.9)]), llm=FakeLLM())
        text = "".join(rag.stream_reply(prepared, llm=FakeLLM()))
        self.assertEqual(text, "20 working days.")


class TestQueryLogger(unittest.TestCase):
    def test_log_query_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logs", "q.jsonl")
            query_logger.log_query(
                channel="test",
                question="Hi?",
                rewritten_query="Hi?",
                sources=["01_annual_leave_policy.txt"],
                chunks=[{"score": 0.77}],
                refused=False,
                latency_ms=12.34,
                session_id="s1",
                log_path=path,
            )
            with open(path, "r", encoding="utf-8") as handle:
                row = json.loads(handle.readline())
            self.assertEqual(row["channel"], "test")
            self.assertEqual(row["top_score"], 0.77)
            self.assertEqual(row["latency_ms"], 12.3)


class TestApi(unittest.TestCase):
    def setUp(self):
        api.SESSIONS.clear()
        self.client = TestClient(api.app)

    def test_health_endpoint(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("db_ready", body)
        self.assertIn("api_key_required", body)

    def test_chat_rejects_blank_message(self):
        resp = self.client.post("/chat", json={"message": "   "})
        self.assertEqual(resp.status_code, 422)

    def test_chat_happy_path_and_session_delete(self):
        fake_result = {
            "reply": "20 working days.",
            "sources": ["01_annual_leave_policy.txt"],
            "rewritten_query": "Annual leave?",
            "chunks": [{"source": "01_annual_leave_policy.txt", "score": 0.9, "content": "..."}],
            "refused": False,
            "latency_ms": 42.0,
        }
        with patch.object(api, "answer_with_details", return_value=fake_result), patch.object(
            api, "log_query"
        ):
            resp = self.client.post("/chat", json={"session_id": "abc", "message": "Annual leave?"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["sources"], ["01_annual_leave_policy.txt"])

        del_resp = self.client.delete("/sessions/abc")
        self.assertEqual(del_resp.status_code, 200)
        self.assertTrue(del_resp.json()["cleared"])

    def test_api_key_enforced_when_configured(self):
        with patch.object(config, "API_KEY", "secret-123"):
            denied = self.client.delete("/sessions/nope")
            self.assertEqual(denied.status_code, 401)
            allowed = self.client.delete("/sessions/nope", headers={"X-API-Key": "secret-123"})
            self.assertEqual(allowed.status_code, 200)


if __name__ == "__main__":
    unittest.main()
