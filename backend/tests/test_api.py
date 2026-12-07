"""
API endpoint tests for /api/query, /api/courses, /api/session/{id} and /.

Uses the test app from conftest.create_test_app (same routes and models as
backend/app.py) with a mock RAGSystem, so no ChromaDB, embeddings or Claude.
"""
import pytest

from conftest import SAMPLE_ANALYTICS, SAMPLE_SOURCES

pytestmark = pytest.mark.api


class TestQueryEndpoint:
    def test_returns_answer_sources_and_session(self, client, mock_rag_system):
        resp = client.post("/api/query", json={"query": "What is a unit test?"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == "Unit tests check one small piece of code."
        assert body["sources"] == SAMPLE_SOURCES
        assert body["session_id"]
        mock_rag_system.query.assert_called_once_with("What is a unit test?", body["session_id"])

    def test_creates_new_session_when_none_given(self, client, mock_rag_system):
        first = client.post("/api/query", json={"query": "q1"}).json()["session_id"]
        second = client.post("/api/query", json={"query": "q2"}).json()["session_id"]

        assert first != second
        assert mock_rag_system.session_manager.session_counter == 2

    def test_reuses_given_session_id(self, client, mock_rag_system):
        resp = client.post("/api/query", json={"query": "follow-up", "session_id": "session_42"})

        assert resp.status_code == 200
        assert resp.json()["session_id"] == "session_42"
        mock_rag_system.query.assert_called_once_with("follow-up", "session_42")

    def test_source_url_is_optional(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("ok", [{"text": "No link source"}])

        resp = client.post("/api/query", json={"query": "q"})

        assert resp.status_code == 200
        assert resp.json()["sources"] == [{"text": "No link source", "url": None}]

    def test_empty_sources(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("General answer, no search needed.", [])

        resp = client.post("/api/query", json={"query": "hello"})

        assert resp.status_code == 200
        assert resp.json()["sources"] == []

    @pytest.mark.parametrize(
        "payload",
        [{}, {"session_id": "s1"}, {"query": None}, {"query": ["not", "a", "string"]}],
    )
    def test_invalid_request_is_rejected(self, client, mock_rag_system, payload):
        resp = client.post("/api/query", json=payload)

        assert resp.status_code == 422
        mock_rag_system.query.assert_not_called()

    def test_non_json_body_is_rejected(self, client):
        resp = client.post("/api/query", content="not json", headers={"Content-Type": "text/plain"})
        assert resp.status_code == 422

    def test_rag_error_becomes_500_with_detail(self, client, mock_rag_system):
        mock_rag_system.query.side_effect = RuntimeError("vector store unavailable")

        resp = client.post("/api/query", json={"query": "q"})

        assert resp.status_code == 500
        assert resp.json() == {"detail": "vector store unavailable"}

    def test_malformed_rag_result_becomes_500(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("answer", [{"url": "missing text field"}])

        resp = client.post("/api/query", json={"query": "q"})

        assert resp.status_code == 500

    def test_get_not_allowed(self, client):
        assert client.get("/api/query").status_code == 405


class TestCoursesEndpoint:
    def test_returns_course_stats(self, client, mock_rag_system):
        resp = client.get("/api/courses")

        assert resp.status_code == 200
        assert resp.json() == SAMPLE_ANALYTICS
        mock_rag_system.get_course_analytics.assert_called_once_with()

    def test_no_courses(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.return_value = {"total_courses": 0, "course_titles": []}

        resp = client.get("/api/courses")

        assert resp.status_code == 200
        assert resp.json() == {"total_courses": 0, "course_titles": []}

    def test_rag_error_becomes_500(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.side_effect = RuntimeError("chroma down")

        resp = client.get("/api/courses")

        assert resp.status_code == 500
        assert resp.json() == {"detail": "chroma down"}

    def test_missing_analytics_key_becomes_500(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.return_value = {"total_courses": 1}

        assert client.get("/api/courses").status_code == 500

    def test_post_not_allowed(self, client):
        assert client.post("/api/courses").status_code == 405


class TestSessionEndpoint:
    def test_delete_existing_session(self, client, mock_rag_system):
        session_id = client.post("/api/query", json={"query": "q"}).json()["session_id"]

        resp = client.delete(f"/api/session/{session_id}")

        assert resp.status_code == 200
        assert resp.json() == {"deleted": True}

    def test_delete_unknown_session(self, client):
        resp = client.delete("/api/session/does_not_exist")

        assert resp.status_code == 200
        assert resp.json() == {"deleted": False}


class TestRootAndMisc:
    def test_root_serves_html(self, client):
        resp = client.get("/")

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        assert "<html" in resp.text

    def test_unknown_api_route_is_404(self, client):
        assert client.get("/api/does-not-exist").status_code == 404

    def test_cors_preflight_allows_any_origin(self, client):
        resp = client.options(
            "/api/query",
            headers={"Origin": "http://example.com", "Access-Control-Request-Method": "POST"},
        )

        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] in ("*", "http://example.com")

    def test_openapi_lists_api_routes(self, client):
        paths = client.get("/openapi.json").json()["paths"]
        assert {"/api/query", "/api/courses", "/api/session/{session_id}"} <= set(paths)
