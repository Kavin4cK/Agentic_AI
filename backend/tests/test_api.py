"""
AI Travel Concierge – Backend Tests
Tests for API endpoints, database operations, and core functionality.
"""

import asyncio
import os
import sys
import pytest
from fastapi.testclient import TestClient

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Set test environment variables before importing app
os.environ["GEMINI_API_KEY"] = "test-key-not-real"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./test_travel.db"
os.environ["CHROMA_PERSIST_DIR"] = "./test_chroma_data"

from main import app
from database import init_db


@pytest.fixture(scope="session", autouse=True)
def setup_database():
    """Initialize the database before tests and clean up after."""
    # Initialize DB tables
    asyncio.run(init_db())
    yield
    # Cleanup
    import shutil
    for path in ["./test_travel.db", "./test_chroma_data"]:
        if os.path.exists(path):
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
            except Exception:
                pass


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


# ─── Health Check Tests ───

class TestHealthCheck:
    def test_health_endpoint(self, client):
        """Test that the health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "AI Travel Concierge"

    def test_health_has_version(self, client):
        """Test version is included in health check."""
        response = client.get("/health")
        data = response.json()
        assert "version" in data


# ─── Metrics Tests ───

class TestMetrics:
    def test_metrics_endpoint(self, client):
        """Test that the metrics endpoint returns valid data."""
        response = client.get("/api/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "requests" in data
        assert "latency" in data
        assert "tool_calls" in data


# ─── API Documentation Tests ───

class TestDocs:
    def test_openapi_docs_available(self, client):
        """Test that OpenAPI docs are available."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_redoc_available(self, client):
        """Test that ReDoc is available."""
        response = client.get("/redoc")
        assert response.status_code == 200


# ─── Chat API Tests ───

class TestChatAPI:
    def test_create_conversation(self, client):
        """Test creating a new conversation."""
        response = client.post("/api/chat/new", json={"title": "Test Trip"})
        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert data["title"] == "Test Trip"

    def test_list_conversations(self, client):
        """Test listing conversations."""
        response = client.get("/api/chat/conversations")
        assert response.status_code == 200
        data = response.json()
        assert "conversations" in data
        assert isinstance(data["conversations"], list)

    def test_get_nonexistent_conversation(self, client):
        """Test getting a conversation that doesn't exist."""
        response = client.get("/api/chat/conversations/nonexistent-id")
        assert response.status_code == 404

    def test_delete_nonexistent_conversation(self, client):
        """Test deleting a conversation that doesn't exist."""
        response = client.delete("/api/chat/conversations/nonexistent-id")
        assert response.status_code == 404


# ─── Document API Tests ───

class TestDocumentAPI:
    def test_list_documents(self, client):
        """Test listing documents."""
        response = client.get("/api/documents/")
        assert response.status_code == 200
        data = response.json()
        assert "documents" in data
        assert "rag_stats" in data

    def test_upload_unsupported_file(self, client):
        """Test uploading an unsupported file type."""
        from io import BytesIO
        response = client.post(
            "/api/documents/upload",
            files={"file": ("test.exe", BytesIO(b"malicious"), "application/octet-stream")},
        )
        assert response.status_code == 400

    def test_upload_text_file(self, client):
        """Test uploading a valid text file."""
        from io import BytesIO
        content = "Paris is the capital of France. It is known for the Eiffel Tower. The Louvre Museum houses thousands of works of art. The Seine river flows through the city center."
        response = client.post(
            "/api/documents/upload",
            files={"file": ("travel_guide.txt", BytesIO(content.encode()), "text/plain")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "travel_guide.txt"
        assert data["chunk_count"] >= 1

    def test_upload_empty_file(self, client):
        """Test uploading an empty file."""
        from io import BytesIO
        response = client.post(
            "/api/documents/upload",
            files={"file": ("empty.txt", BytesIO(b""), "text/plain")},
        )
        assert response.status_code == 400
