"""Tests for the embedding module.

Uses mocks for Voyage AI API calls — no real API key needed for tests.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from ouroboros_memory.embedder import (
    EMBEDDING_DIM,
    PHASE_PREFIXES,
    VOYAGE_BATCH_SIZE,
    VOYAGE_MODEL,
    ApiKeyMissing,
    EmbeddingError,
    embed_query,
    embed_session_content,
    embed_texts,
    format_phase_content,
    get_voyage_client,
)


class TestApiKeyMissing:
    """Test graceful handling when VOYAGE_API_KEY is not set."""

    def test_raises_when_no_key(self):
        with patch.dict(os.environ, {}, clear=True):
            # Also remove VOYAGE_API_KEY if it happens to exist
            os.environ.pop("VOYAGE_API_KEY", None)
            with pytest.raises(ApiKeyMissing) as exc_info:
                get_voyage_client()
            assert "VOYAGE_API_KEY" in str(exc_info.value)
            assert "https://dash.voyageai.com/" in str(exc_info.value)

    def test_embed_texts_raises_without_key(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("VOYAGE_API_KEY", None)
            with pytest.raises(ApiKeyMissing):
                embed_texts(["test"])


class TestGetVoyageClient:
    """Test client creation."""

    @patch("ouroboros_memory.embedder.voyageai", create=True)
    def test_creates_client_with_key(self, mock_voyageai):
        with patch.dict(os.environ, {"VOYAGE_API_KEY": "test-key-123"}):
            # Mock the import
            with patch.dict("sys.modules", {"voyageai": mock_voyageai}):
                _client = get_voyage_client()  # noqa: F841
                mock_voyageai.Client.assert_called_once_with(api_key="test-key-123")


class TestEmbedTexts:
    """Test embedding generation with mocked Voyage client."""

    def _mock_embed_result(self, n: int):
        """Create a mock Voyage embed result with n vectors."""
        result = MagicMock()
        result.embeddings = [[0.1] * EMBEDDING_DIM for _ in range(n)]
        return result

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_empty_input(self, mock_get_client):
        result = embed_texts([])
        assert result == []
        mock_get_client.assert_not_called()

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_single_text(self, mock_get_client):
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(1)
        mock_get_client.return_value = client

        result = embed_texts(["Hello world"])
        assert len(result) == 1
        assert len(result[0]) == EMBEDDING_DIM
        client.embed.assert_called_once_with(
            ["Hello world"],
            model=VOYAGE_MODEL,
            input_type="document",
        )

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_multiple_texts(self, mock_get_client):
        texts = [f"Text {i}" for i in range(5)]
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(5)
        mock_get_client.return_value = client

        result = embed_texts(texts)
        assert len(result) == 5
        assert all(len(v) == EMBEDDING_DIM for v in result)

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_batching(self, mock_get_client):
        """Large input should be split into batches."""
        n = VOYAGE_BATCH_SIZE + 10
        texts = [f"Text {i}" for i in range(n)]
        client = MagicMock()
        # First batch returns VOYAGE_BATCH_SIZE vectors, second returns 10
        client.embed.side_effect = [
            self._mock_embed_result(VOYAGE_BATCH_SIZE),
            self._mock_embed_result(10),
        ]
        mock_get_client.return_value = client

        result = embed_texts(texts)
        assert len(result) == n
        assert client.embed.call_count == 2

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_query_input_type(self, mock_get_client):
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(1)
        mock_get_client.return_value = client

        embed_texts(["query"], input_type="query")
        client.embed.assert_called_once_with(
            ["query"],
            model=VOYAGE_MODEL,
            input_type="query",
        )

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_api_error_wrapped(self, mock_get_client):
        client = MagicMock()
        client.embed.side_effect = RuntimeError("API rate limit")
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError, match="Voyage AI embedding failed"):
            embed_texts(["test"])


class TestEmbedQuery:
    """Test the query embedding convenience function."""

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_uses_query_input_type(self, mock_get_client):
        client = MagicMock()
        result_mock = MagicMock()
        result_mock.embeddings = [[0.5] * EMBEDDING_DIM]
        client.embed.return_value = result_mock
        mock_get_client.return_value = client

        result = embed_query("search term")
        assert len(result) == EMBEDDING_DIM
        client.embed.assert_called_once_with(
            ["search term"],
            model=VOYAGE_MODEL,
            input_type="query",
        )


class TestFormatPhaseContent:
    """Test phase-aware content formatting."""

    def test_all_known_phases_have_prefix(self):
        """Every known phase produces a prefixed string."""
        for phase in ("interview", "seed", "run", "evaluate", "insight"):
            result = format_phase_content("hello", phase)
            assert result.startswith("Ouroboros")
            assert "hello" in result

    def test_interview_prefix(self):
        result = format_phase_content("What is the goal?", "interview")
        assert result == PHASE_PREFIXES["interview"] + "What is the goal?"

    def test_seed_prefix(self):
        result = format_phase_content("name: my-project", "seed")
        assert result == PHASE_PREFIXES["seed"] + "name: my-project"

    def test_run_prefix(self):
        result = format_phase_content("Building...", "run")
        assert result == PHASE_PREFIXES["run"] + "Building..."

    def test_evaluate_prefix(self):
        result = format_phase_content("Score: 8/10", "evaluate")
        assert result == PHASE_PREFIXES["evaluate"] + "Score: 8/10"

    def test_insight_prefix(self):
        result = format_phase_content("Friction: slow build", "insight")
        assert result == PHASE_PREFIXES["insight"] + "Friction: slow build"

    def test_unknown_phase_no_prefix(self):
        """Unknown phases pass content through unchanged."""
        result = format_phase_content("some content", "unknown_phase")
        assert result == "some content"

    def test_empty_content_with_phase(self):
        result = format_phase_content("", "interview")
        assert result == PHASE_PREFIXES["interview"]

    def test_preserves_multiline_content(self):
        content = "line1\nline2\nline3"
        result = format_phase_content(content, "seed")
        assert content in result
        assert result.startswith(PHASE_PREFIXES["seed"])


class TestEmbedSessionContent:
    """Test phase-aware embedding generation."""

    def _mock_embed_result(self, n: int):
        result = MagicMock()
        result.embeddings = [[0.1] * EMBEDDING_DIM for _ in range(n)]
        return result

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_empty_input(self, mock_get_client):
        result = embed_session_content([], "interview")
        assert result == []
        mock_get_client.assert_not_called()

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_prepends_phase_prefix(self, mock_get_client):
        """Verifies that the phase prefix is prepended before embedding."""
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(1)
        mock_get_client.return_value = client

        embed_session_content(["What problem?"], "interview")

        called_texts = client.embed.call_args[0][0]
        assert len(called_texts) == 1
        assert called_texts[0].startswith(PHASE_PREFIXES["interview"])
        assert "What problem?" in called_texts[0]

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_all_session_phases(self, mock_get_client):
        """Each session phase produces embeddings with correct prefix."""
        for phase in ("interview", "seed", "run", "evaluate", "insight"):
            client = MagicMock()
            client.embed.return_value = self._mock_embed_result(1)
            mock_get_client.return_value = client

            result = embed_session_content([f"Content for {phase}"], phase)

            assert len(result) == 1
            assert len(result[0]) == EMBEDDING_DIM
            called_texts = client.embed.call_args[0][0]
            assert called_texts[0].startswith(PHASE_PREFIXES[phase])

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_multiple_texts_all_prefixed(self, mock_get_client):
        """All texts in a batch get the phase prefix."""
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(3)
        mock_get_client.return_value = client

        texts = ["chunk 1", "chunk 2", "chunk 3"]
        result = embed_session_content(texts, "evaluate")

        assert len(result) == 3
        called_texts = client.embed.call_args[0][0]
        for t in called_texts:
            assert t.startswith(PHASE_PREFIXES["evaluate"])

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_unknown_phase_no_prefix(self, mock_get_client):
        """Unknown phase passes texts through unmodified."""
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(1)
        mock_get_client.return_value = client

        embed_session_content(["raw content"], "unknown_phase")

        called_texts = client.embed.call_args[0][0]
        assert called_texts[0] == "raw content"

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_uses_document_input_type_by_default(self, mock_get_client):
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(1)
        mock_get_client.return_value = client

        embed_session_content(["content"], "seed")

        client.embed.assert_called_once()
        assert client.embed.call_args[1]["input_type"] == "document"

    def test_raises_api_key_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("VOYAGE_API_KEY", None)
            with pytest.raises(ApiKeyMissing):
                embed_session_content(["test"], "interview")


class TestDimensionValidation:
    """Test that embedding vectors have correct dimensions."""

    def _mock_embed_result(self, embeddings: list[list[float]]):
        """Create a mock Voyage embed result with specific embedding vectors."""
        result = MagicMock()
        result.embeddings = embeddings
        return result

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_single_vector_has_correct_dim(self, mock_get_client):
        """A single embedding must have exactly EMBEDDING_DIM floats."""
        client = MagicMock()
        vec = [float(i) / EMBEDDING_DIM for i in range(EMBEDDING_DIM)]
        client.embed.return_value = self._mock_embed_result([vec])
        mock_get_client.return_value = client

        result = embed_texts(["test"])
        assert len(result) == 1
        assert len(result[0]) == EMBEDDING_DIM
        # Verify actual float values are preserved
        assert result[0][0] == pytest.approx(0.0)
        assert result[0][-1] == pytest.approx((EMBEDDING_DIM - 1) / EMBEDDING_DIM)

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_all_vectors_have_correct_dim(self, mock_get_client):
        """Every vector in a batch must have EMBEDDING_DIM dimensions."""
        client = MagicMock()
        vecs = [[float(j + i * 0.01) for j in range(EMBEDDING_DIM)] for i in range(5)]
        client.embed.return_value = self._mock_embed_result(vecs)
        mock_get_client.return_value = client

        result = embed_texts([f"text {i}" for i in range(5)])
        assert len(result) == 5
        for i, vec in enumerate(result):
            assert len(vec) == EMBEDDING_DIM, f"Vector {i} has wrong dimension"

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_vectors_contain_floats(self, mock_get_client):
        """Embedding vectors should contain float values."""
        client = MagicMock()
        vec = [0.123, -0.456, 0.789] + [0.0] * (EMBEDDING_DIM - 3)
        client.embed.return_value = self._mock_embed_result([vec])
        mock_get_client.return_value = client

        result = embed_texts(["test"])
        assert all(isinstance(v, float) for v in result[0])

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_distinct_texts_can_produce_distinct_vectors(self, mock_get_client):
        """Different texts can yield different embedding vectors."""
        client = MagicMock()
        vec_a = [1.0] * EMBEDDING_DIM
        vec_b = [2.0] * EMBEDDING_DIM
        client.embed.return_value = self._mock_embed_result([vec_a, vec_b])
        mock_get_client.return_value = client

        result = embed_texts(["hello", "world"])
        assert result[0] != result[1]


class TestBatchProcessingEdgeCases:
    """Test batch splitting edge cases for large inputs."""

    def _mock_embed_result(self, n: int, fill: float = 0.1):
        result = MagicMock()
        result.embeddings = [[fill] * EMBEDDING_DIM for _ in range(n)]
        return result

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_exact_batch_boundary(self, mock_get_client):
        """Input exactly equal to VOYAGE_BATCH_SIZE should be one API call."""
        texts = [f"Text {i}" for i in range(VOYAGE_BATCH_SIZE)]
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(VOYAGE_BATCH_SIZE)
        mock_get_client.return_value = client

        result = embed_texts(texts)
        assert len(result) == VOYAGE_BATCH_SIZE
        assert client.embed.call_count == 1

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_one_over_batch_boundary(self, mock_get_client):
        """BATCH_SIZE + 1 texts should trigger exactly 2 API calls."""
        n = VOYAGE_BATCH_SIZE + 1
        texts = [f"Text {i}" for i in range(n)]
        client = MagicMock()
        client.embed.side_effect = [
            self._mock_embed_result(VOYAGE_BATCH_SIZE),
            self._mock_embed_result(1),
        ]
        mock_get_client.return_value = client

        result = embed_texts(texts)
        assert len(result) == n
        assert client.embed.call_count == 2
        # First batch has full size, second has just 1
        first_call_texts = client.embed.call_args_list[0][0][0]
        second_call_texts = client.embed.call_args_list[1][0][0]
        assert len(first_call_texts) == VOYAGE_BATCH_SIZE
        assert len(second_call_texts) == 1

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_multiple_full_batches(self, mock_get_client):
        """Three full batches should trigger 3 API calls."""
        n = VOYAGE_BATCH_SIZE * 3
        texts = [f"Text {i}" for i in range(n)]
        client = MagicMock()
        client.embed.side_effect = [
            self._mock_embed_result(VOYAGE_BATCH_SIZE, fill=0.1),
            self._mock_embed_result(VOYAGE_BATCH_SIZE, fill=0.2),
            self._mock_embed_result(VOYAGE_BATCH_SIZE, fill=0.3),
        ]
        mock_get_client.return_value = client

        result = embed_texts(texts)
        assert len(result) == n
        assert client.embed.call_count == 3

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_batch_results_concatenated_in_order(self, mock_get_client):
        """Results from multiple batches must be concatenated in order."""
        n = VOYAGE_BATCH_SIZE + 2
        texts = [f"Text {i}" for i in range(n)]
        client = MagicMock()

        # First batch: all 1.0, second batch: all 2.0
        batch1 = MagicMock()
        batch1.embeddings = [[1.0] * EMBEDDING_DIM for _ in range(VOYAGE_BATCH_SIZE)]
        batch2 = MagicMock()
        batch2.embeddings = [[2.0] * EMBEDDING_DIM for _ in range(2)]
        client.embed.side_effect = [batch1, batch2]
        mock_get_client.return_value = client

        result = embed_texts(texts)
        # First BATCH_SIZE vectors should be 1.0s
        assert result[0][0] == 1.0
        assert result[VOYAGE_BATCH_SIZE - 1][0] == 1.0
        # Last 2 vectors should be 2.0s
        assert result[VOYAGE_BATCH_SIZE][0] == 2.0
        assert result[VOYAGE_BATCH_SIZE + 1][0] == 2.0

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_single_text_no_batching(self, mock_get_client):
        """A single text should result in exactly one API call."""
        client = MagicMock()
        client.embed.return_value = self._mock_embed_result(1)
        mock_get_client.return_value = client

        result = embed_texts(["just one"])
        assert len(result) == 1
        assert client.embed.call_count == 1


class TestErrorHandling:
    """Test various error scenarios in embedding generation."""

    def _mock_embed_result(self, n: int):
        result = MagicMock()
        result.embeddings = [[0.1] * EMBEDDING_DIM for _ in range(n)]
        return result

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_api_error_preserves_original_exception(self, mock_get_client):
        """EmbeddingError should chain the original exception."""
        client = MagicMock()
        original = ValueError("bad request")
        client.embed.side_effect = original
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError) as exc_info:
            embed_texts(["test"])
        assert exc_info.value.__cause__ is original

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_api_error_includes_batch_index(self, mock_get_client):
        """Error message should indicate which batch failed."""
        client = MagicMock()
        client.embed.side_effect = RuntimeError("timeout")
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError, match="batch 0"):
            embed_texts(["test"])

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_error_in_second_batch(self, mock_get_client):
        """Failure in 2nd batch should raise with batch index 1."""
        n = VOYAGE_BATCH_SIZE + 10
        texts = [f"Text {i}" for i in range(n)]
        client = MagicMock()
        client.embed.side_effect = [
            self._mock_embed_result(VOYAGE_BATCH_SIZE),
            RuntimeError("rate limited"),
        ]
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError, match="batch 1"):
            embed_texts(texts)

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_connection_error_wrapped(self, mock_get_client):
        """Network errors should be wrapped as EmbeddingError."""
        client = MagicMock()
        client.embed.side_effect = ConnectionError("no internet")
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError, match="Voyage AI embedding failed"):
            embed_texts(["test"])

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_timeout_error_wrapped(self, mock_get_client):
        """Timeout errors should be wrapped as EmbeddingError."""
        client = MagicMock()
        client.embed.side_effect = TimeoutError("request timed out")
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError, match="Voyage AI embedding failed"):
            embed_texts(["test"])

    def test_api_key_missing_is_embedding_error_subclass(self):
        """ApiKeyMissing should be a subclass of EmbeddingError."""
        assert issubclass(ApiKeyMissing, EmbeddingError)

    def test_api_key_missing_message_has_setup_instructions(self):
        """Error message should guide user on how to set up the key."""
        exc = ApiKeyMissing()
        msg = str(exc)
        assert "VOYAGE_API_KEY" in msg
        assert "export" in msg
        assert "https://dash.voyageai.com/" in msg

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_embed_query_propagates_embedding_error(self, mock_get_client):
        """embed_query should propagate EmbeddingError from embed_texts."""
        client = MagicMock()
        client.embed.side_effect = RuntimeError("server error")
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError):
            embed_query("search query")

    def test_embed_query_propagates_api_key_missing(self):
        """embed_query should raise ApiKeyMissing when key is not set."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("VOYAGE_API_KEY", None)
            with pytest.raises(ApiKeyMissing):
                embed_query("search query")

    @patch("ouroboros_memory.embedder.get_voyage_client")
    def test_embed_session_content_propagates_api_error(self, mock_get_client):
        """embed_session_content should propagate EmbeddingError."""
        client = MagicMock()
        client.embed.side_effect = RuntimeError("quota exceeded")
        mock_get_client.return_value = client

        with pytest.raises(EmbeddingError):
            embed_session_content(["content"], "interview")


class TestVoyageModelConfig:
    """Test that model configuration matches project constraints."""

    def test_model_is_voyage_4(self):
        """Model must be voyage-4 per project constraints."""
        assert VOYAGE_MODEL == "voyage-4"

    def test_embedding_dim(self):
        assert EMBEDDING_DIM == 1024

    def test_batch_size(self):
        assert VOYAGE_BATCH_SIZE == 128

    def test_all_session_phases_have_prefixes(self):
        """All five memory types have corresponding phase prefixes."""
        expected = {"interview", "seed", "run", "evaluate", "insight"}
        assert set(PHASE_PREFIXES.keys()) == expected
