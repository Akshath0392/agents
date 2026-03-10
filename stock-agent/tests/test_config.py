import importlib
import os
import unittest
from unittest.mock import patch


class TestConfigDefaults(unittest.TestCase):
    """Test that config.py reads env vars correctly and applies defaults."""

    def _reload_config(self):
        """Re-import config so module-level variables pick up patched env."""
        import config
        return importlib.reload(config)

    @patch.dict(os.environ, {}, clear=True)
    def test_default_provider_is_anthropic(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.LLM_PROVIDER, "anthropic")

    @patch.dict(os.environ, {}, clear=True)
    def test_default_model_for_anthropic(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.LLM_MODEL, "claude-sonnet-4-5-20250929")

    @patch.dict(os.environ, {"LLM_PROVIDER": "openai"}, clear=True)
    def test_openai_provider_and_default_model(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.LLM_PROVIDER, "openai")
        self.assertEqual(cfg.LLM_MODEL, "gpt-4o")

    @patch.dict(os.environ, {"LLM_PROVIDER": "google"}, clear=True)
    def test_google_provider_and_default_model(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.LLM_PROVIDER, "google")
        self.assertEqual(cfg.LLM_MODEL, "gemini-2.0-flash")

    @patch.dict(os.environ, {"LLM_PROVIDER": "openai", "LLM_MODEL": "gpt-4-turbo"}, clear=True)
    def test_model_override(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.LLM_MODEL, "gpt-4-turbo")

    @patch.dict(os.environ, {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "sk-test-123"}, clear=True)
    def test_api_key_picked_for_provider(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.API_KEY, "sk-test-123")

    @patch.dict(os.environ, {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-oai-456"}, clear=True)
    def test_openai_api_key(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.API_KEY, "sk-oai-456")

    @patch.dict(os.environ, {"LLM_PROVIDER": "google", "GOOGLE_API_KEY": "AIza-789"}, clear=True)
    def test_google_api_key(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.API_KEY, "AIza-789")

    @patch("dotenv.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    def test_missing_api_key_is_none(self, _mock_dotenv):
        cfg = self._reload_config()
        self.assertIsNone(cfg.API_KEY)

    @patch.dict(os.environ, {"LLM_PROVIDER": "ANTHROPIC"}, clear=True)
    def test_provider_is_lowercased(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.LLM_PROVIDER, "anthropic")

    @patch.dict(os.environ, {"LLM_PROVIDER": "unknown"}, clear=True)
    def test_unknown_provider_falls_back_to_anthropic_model(self):
        cfg = self._reload_config()
        self.assertEqual(cfg.LLM_PROVIDER, "unknown")
        # DEFAULTS.get("unknown") is None, so falls back to DEFAULTS["anthropic"]
        self.assertEqual(cfg.LLM_MODEL, "claude-sonnet-4-5-20250929")


if __name__ == "__main__":
    unittest.main()
