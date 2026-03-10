import json
import sys
import os
import unittest
from unittest.mock import patch, MagicMock

# Add parent dir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Mock external libraries before importing tools
sys.modules["bse"] = MagicMock()
sys.modules["jugaad_data"] = MagicMock()
sys.modules["jugaad_data.nse"] = MagicMock()

import tools  # noqa: E402


class TestGetStockPrice(unittest.TestCase):
    """Test get_stock_price routing and exchange selection."""

    @patch("tools._fetch_bse")
    def test_default_exchange_is_bse(self, mock_bse):
        mock_bse.return_value = {"company": "TCS", "exchange": "BSE"}
        result = tools.get_stock_price("TCS")
        mock_bse.assert_called_once_with("TCS")
        self.assertEqual(result["exchange"], "BSE")

    @patch("tools._fetch_nse")
    def test_nse_exchange(self, mock_nse):
        mock_nse.return_value = {"company": "TCS", "exchange": "NSE"}
        result = tools.get_stock_price("TCS", exchange="NSE")
        mock_nse.assert_called_once_with("TCS")
        self.assertEqual(result["exchange"], "NSE")

    @patch("tools._fetch_bse")
    def test_exchange_is_case_insensitive(self, mock_bse):
        mock_bse.return_value = {"company": "TCS", "exchange": "BSE"}
        tools.get_stock_price("TCS", exchange="bse")
        mock_bse.assert_called_once()

    def test_unsupported_exchange_returns_error(self):
        result = tools.get_stock_price("TCS", exchange="NASDAQ")
        self.assertIn("error", result)
        self.assertIn("Unsupported exchange", result["error"])


class TestFetchBSE(unittest.TestCase):
    """Test BSE fetch logic with mocked BSE library."""

    @patch("tools.BSE")
    def test_successful_bse_fetch(self, MockBSE):
        mock_bse_instance = MagicMock()
        mock_bse_instance.getScripCode.return_value = "500325"
        mock_bse_instance.quote.return_value = {
            "LTP": 3500.0,
            "PrevClose": 3450.0,
            "Open": 3460.0,
            "High": 3520.0,
            "Low": 3440.0,
        }
        MockBSE.return_value.__enter__ = MagicMock(return_value=mock_bse_instance)
        MockBSE.return_value.__exit__ = MagicMock(return_value=False)

        result = tools._fetch_bse("RELIANCE")

        self.assertEqual(result["company"], "RELIANCE")
        self.assertEqual(result["exchange"], "BSE")
        self.assertEqual(result["current_price"], 3500.0)
        self.assertEqual(result["previous_close"], 3450.0)
        self.assertEqual(result["open"], 3460.0)
        self.assertEqual(result["high"], 3520.0)
        self.assertEqual(result["low"], 3440.0)
        self.assertEqual(result["change"], 50.0)
        self.assertAlmostEqual(result["percent_change"], 1.45, places=2)

    @patch("tools.BSE")
    def test_bse_stock_not_found(self, MockBSE):
        mock_bse_instance = MagicMock()
        mock_bse_instance.getScripCode.side_effect = ValueError("Not found")
        MockBSE.return_value.__enter__ = MagicMock(return_value=mock_bse_instance)
        MockBSE.return_value.__exit__ = MagicMock(return_value=False)

        result = tools._fetch_bse("INVALID")
        self.assertIn("error", result)
        self.assertIn("not found on BSE", result["error"])

    @patch("tools.BSE")
    def test_bse_network_error(self, MockBSE):
        mock_bse_instance = MagicMock()
        mock_bse_instance.getScripCode.side_effect = ConnectionError("timeout")
        MockBSE.return_value.__enter__ = MagicMock(return_value=mock_bse_instance)
        MockBSE.return_value.__exit__ = MagicMock(return_value=False)

        result = tools._fetch_bse("TCS")
        self.assertIn("error", result)
        self.assertIn("Network error", result["error"])

    @patch("tools.BSE")
    def test_bse_zero_prev_close_no_division_error(self, MockBSE):
        mock_bse_instance = MagicMock()
        mock_bse_instance.getScripCode.return_value = "500325"
        mock_bse_instance.quote.return_value = {
            "LTP": 100.0,
            "PrevClose": 0,
            "Open": 100.0,
            "High": 100.0,
            "Low": 100.0,
        }
        MockBSE.return_value.__enter__ = MagicMock(return_value=mock_bse_instance)
        MockBSE.return_value.__exit__ = MagicMock(return_value=False)

        result = tools._fetch_bse("TEST")
        self.assertEqual(result["percent_change"], 0)


class TestFetchNSE(unittest.TestCase):
    """Test NSE fetch logic with mocked NSELive."""

    @patch("tools.NSELive")
    def test_successful_nse_fetch(self, MockNSELive):
        mock_nse = MagicMock()
        mock_nse.stock_quote.return_value = {
            "priceInfo": {
                "lastPrice": 2100.0,
                "previousClose": 2080.0,
                "open": 2085.0,
                "intraDayHighLow": {"max": 2120.0, "min": 2070.0},
            }
        }
        MockNSELive.return_value = mock_nse

        result = tools._fetch_nse("infy")

        self.assertEqual(result["company"], "INFY")
        self.assertEqual(result["exchange"], "NSE")
        self.assertEqual(result["current_price"], 2100.0)
        self.assertEqual(result["previous_close"], 2080.0)
        self.assertEqual(result["open"], 2085.0)
        self.assertEqual(result["high"], 2120.0)
        self.assertEqual(result["low"], 2070.0)
        self.assertEqual(result["change"], 20.0)
        self.assertAlmostEqual(result["percent_change"], 0.96, places=2)

    @patch("tools.NSELive")
    def test_nse_stock_not_found(self, MockNSELive):
        mock_nse = MagicMock()
        mock_nse.stock_quote.return_value = {}  # Missing priceInfo key
        MockNSELive.return_value = mock_nse

        result = tools._fetch_nse("INVALID")
        self.assertIn("error", result)
        self.assertIn("not found on NSE", result["error"])

    @patch("tools.NSELive")
    def test_nse_network_error(self, MockNSELive):
        mock_nse = MagicMock()
        mock_nse.stock_quote.side_effect = ConnectionError("refused")
        MockNSELive.return_value = mock_nse

        result = tools._fetch_nse("TCS")
        self.assertIn("error", result)
        self.assertIn("Network error", result["error"])

    @patch("tools.NSELive")
    def test_nse_symbol_uppercased(self, MockNSELive):
        mock_nse = MagicMock()
        mock_nse.stock_quote.return_value = {
            "priceInfo": {
                "lastPrice": 100.0,
                "previousClose": 100.0,
                "open": 100.0,
                "intraDayHighLow": {"max": 100.0, "min": 100.0},
            }
        }
        MockNSELive.return_value = mock_nse

        tools._fetch_nse("reliance")
        mock_nse.stock_quote.assert_called_once_with("RELIANCE")


class TestDispatchToolCall(unittest.TestCase):
    """Test the dispatch_tool_call router."""

    @patch("tools.get_stock_price")
    def test_dispatch_known_tool(self, mock_get):
        mock_get.return_value = {"company": "TCS", "exchange": "BSE", "current_price": 3500}
        result_json = tools.dispatch_tool_call("get_stock_price", {"stock_name": "TCS"})
        result = json.loads(result_json)
        self.assertEqual(result["company"], "TCS")
        mock_get.assert_called_once_with(stock_name="TCS")

    @patch("tools.get_stock_price")
    def test_dispatch_with_exchange_arg(self, mock_get):
        mock_get.return_value = {"company": "TCS", "exchange": "NSE"}
        tools.dispatch_tool_call("get_stock_price", {"stock_name": "TCS", "exchange": "NSE"})
        mock_get.assert_called_once_with(stock_name="TCS", exchange="NSE")

    def test_dispatch_unknown_tool(self):
        result_json = tools.dispatch_tool_call("unknown_tool", {})
        result = json.loads(result_json)
        self.assertIn("error", result)
        self.assertIn("Unknown tool", result["error"])


class TestToolSchema(unittest.TestCase):
    """Test that the tool schema is well-formed."""

    def test_schema_has_one_tool(self):
        self.assertEqual(len(tools.TOOL_SCHEMA), 1)

    def test_tool_name(self):
        self.assertEqual(tools.TOOL_SCHEMA[0]["name"], "get_stock_price")

    def test_tool_has_required_fields(self):
        tool = tools.TOOL_SCHEMA[0]
        self.assertIn("name", tool)
        self.assertIn("description", tool)
        self.assertIn("input_schema", tool)

    def test_stock_name_is_required(self):
        schema = tools.TOOL_SCHEMA[0]["input_schema"]
        self.assertIn("stock_name", schema["required"])

    def test_exchange_has_enum(self):
        exchange_prop = tools.TOOL_SCHEMA[0]["input_schema"]["properties"]["exchange"]
        self.assertEqual(exchange_prop["enum"], ["BSE", "NSE"])

    def test_exchange_is_not_required(self):
        schema = tools.TOOL_SCHEMA[0]["input_schema"]
        self.assertNotIn("exchange", schema["required"])


if __name__ == "__main__":
    unittest.main()
