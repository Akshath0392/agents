import json
import sys
import os
import unittest
from unittest.mock import patch, MagicMock

# Add parent dir to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Mock external libraries before importing agent (which imports tools)
sys.modules.setdefault("bse", MagicMock())
sys.modules.setdefault("jugaad_data", MagicMock())
sys.modules.setdefault("jugaad_data.nse", MagicMock())

from llm import LLMResponse, ToolCall  # noqa: E402
import agent  # noqa: E402


class TestRunAgentDirectResponse(unittest.TestCase):
    """Test agent loop when LLM responds with text directly (no tool use)."""

    @patch("agent.chat")
    def test_direct_text_response(self, mock_chat):
        mock_chat.return_value = LLMResponse(
            content="I can help with stock prices!",
            tool_calls=[],
            stop_reason="end",
        )

        with patch("builtins.print") as mock_print:
            agent.run_agent("Hello")

        mock_chat.assert_called_once()
        mock_print.assert_called_once_with("\nI can help with stock prices!\n")

    @patch("agent.chat")
    def test_empty_response_no_print(self, mock_chat):
        mock_chat.return_value = LLMResponse(content="", tool_calls=[], stop_reason="end")

        with patch("builtins.print") as mock_print:
            agent.run_agent("Hello")

        mock_print.assert_not_called()


class TestRunAgentWithToolUse(unittest.TestCase):
    """Test agent loop when LLM uses tools."""

    @patch("agent.dispatch_tool_call")
    @patch("agent.chat")
    def test_single_tool_call_then_response(self, mock_chat, mock_dispatch):
        tool_call = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS"})
        mock_chat.side_effect = [
            LLMResponse(content="", tool_calls=[tool_call], stop_reason="tool_use"),
            LLMResponse(content="TCS is trading at 3500.", tool_calls=[], stop_reason="end"),
        ]
        mock_dispatch.return_value = json.dumps({"current_price": 3500})

        with patch("builtins.print") as mock_print:
            agent.run_agent("What is TCS price?")

        self.assertEqual(mock_chat.call_count, 2)
        mock_dispatch.assert_called_once_with("get_stock_price", {"stock_name": "TCS"})
        mock_print.assert_called_once_with("\nTCS is trading at 3500.\n")

    @patch("agent.dispatch_tool_call")
    @patch("agent.chat")
    def test_multiple_tool_calls_in_one_turn(self, mock_chat, mock_dispatch):
        tc1 = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS", "exchange": "BSE"})
        tc2 = ToolCall(id="tc_2", name="get_stock_price", arguments={"stock_name": "TCS", "exchange": "NSE"})

        mock_chat.side_effect = [
            LLMResponse(content="", tool_calls=[tc1, tc2], stop_reason="tool_use"),
            LLMResponse(content="Comparison done.", tool_calls=[], stop_reason="end"),
        ]
        mock_dispatch.side_effect = [
            json.dumps({"current_price": 3500, "exchange": "BSE"}),
            json.dumps({"current_price": 3510, "exchange": "NSE"}),
        ]

        with patch("builtins.print"):
            agent.run_agent("Compare TCS on BSE and NSE")

        self.assertEqual(mock_dispatch.call_count, 2)
        mock_dispatch.assert_any_call("get_stock_price", {"stock_name": "TCS", "exchange": "BSE"})
        mock_dispatch.assert_any_call("get_stock_price", {"stock_name": "TCS", "exchange": "NSE"})

    @patch("agent.dispatch_tool_call")
    @patch("agent.chat")
    def test_two_rounds_of_tool_use(self, mock_chat, mock_dispatch):
        tc1 = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS"})
        tc2 = ToolCall(id="tc_2", name="get_stock_price", arguments={"stock_name": "INFY"})

        mock_chat.side_effect = [
            LLMResponse(content="", tool_calls=[tc1], stop_reason="tool_use"),
            LLMResponse(content="", tool_calls=[tc2], stop_reason="tool_use"),
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end"),
        ]
        mock_dispatch.side_effect = [
            json.dumps({"current_price": 3500}),
            json.dumps({"current_price": 2100}),
        ]

        with patch("builtins.print"):
            agent.run_agent("Compare TCS and Infosys")

        self.assertEqual(mock_chat.call_count, 3)
        self.assertEqual(mock_dispatch.call_count, 2)


class TestRunAgentMessageBuilding(unittest.TestCase):
    """Test that the agent builds correct message history."""

    @patch("agent.dispatch_tool_call")
    @patch("agent.chat")
    def test_messages_passed_to_llm(self, mock_chat, mock_dispatch):
        tc = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS"})
        mock_chat.side_effect = [
            LLMResponse(content="Looking up...", tool_calls=[tc], stop_reason="tool_use"),
            LLMResponse(content="TCS is 3500.", tool_calls=[], stop_reason="end"),
        ]
        mock_dispatch.return_value = json.dumps({"current_price": 3500})

        with patch("builtins.print"):
            agent.run_agent("TCS price?")

        # Verify the second chat call has the full message history
        second_call_kwargs = mock_chat.call_args_list[1].kwargs
        messages = second_call_kwargs["messages"]

        # Should have: user msg, assistant msg (with tool call), tool result msg
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[0]["content"], "TCS price?")
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[2]["role"], "user")  # tool results

    @patch("agent.dispatch_tool_call")
    @patch("agent.chat")
    def test_tool_result_included_in_messages(self, mock_chat, mock_dispatch):
        tc = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS"})
        mock_chat.side_effect = [
            LLMResponse(content="", tool_calls=[tc], stop_reason="tool_use"),
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end"),
        ]
        mock_dispatch.return_value = json.dumps({"current_price": 3500})

        with patch("builtins.print"):
            agent.run_agent("TCS price?")

        # Check the tool result message
        messages = mock_chat.call_args_list[1].kwargs["messages"]
        tool_result_msg = messages[2]
        self.assertEqual(tool_result_msg["role"], "user")
        self.assertEqual(len(tool_result_msg["content"]), 1)
        self.assertEqual(tool_result_msg["content"][0]["type"], "tool_result")
        self.assertEqual(tool_result_msg["content"][0]["tool_use_id"], "tc_1")
        result_data = json.loads(tool_result_msg["content"][0]["content"])
        self.assertEqual(result_data["current_price"], 3500)


if __name__ == "__main__":
    unittest.main()
