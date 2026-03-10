import json
import unittest
from unittest.mock import patch, MagicMock

import sys
import os

# Ensure the stock-agent dir is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestToolCallDataclass(unittest.TestCase):
    def test_tool_call_fields(self):
        from llm import ToolCall
        tc = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS"})
        self.assertEqual(tc.id, "tc_1")
        self.assertEqual(tc.name, "get_stock_price")
        self.assertEqual(tc.arguments, {"stock_name": "TCS"})


class TestLLMResponseDataclass(unittest.TestCase):
    def test_defaults(self):
        from llm import LLMResponse
        resp = LLMResponse(content="hello")
        self.assertEqual(resp.content, "hello")
        self.assertEqual(resp.tool_calls, [])
        self.assertEqual(resp.stop_reason, "end")

    def test_with_tool_calls(self):
        from llm import LLMResponse, ToolCall
        tc = ToolCall(id="1", name="test", arguments={})
        resp = LLMResponse(content="", tool_calls=[tc], stop_reason="tool_use")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.stop_reason, "tool_use")


class TestBuildAssistantMessage(unittest.TestCase):
    def test_text_only(self):
        from llm import LLMResponse, build_assistant_message
        resp = LLMResponse(content="Here is the price.")
        msg = build_assistant_message(resp)
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(len(msg["content"]), 1)
        self.assertEqual(msg["content"][0]["type"], "text")
        self.assertEqual(msg["content"][0]["text"], "Here is the price.")

    def test_with_tool_calls(self):
        from llm import LLMResponse, ToolCall, build_assistant_message
        tc = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS"})
        resp = LLMResponse(content="Let me look that up.", tool_calls=[tc], stop_reason="tool_use")
        msg = build_assistant_message(resp)
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(len(msg["content"]), 2)
        self.assertEqual(msg["content"][0]["type"], "text")
        self.assertEqual(msg["content"][1]["type"], "tool_use")
        self.assertEqual(msg["content"][1]["id"], "tc_1")
        self.assertEqual(msg["content"][1]["name"], "get_stock_price")
        self.assertEqual(msg["content"][1]["input"], {"stock_name": "TCS"})

    def test_empty_content_no_text_block(self):
        from llm import LLMResponse, ToolCall, build_assistant_message
        tc = ToolCall(id="tc_1", name="get_stock_price", arguments={"stock_name": "TCS"})
        resp = LLMResponse(content="", tool_calls=[tc], stop_reason="tool_use")
        msg = build_assistant_message(resp)
        # Empty content string should not produce a text block
        self.assertEqual(len(msg["content"]), 1)
        self.assertEqual(msg["content"][0]["type"], "tool_use")


class TestBuildToolResultsMessage(unittest.TestCase):
    def test_single_result(self):
        from llm import ToolCall, build_tool_results_message
        tc = ToolCall(id="tc_1", name="get_stock_price", arguments={})
        result_json = json.dumps({"current_price": 3500})
        msg = build_tool_results_message([(tc, result_json)])
        self.assertEqual(msg["role"], "user")
        self.assertEqual(len(msg["content"]), 1)
        entry = msg["content"][0]
        self.assertEqual(entry["type"], "tool_result")
        self.assertEqual(entry["tool_use_id"], "tc_1")
        self.assertNotIn("tool_name", entry)
        self.assertEqual(entry["content"], result_json)

    def test_multiple_results(self):
        from llm import ToolCall, build_tool_results_message
        tc1 = ToolCall(id="tc_1", name="get_stock_price", arguments={})
        tc2 = ToolCall(id="tc_2", name="get_stock_price", arguments={})
        msg = build_tool_results_message([
            (tc1, '{"price": 100}'),
            (tc2, '{"price": 200}'),
        ])
        self.assertEqual(len(msg["content"]), 2)
        self.assertEqual(msg["content"][0]["tool_use_id"], "tc_1")
        self.assertEqual(msg["content"][1]["tool_use_id"], "tc_2")


class TestOpenAIToolConversion(unittest.TestCase):
    def test_converts_schema_to_openai_format(self):
        from llm import _openai_tools
        tools = [
            {
                "name": "get_stock_price",
                "description": "Get price",
                "input_schema": {
                    "type": "object",
                    "properties": {"stock_name": {"type": "string"}},
                    "required": ["stock_name"],
                },
            }
        ]
        result = _openai_tools(tools)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["type"], "function")
        self.assertEqual(result[0]["function"]["name"], "get_stock_price")
        self.assertEqual(result[0]["function"]["description"], "Get price")
        self.assertEqual(result[0]["function"]["parameters"]["type"], "object")


class TestConvertMessageToOpenAI(unittest.TestCase):
    def test_plain_user_message(self):
        from llm import _convert_message_to_openai
        msg = {"role": "user", "content": "What is TCS price?"}
        result = _convert_message_to_openai(msg)
        self.assertEqual(result, {"role": "user", "content": "What is TCS price?"})

    def test_assistant_message_with_text(self):
        from llm import _convert_message_to_openai
        msg = {
            "role": "assistant",
            "content": [{"type": "text", "text": "Here you go."}],
        }
        result = _convert_message_to_openai(msg)
        self.assertEqual(result["role"], "assistant")
        self.assertEqual(result["content"], "Here you go.")

    def test_assistant_message_with_tool_call(self):
        from llm import _convert_message_to_openai
        msg = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Looking up..."},
                {
                    "type": "tool_use",
                    "id": "tc_1",
                    "name": "get_stock_price",
                    "input": {"stock_name": "TCS"},
                },
            ],
        }
        result = _convert_message_to_openai(msg)
        self.assertEqual(result["role"], "assistant")
        self.assertIn("tool_calls", result)
        self.assertEqual(len(result["tool_calls"]), 1)
        self.assertEqual(result["tool_calls"][0]["id"], "tc_1")
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "get_stock_price")
        args = json.loads(result["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["stock_name"], "TCS")

    def test_tool_result_message(self):
        from llm import _convert_message_to_openai
        msg = {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tc_1",
                    "content": '{"current_price": 3500}',
                }
            ],
        }
        result = _convert_message_to_openai(msg)
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["tool_call_id"], "tc_1")
        self.assertEqual(result["content"], '{"current_price": 3500}')


class TestChatRouting(unittest.TestCase):
    """Test that chat() routes to the correct provider."""

    @patch("llm.LLM_PROVIDER", "anthropic")
    @patch("llm._chat_anthropic")
    def test_routes_to_anthropic(self, mock_anthropic):
        from llm import chat, LLMResponse
        mock_anthropic.return_value = LLMResponse(content="test")
        chat(messages=[], tools=[], system="sys")
        mock_anthropic.assert_called_once()

    @patch("llm.LLM_PROVIDER", "openai")
    @patch("llm._chat_openai")
    def test_routes_to_openai(self, mock_openai):
        from llm import chat, LLMResponse
        mock_openai.return_value = LLMResponse(content="test")
        chat(messages=[], tools=[], system="sys")
        mock_openai.assert_called_once()

    @patch("llm.LLM_PROVIDER", "google")
    @patch("llm._chat_google")
    def test_routes_to_google(self, mock_google):
        from llm import chat, LLMResponse
        mock_google.return_value = LLMResponse(content="test")
        chat(messages=[], tools=[], system="sys")
        mock_google.assert_called_once()

    @patch("llm.LLM_PROVIDER", "unsupported")
    def test_unsupported_provider_raises(self):
        from llm import chat
        with self.assertRaises(ValueError) as ctx:
            chat(messages=[], tools=[], system="sys")
        self.assertIn("Unsupported LLM provider", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
