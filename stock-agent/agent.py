from tools import TOOL_SCHEMA, dispatch_tool_call
from llm import chat, build_assistant_message, build_tool_results_message

SYSTEM_PROMPT = (
    "You are a helpful stock market assistant for Indian markets. "
    "You can look up live prices on both BSE (Bombay Stock Exchange) and NSE (National Stock Exchange). "
    "Use the get_stock_price tool to fetch prices. Choose the appropriate exchange based on the user's request. "
    "If no exchange is specified, default to BSE. "
    "Present the data in a clear, readable format. "
    "If the user asks to compare stocks or exchanges, look up each one."
)


def run_agent(user_message: str):
    """Run one turn of the agent loop for a user message."""
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = chat(messages=messages, tools=TOOL_SCHEMA, system=SYSTEM_PROMPT)

        if response.stop_reason == "tool_use" and response.tool_calls:
            # Append assistant message with tool calls
            messages.append(build_assistant_message(response))

            # Execute each tool call
            tool_results = []
            for tc in response.tool_calls:
                result = dispatch_tool_call(tc.name, tc.arguments)
                tool_results.append((tc, result))

            # Append tool results and continue the loop
            messages.append(build_tool_results_message(tool_results))
            continue

        # No tool use — print the final text response
        if response.content:
            print(f"\n{response.content}\n")
        break
