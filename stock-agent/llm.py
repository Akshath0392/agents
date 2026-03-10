from dataclasses import dataclass, field
from config import LLM_PROVIDER, LLM_MODEL, API_KEY


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end"  # "end" or "tool_use"


def chat(messages: list[dict], tools: list[dict], system: str) -> LLMResponse:
    """Send a chat request to the configured LLM provider."""
    if LLM_PROVIDER == "anthropic":
        return _chat_anthropic(messages, tools, system)
    elif LLM_PROVIDER == "openai":
        return _chat_openai(messages, tools, system)
    elif LLM_PROVIDER == "google":
        return _chat_google(messages, tools, system)
    else:
        raise ValueError(f"Unsupported LLM provider: {LLM_PROVIDER}")


# --- Anthropic ---

def _chat_anthropic(messages, tools, system):
    from anthropic import Anthropic

    client = Anthropic(api_key=API_KEY)
    response = client.messages.create(
        model=LLM_MODEL,
        max_tokens=1024,
        system=system,
        tools=tools,
        messages=messages,
    )

    text_parts = []
    tool_calls = []
    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))

    return LLMResponse(
        content="\n".join(text_parts),
        tool_calls=tool_calls,
        stop_reason="tool_use" if response.stop_reason == "tool_use" else "end",
    )


def _anthropic_tool_result_messages(tool_calls_with_results):
    """Build Anthropic-format tool result messages."""
    return [
        {
            "type": "tool_result",
            "tool_use_id": tc.id,
            "content": result,
        }
        for tc, result in tool_calls_with_results
    ]


# --- OpenAI ---

def _openai_tools(tools):
    """Convert our tool schema to OpenAI function-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def _chat_openai(messages, tools, system):
    import json
    from openai import OpenAI

    client = OpenAI(api_key=API_KEY)

    oai_messages = [{"role": "system", "content": system}]
    for msg in messages:
        oai_messages.append(_convert_message_to_openai(msg))

    response = client.chat.completions.create(
        model=LLM_MODEL,
        tools=_openai_tools(tools),
        messages=oai_messages,
    )

    choice = response.choices[0]
    message = choice.message

    text = message.content or ""
    tool_calls = []
    if message.tool_calls:
        for tc in message.tool_calls:
            tool_calls.append(ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments),
            ))

    stop = "tool_use" if choice.finish_reason == "tool_calls" else "end"
    return LLMResponse(content=text, tool_calls=tool_calls, stop_reason=stop)


def _convert_message_to_openai(msg):
    """Convert a generic message dict to OpenAI format."""
    role = msg["role"]
    content = msg["content"]

    # Plain text message
    if isinstance(content, str):
        return {"role": role, "content": content}

    # Assistant message with tool calls (Anthropic format → OpenAI format)
    if role == "assistant" and isinstance(content, list):
        text_parts = []
        tool_calls = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block["text"])
                elif block.get("type") == "tool_use":
                    import json
                    tool_calls.append({
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block["input"]),
                        },
                    })
        result = {"role": "assistant", "content": "\n".join(text_parts) or None}
        if tool_calls:
            result["tool_calls"] = tool_calls
        return result

    # Tool results (Anthropic format → OpenAI format)
    if role == "user" and isinstance(content, list):
        # OpenAI expects separate tool messages, return the first one;
        # caller should handle multiple via expand_tool_results_for_openai
        results = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                results.append({
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": block["content"],
                })
        # Return first result; multi-tool handled by expand
        return results[0] if len(results) == 1 else results

    return {"role": role, "content": str(content)}


# --- Google ---

def _chat_google(messages, tools, system):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=API_KEY)

    # Build Google tool declarations
    function_declarations = []
    for t in tools:
        schema = t["input_schema"].copy()
        # Google uses Schema objects but accepts dicts via from_json_schema
        function_declarations.append(types.FunctionDeclaration(
            name=t["name"],
            description=t["description"],
            parameters=schema,
        ))
    google_tools = [types.Tool(function_declarations=function_declarations)]

    # Convert messages to Google format
    google_contents = []
    for msg in messages:
        google_contents.extend(_convert_message_to_google(msg))

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=google_contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            tools=google_tools,
        ),
    )

    text_parts = []
    tool_calls = []
    for part in response.candidates[0].content.parts:
        if part.text:
            text_parts.append(part.text)
        elif part.function_call:
            fc = part.function_call
            tool_calls.append(ToolCall(
                id=fc.name,  # Google doesn't use separate IDs; use function name
                name=fc.name,
                arguments=dict(fc.args) if fc.args else {},
            ))

    stop = "tool_use" if tool_calls else "end"
    return LLMResponse(content="\n".join(text_parts), tool_calls=tool_calls, stop_reason=stop)


def _convert_message_to_google(msg):
    """Convert a generic message dict to Google content format."""
    from google.genai import types

    role = msg["role"]
    content = msg["content"]

    if isinstance(content, str):
        google_role = "user" if role == "user" else "model"
        return [types.Content(role=google_role, parts=[types.Part.from_text(text=content)])]

    # Assistant message with tool calls
    if role == "assistant" and isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and block["text"]:
                    parts.append(types.Part.from_text(text=block["text"]))
                elif block.get("type") == "tool_use":
                    parts.append(types.Part.from_function_call(
                        name=block["name"],
                        args=block["input"],
                    ))
        return [types.Content(role="model", parts=parts)] if parts else []

    # Tool results
    if role == "user" and isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                import json
                result_data = json.loads(block["content"]) if isinstance(block["content"], str) else block["content"]
                parts.append(types.Part.from_function_response(
                    name=block["tool_use_id"],  # For Google, tool_use_id is the function name
                    response=result_data,
                ))
        return [types.Content(role="user", parts=parts)] if parts else []

    google_role = "user" if role == "user" else "model"
    return [types.Content(role=google_role, parts=[types.Part.from_text(text=str(content))])]


def build_assistant_message(response: LLMResponse) -> dict:
    """Build a normalized assistant message dict from an LLMResponse (Anthropic-style format)."""
    content = []
    if response.content:
        content.append({"type": "text", "text": response.content})
    for tc in response.tool_calls:
        content.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
    return {"role": "assistant", "content": content}


def build_tool_results_message(tool_calls_with_results: list[tuple[ToolCall, str]], tool_schema=None) -> dict:
    """Build a normalized tool-results message dict (Anthropic-style format)."""
    content = []
    for tc, result in tool_calls_with_results:
        entry = {
            "type": "tool_result",
            "tool_use_id": tc.id,
            "content": result,
        }
        content.append(entry)
    return {"role": "user", "content": content}
