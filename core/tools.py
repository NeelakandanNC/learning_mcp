import json
from typing import Optional, List
from mcp.types import CallToolResult, Tool, TextContent
from mcp_client import MCPClient
from google.genai import types as genai_types


class ToolManager:
    @classmethod
    async def get_all_tools(cls, clients: dict[str, MCPClient]) -> list[Tool]:
        """Gets all tools from the provided clients."""
        tools = []
        for client in clients.values():
            tool_models = await client.list_tools()
            tools += [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.inputSchema,
                }
                for t in tool_models
            ]
        return tools

    @classmethod
    async def _find_client_with_tool(
        cls, clients: list[MCPClient], tool_name: str
    ) -> Optional[MCPClient]:
        """Finds the first client that has the specified tool."""
        for client in clients:
            tools = await client.list_tools()
            tool = next((t for t in tools if t.name == tool_name), None)
            if tool:
                return client
        return None

    @classmethod
    def _build_function_response_part(
        cls,
        function_name: str,
        result: dict,
    ) -> dict:
        """Builds a function response part for Gemini."""
        return {
            "function_response": {
                "name": function_name,
                "response": result,
            }
        }

    @classmethod
    async def execute_tool_requests(
        cls, clients: dict[str, MCPClient], message: genai_types.GenerateContentResponse
    ) -> list[dict]:
        """Executes a list of tool requests against the provided clients."""
        # Extract function calls from the Gemini response
        function_calls = []
        for candidate in message.candidates:
            for part in candidate.content.parts:
                if part.function_call:
                    function_calls.append(part.function_call)

        function_response_parts: list[dict] = []
        for function_call in function_calls:
            tool_name = function_call.name
            tool_input = dict(function_call.args) if function_call.args else {}

            client = await cls._find_client_with_tool(
                list(clients.values()), tool_name
            )

            if not client:
                response_part = cls._build_function_response_part(
                    tool_name, {"error": "Could not find that tool"}
                )
                function_response_parts.append(response_part)
                continue

            tool_output = None
            try:
                tool_output: CallToolResult | None = await client.call_tool(
                    tool_name, tool_input
                )
                items = []
                if tool_output:
                    items = tool_output.content
                content_list = [
                    item.text for item in items if isinstance(item, TextContent)
                ]
                content_json = json.dumps(content_list)

                is_error = tool_output and tool_output.isError
                result = {"error": content_json} if is_error else {"result": content_json}

                response_part = cls._build_function_response_part(
                    tool_name, result
                )
            except Exception as e:
                error_message = f"Error executing tool '{tool_name}': {e}"
                print(error_message)
                response_part = cls._build_function_response_part(
                    tool_name, {"error": error_message}
                )

            function_response_parts.append(response_part)
        return function_response_parts
