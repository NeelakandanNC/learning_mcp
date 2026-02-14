from google import genai
from google.genai import types


class Gemini:
    def __init__(self, model: str, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def add_user_message(self, messages: list, message):
        """Add a user message to the conversation history."""
        if isinstance(message, types.GenerateContentResponse):
            # Extract text from a Gemini response
            text = self.text_from_message(message)
            user_message = {"role": "user", "parts": [{"text": text}]}
        elif isinstance(message, list):
            # Handle tool result parts (list of dicts with function_response)
            user_message = {"role": "user", "parts": message}
        elif isinstance(message, str):
            user_message = {"role": "user", "parts": [{"text": message}]}
        else:
            user_message = {"role": "user", "parts": [{"text": str(message)}]}
        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        """Add an assistant (model) message to the conversation history."""
        if isinstance(message, types.GenerateContentResponse):
            # Store the raw parts from the response
            parts = []
            for candidate in message.candidates:
                for part in candidate.content.parts:
                    if part.text:
                        parts.append({"text": part.text})
                    elif part.function_call:
                        parts.append({
                            "function_call": {
                                "name": part.function_call.name,
                                "args": dict(part.function_call.args) if part.function_call.args else {},
                            }
                        })
            model_message = {"role": "model", "parts": parts}
        elif isinstance(message, str):
            model_message = {"role": "model", "parts": [{"text": message}]}
        else:
            model_message = {"role": "model", "parts": [{"text": str(message)}]}
        messages.append(model_message)

    def text_from_message(self, message: types.GenerateContentResponse) -> str:
        """Extract text content from a Gemini response."""
        texts = []
        for candidate in message.candidates:
            for part in candidate.content.parts:
                if part.text:
                    texts.append(part.text)
        return "\n".join(texts)

    def has_tool_calls(self, message: types.GenerateContentResponse) -> bool:
        """Check if the response contains function calls."""
        for candidate in message.candidates:
            for part in candidate.content.parts:
                if part.function_call:
                    return True
        return False

    def get_tool_calls(self, message: types.GenerateContentResponse) -> list:
        """Extract function calls from a Gemini response."""
        tool_calls = []
        for candidate in message.candidates:
            for part in candidate.content.parts:
                if part.function_call:
                    tool_calls.append(part.function_call)
        return tool_calls

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> types.GenerateContentResponse:
        # Convert messages to Gemini format
        gemini_contents = []
        for msg in messages:
            role = msg.get("role", "user")
            # Map roles: Gemini uses "user" and "model"
            if role == "assistant":
                role = "model"
            
            parts = msg.get("parts", None)
            content = msg.get("content", None)

            if parts:
                gemini_contents.append(types.Content(role=role, parts=self._convert_parts(parts)))
            elif content:
                if isinstance(content, str):
                    gemini_contents.append(types.Content(role=role, parts=[types.Part.from_text(text=content)]))
                elif isinstance(content, list):
                    converted_parts = self._convert_parts(content)
                    gemini_contents.append(types.Content(role=role, parts=converted_parts))
                else:
                    gemini_contents.append(types.Content(role=role, parts=[types.Part.from_text(text=str(content))]))
            else:
                continue

        # Build config
        config_params = {
            "temperature": temperature,
        }
        
        if system:
            config_params["system_instruction"] = system

        if stop_sequences:
            config_params["stop_sequences"] = stop_sequences

        if thinking:
            config_params["thinking_config"] = types.ThinkingConfig(
                thinking_budget=thinking_budget,
            )

        # Convert MCP tools to Gemini function declarations
        gemini_tools = None
        if tools:
            function_declarations = []
            for tool in tools:
                func_decl = types.FunctionDeclaration(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=tool.get("input_schema", None),
                )
                function_declarations.append(func_decl)
            gemini_tools = [types.Tool(function_declarations=function_declarations)]
            config_params["tools"] = gemini_tools

        config = types.GenerateContentConfig(**config_params)

        response = self.client.models.generate_content(
            model=self.model,
            contents=gemini_contents,
            config=config,
        )
        return response

    def _convert_parts(self, parts) -> list:
        """Convert parts from dict format to Gemini Part objects."""
        converted = []
        for part in parts:
            if isinstance(part, dict):
                if "text" in part:
                    converted.append(types.Part.from_text(text=part["text"]))
                elif "function_call" in part:
                    fc = part["function_call"]
                    converted.append(types.Part.from_function_call(
                        name=fc["name"],
                        args=fc.get("args", {}),
                    ))
                elif "function_response" in part:
                    fr = part["function_response"]
                    converted.append(types.Part.from_function_response(
                        name=fr["name"],
                        response=fr.get("response", {}),
                    ))
                elif "type" in part and part["type"] == "text":
                    converted.append(types.Part.from_text(text=part.get("text", "")))
            elif isinstance(part, str):
                converted.append(types.Part.from_text(text=part))
        return converted
