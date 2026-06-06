import json
import inspect
from typing import List, Dict, Any, Callable

class ToolEngine:
    """
    Engine for tool-calling and internal thinking logic within CFN.
    """

    def __init__(self):
        self.tools: Dict[str, Callable] = {}
        self.tool_metadata: List[Dict[str, Any]] = []

    def register_tool(self, func: Callable):
        """Register a Python function as a tool."""
        name = func.__name__
        doc = func.__doc__ or "No description provided."
        params = inspect.signature(func).parameters
        
        properties = {}
        required = []
        for p_name, p in params.items():
            properties[p_name] = {"type": "string"} # Simplified for reference
            if p.default == inspect.Parameter.empty:
                required.append(p_name)
        
        self.tools[name] = func
        self.tool_metadata.append({
            "type": "function",
            "function": {
                "name": name,
                "description": doc,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        })

    def execute_tool(self, name: str, arguments: str) -> str:
        """Execute a tool by name with JSON arguments."""
        if name not in self.tools:
            return f"Error: Tool '{name}' not found."
        
        try:
            args = json.loads(arguments)
            result = self.tools[name](**args)
            return str(result)
        except Exception as e:
            return f"Error executing tool '{name}': {e}"

    def think(self, prompt: str, graph_context: str) -> str:
        """
        Simulate internal thinking process using <think> tags.
        This process traverses the concept graph and plans the response.
        """
        thoughts = [
            f"Analyzing prompt: '{prompt}'",
            f"Accessing concept graph context...",
            f"Detected key concepts: {graph_context}",
            "Synthesizing symbolic relationships...",
            "Constructing semantic plan for response..."
        ]
        return f"<think>\n" + "\n".join(thoughts) + "\n</think>"
