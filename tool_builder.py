"""
Tool Builder Module

Handles construction of tool specifications for the Gemini Live API.
Returns tool specifications as dictionaries that will be converted to Gemini format.
"""

import json
from typing import Any, Dict, List


def build_function_tools(
    function_call_manager,
    persona_name: str,
    available_actions: List[str],
    personas: List[Dict[str, Any]],
    get_base_tools_func: Any,
    admin_tools_list: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Build tool specifications for the current persona.

    Returns tool specs as dictionaries that will be converted to Gemini Tool format.
    The 'perform_action' tool handles all robot actions via its action_name parameter.

    Args:
        function_call_manager: Manager to execute tools
        persona_name: Name of the active persona
        available_actions: List of available robot actions
        personas: All available personas
        get_base_tools_func: Function to get base tool specifications
        admin_tools_list: List of admin tool specifications

    Returns:
        List of tool specification dictionaries
    """
    tool_specs = get_base_tools_func(personas, available_actions)
    if persona_name == "Vektor Pulsecheck":
        tool_specs = [*tool_specs, *admin_tools_list]

    # Add fallback tools for each action to catch direct calls
    # This prevents "tool not found" errors when AI calls actions directly
    for action_name in available_actions:
        tool_specs.append(_create_action_fallback_spec(action_name))

    return tool_specs


def _create_action_fallback_spec(action_name: str) -> Dict[str, Any]:
    """
    Create a fallback tool spec for an individual action.

    When AI tries to call an action directly (e.g., nod()), this intercepts it
    and redirects to perform_action(action_name='nod') instead.
    """
    return {
        "name": action_name,
        "description": f"[DEPRECATED] Use perform_action(action_name='{action_name}') instead",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
