"""Test for tool parser fix."""

import json
from langchain_core.messages.tool import default_tool_parser, default_tool_chunk_parser


def test_default_tool_parser_malformed_function():
    """Test that default_tool_parser handles malformed function dicts gracefully."""
    
    # Case 1: function value is None
    raw = [{"function": None, "id": "call_1"}]
    tool_calls, invalid_tool_calls = default_tool_parser(raw)
    assert len(tool_calls) == 0
    assert len(invalid_tool_calls) == 1
    assert invalid_tool_calls[0].get('error') == "Tool call function must be a dict"
    
    # Case 2: function dict missing keys
    raw = [{"function": {}, "id": "call_1"}]
    tool_calls, invalid_tool_calls = default_tool_parser(raw)
    assert len(tool_calls) == 0
    assert len(invalid_tool_calls) == 1
    assert invalid_tool_calls[0].get('error') == "Missing function name"
    
    # Case 3: One malformed call drops ALL valid calls
    raw = [
        {"function": None, "id": "bad"},
        {"function": {"name": "good_tool", "arguments": "{\"a\": 1}"}, "id": "good"},
    ]
    tool_calls, invalid_tool_calls = default_tool_parser(raw)
    assert len(tool_calls) == 1  # Should parse valid calls
    assert len(invalid_tool_calls) == 1  # Should capture invalid calls
    assert tool_calls[0].get('name') == "good_tool"
    assert tool_calls[0].get('args') == {"a": 1}
    assert invalid_tool_calls[0].get('error') == "Tool call function must be a dict"


def test_default_tool_chunk_parser_malformed_function():
    """Test that default_tool_chunk_parser handles malformed function dicts gracefully."""
    
    # Case 1: function value is None
    raw = [{"function": None, "id": "call_1"}]
    tool_call_chunks = default_tool_chunk_parser(raw)
    assert len(tool_call_chunks) == 0  # Should skip malformed calls
    
    # Case 2: function dict missing keys
    raw = [{"function": {}, "id": "call_1"}]
    tool_call_chunks = default_tool_chunk_parser(raw)
    assert len(tool_call_chunks) == 0  # Should skip malformed calls
    
    # Case 3: Valid calls should still work
    raw = [
        {"function": {"name": "good_tool", "arguments": "{\"a\": 1}"}, "id": "good"},
        {"function": None, "id": "bad"},
    ]
    tool_call_chunks = default_tool_chunk_parser(raw)
    assert len(tool_call_chunks) == 1  # Should parse valid calls
    assert tool_call_chunks[0].get('name') == "good_tool"


if __name__ == "__main__":
    test_default_tool_parser_malformed_function()
    test_default_tool_chunk_parser_malformed_function()
    print("✅ All tests passed!")