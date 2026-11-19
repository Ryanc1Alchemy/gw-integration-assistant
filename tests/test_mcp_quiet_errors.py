"""The MCP server hides the library's "Error calling tool" log lines, unless asked to show them (G-27).

Refusals (an unknown claim, a repeated approval, an invalid draft) are expected and the app shows them as
plain messages, so those log lines in the terminal only look like failures.
"""

import logging

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from mcp_server import server as mcp_server
from ui import runtime


@pytest.fixture
def tool_logger():
    """The library's logger, put back exactly as it was after each test."""
    logger = logging.getLogger(mcp_server.TOOL_LOGGER)
    before = list(logger.filters)
    yield logger
    logger.filters[:] = before


def record(message: str) -> logging.LogRecord:
    return logging.LogRecord(
        mcp_server.TOOL_LOGGER, logging.ERROR, __file__, 1, message, None, None
    )


def passes(logger: logging.Logger, message: str) -> bool:
    return logger.filter(record(message))


def test_the_tool_refusal_lines_are_hidden_by_default(tool_logger) -> None:
    assert mcp_server.hide_expected_tool_errors({}) is True
    assert not passes(tool_logger, "Error calling tool 'get_claim'")


def test_every_other_log_line_still_shows(tool_logger) -> None:
    mcp_server.hide_expected_tool_errors({})
    assert passes(tool_logger, "Server started")
    assert passes(tool_logger, "Something else went wrong: Error calling tool")


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes "])
def test_show_tool_errors_turns_the_lines_back_on(tool_logger, value: str) -> None:
    assert mcp_server.hide_expected_tool_errors({"SHOW_TOOL_ERRORS": value}) is False
    assert passes(tool_logger, "Error calling tool 'get_claim'")


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_any_other_value_keeps_them_hidden(tool_logger, value: str) -> None:
    assert mcp_server.hide_expected_tool_errors({"SHOW_TOOL_ERRORS": value}) is True
    assert not passes(tool_logger, "Error calling tool 'get_claim'")


async def test_a_real_refused_tool_call_logs_nothing_when_hidden(
    tool_logger, caplog
) -> None:
    mcp = FastMCP("t")

    @mcp.tool
    def refuse() -> str:
        raise ToolError("nope")

    mcp_server.hide_expected_tool_errors({})
    with caplog.at_level(logging.DEBUG):
        async with Client(mcp) as client:
            with pytest.raises(ToolError):
                await client.call_tool(
                    "refuse", {}
                )  # the caller still gets the refusal
    assert "Error calling tool" not in caplog.text


async def test_the_same_refusal_is_logged_when_shown(tool_logger, caplog) -> None:
    """Proves the test above can fail: without the filter the library does log the line."""
    mcp = FastMCP("t")

    @mcp.tool
    def refuse() -> str:
        raise ToolError("nope")

    mcp_server.hide_expected_tool_errors({"SHOW_TOOL_ERRORS": "1"})
    with caplog.at_level(logging.DEBUG):
        async with Client(mcp) as client:
            with pytest.raises(ToolError):
                await client.call_tool("refuse", {})
    assert "Error calling tool" in caplog.text


def test_the_app_passes_the_setting_on_to_the_server() -> None:
    assert "SHOW_TOOL_ERRORS" in runtime.SERVER_NAMES
