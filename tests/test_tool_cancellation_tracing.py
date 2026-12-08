"""Cancellation marks the function span without describing the tool's outcome."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import pytest
from openai.types.responses import ResponseApplyPatchToolCall, ResponseCustomToolCall
from openai.types.responses.response_computer_tool_call import (
    ActionScreenshot,
    ResponseComputerToolCall,
)

from agents import Agent, ApplyPatchTool, ComputerTool, CustomTool, RunConfig, Runner, ShellTool
from agents.decorators import tool
from agents.testing import ScriptedModel, function_call
from agents.tracing import Span, get_current_span

from .model_test_helpers import get_exact_output_stream_step
from .test_computer_tool_lifecycle import FakeComputer
from .test_tool_custom_data import RecordingEditor
from .testing_processor import SPAN_PROCESSOR_TESTING
from .utils.hitl import make_shell_call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("streaming", "existing_error"),
    [(False, None), (True, None), (False, {"message": "Earlier error", "data": None})],
    ids=["run", "stream", "earlier-error"],
)
async def test_function_span_cancellation(
    monkeypatch: pytest.MonkeyPatch, streaming: bool, existing_error: Any
) -> None:
    started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    ended = {name: asyncio.Event() for name in ("active", "completed")}
    snapshots: list[dict[str, Any]] = []
    original = SPAN_PROCESSOR_TESTING.on_span_end

    def on_span_end(span: Span[Any]) -> None:
        original(span)
        snapshots.append(span.export())
        if span.span_data.type == "function":
            ended[span.span_data.name].set()

    monkeypatch.setattr(SPAN_PROCESSOR_TESTING, "on_span_end", on_span_end)

    @tool
    async def active(value: str) -> str:
        if existing_error is not None:
            span = get_current_span()
            assert span is not None
            span.set_error(existing_error)
        started.set()
        try:
            await release.wait()
            return value
        finally:
            finished.set()

    @tool
    async def completed() -> None:
        return None

    model = ScriptedModel(
        [
            [
                function_call("active", {"value": "private-input"}, call_id="active"),
                function_call("completed", {}, call_id="completed"),
            ]
        ]
    )
    agent = Agent(name="cancellation", tools=[active, completed], model=model)
    config = RunConfig(trace_include_sensitive_data=not streaming)
    result = Runner.run_streamed(agent, "go", run_config=config) if streaming else None

    async def run() -> None:
        if result is None:
            await Runner.run(agent, "go", run_config=config)
        else:
            async for _ in result.stream_events():
                pass

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.wait_for(ended["completed"].wait(), 2)
        if result is None:
            task.cancel("private-cancellation")
            with pytest.raises(asyncio.CancelledError) as caught:
                await asyncio.wait_for(task, 2)
            # Cancellation messages propagate to awaiters starting in Python 3.11.
            if sys.version_info >= (3, 11):
                assert caught.value.args == ("private-cancellation",)
        else:
            result.cancel(mode="immediate")
            await asyncio.wait_for(task, 2)
            assert result.is_complete
        await asyncio.wait_for(ended["active"].wait(), 2)

        functions = {
            s["span_data"]["name"]: s for s in snapshots if s["span_data"]["type"] == "function"
        }
        assert set(functions) == {"active", "completed"}
        active_span, completed_span = functions["active"], functions["completed"]
        assert active_span["error"] == (
            existing_error or {"message": "Function span cancelled", "data": None}
        )
        assert completed_span["error"] is None
        assert active_span["id"] != completed_span["id"]
        assert active_span["parent_id"] == completed_span["parent_id"]
        assert active_span["span_data"]["output"] is completed_span["span_data"]["output"] is None
        assert active_span["span_data"]["input"] == (
            '{"value":"private-input"}' if not streaming else None
        )
        assert all(s["error"] is None for s in snapshots if s["span_data"]["type"] != "function")
    finally:
        release.set()
        if result is not None:
            result.cancel(mode="immediate")
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if result is not None and result.run_loop_task is not None:
            await asyncio.gather(result.run_loop_task, return_exceptions=True)
        if started.is_set():
            await asyncio.wait_for(finished.wait(), 2)
            await asyncio.wait_for(ended["active"].wait(), 2)


def _blocking_native_tool(
    kind: str, started: asyncio.Event, release: asyncio.Event
) -> tuple[Any, Any]:
    """Build a computer, shell, custom or apply_patch tool that blocks until released."""

    async def block(*_args: Any) -> str:
        started.set()
        await release.wait()
        return "done"

    if kind == "custom":
        tool = CustomTool(name="native", description="Synthetic native tool", on_invoke_tool=block)
        call: Any = ResponseCustomToolCall(
            type="custom_tool_call", name="native", call_id="native", input="synthetic"
        )
    elif kind == "shell":
        tool = ShellTool(executor=block)
        call = make_shell_call("native")
    elif kind == "patch":

        class Editor(RecordingEditor):
            async def update_file(self, operation: Any) -> Any:
                await block()
                return super().update_file(operation)

        tool = ApplyPatchTool(editor=Editor())
        call = ResponseApplyPatchToolCall(
            type="apply_patch_call",
            id="native",
            call_id="native",
            status="completed",
            operation={"type": "update_file", "path": "synthetic.txt", "diff": "-a\n+b\n"},
        )
    elif kind == "computer":

        class Computer(FakeComputer):
            def screenshot(self) -> Any:
                return block()

        tool = ComputerTool(computer=Computer())
        call = ResponseComputerToolCall(
            id="native",
            type="computer_call",
            action=ActionScreenshot(type="screenshot"),
            call_id="native",
            pending_safety_checks=[],
            status="completed",
        )
    else:
        raise ValueError(f"Unknown native tool kind: {kind}")
    return tool, call


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["run", "stream"])
@pytest.mark.parametrize("kind", ["computer", "shell", "custom", "patch"])
async def test_native_tool_span_cancellation(
    monkeypatch: pytest.MonkeyPatch, kind: str, streaming: bool
) -> None:
    """Computer, shell, custom and apply_patch spans are marked like function tool spans."""
    started, release = asyncio.Event(), asyncio.Event()
    ended = asyncio.Event()
    snapshots: list[dict[str, Any]] = []
    original = SPAN_PROCESSOR_TESTING.on_span_end

    def on_span_end(span: Span[Any]) -> None:
        original(span)
        snapshots.append(span.export())
        if span.span_data.type == "function":
            ended.set()

    monkeypatch.setattr(SPAN_PROCESSOR_TESTING, "on_span_end", on_span_end)

    tool, call = _blocking_native_tool(kind, started, release)
    calls = [call]
    model = ScriptedModel([get_exact_output_stream_step(calls) if streaming else calls])
    agent = Agent(name="cancellation", tools=[tool], model=model)
    result = Runner.run_streamed(agent, "go") if streaming else None

    async def run() -> None:
        if result is None:
            await Runner.run(agent, "go")
        else:
            async for _ in result.stream_events():
                pass

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(started.wait(), 2)
        if result is None:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        else:
            result.cancel(mode="immediate")
            await asyncio.wait_for(task, 2)
        await asyncio.wait_for(ended.wait(), 2)

        functions = [s for s in snapshots if s["span_data"]["type"] == "function"]
        assert len(functions) == 1
        assert functions[0]["error"] == {"message": "Function span cancelled", "data": None}
        assert functions[0]["span_data"]["output"] is None
    finally:
        release.set()
        if result is not None:
            result.cancel(mode="immediate")
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if result is not None and result.run_loop_task is not None:
            await asyncio.gather(result.run_loop_task, return_exceptions=True)
