"""Optional native SDK checks; no real model is used."""

from __future__ import annotations

import asyncio
import sys

import pytest


@pytest.mark.skipif(sys.platform == "win32", reason="The pinned Verifiers SDK imports POSIX fcntl.")
def test_native_taskset_constructs_tool_and_grades_fixture():
    pytest.importorskip("verifiers.v1")
    from agonist_bench import AgonistTaskset
    from agonist_bench.taskset import AgonistConfig, AgonistTask
    from agonist_bench.tool_server import WorkerToolset

    config = AgonistConfig(episodes_per_project=1)
    taskset = AgonistTaskset(config)
    tasks = taskset.load()
    assert len(tasks) == 8
    assert len({t.data.id for t in tasks}) == 8
    tools = AgonistTask.toolsets(config.task)
    assert len(tools) == 1 and isinstance(tools[0], WorkerToolset)
    tool = tools[0]
    asyncio.run(tool.setup_task(tasks[0].data))
    result = tool.ask_worker("Find the active record, not a neighboring record.")
    assert result["status"] == "fixture"
    assert tool.state.calls == 1
