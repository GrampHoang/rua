import asyncio
import io
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from hebbian_rua.client.contract.server_api import (
    AgentHistoryEvent,
    Job,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobOperator,
    JobStep,
    JobTraceContext,
    OperatorRole,
    RuntimeFailure,
)
from hebbian_rua.client.rua_client import RuaClient
from hebbian_rua.history_archive import (
    HistoryArchiveError,
    export_history,
    history_command,
    merge_history,
    query_history,
)
from tests.fixture_server import (
    CONTROL_GROUP,
    robot_history_database,
    server_process,
    wait_until_server_live,
)


def test_archive_trace_links_events_only_to_the_submitting_robot(
    tmp_path: Path,
) -> None:
    source = tmp_path / "recordings"
    source.mkdir()
    with closing(sqlite3.connect(source / "history.sqlite3")) as history:
        history.executescript(
            """
            CREATE TABLE job_submissions (run_id TEXT PRIMARY KEY, robot_id TEXT);
            CREATE TABLE job_events (run_id TEXT, kind TEXT, payload TEXT);
            CREATE TABLE agent_events (
                sequence INTEGER PRIMARY KEY, event_id TEXT, task_id TEXT, robot_id TEXT, payload TEXT
            );
            INSERT INTO job_submissions VALUES ('first', 'a'), ('second', 'b'), ('local', NULL);
            INSERT INTO job_events SELECT run_id, 'submitted',
                '{"trace_context":{"task_id":"pick","turn_id":"t","tool_call_id":"call"}}'
                FROM job_submissions;
            INSERT INTO agent_events (event_id, task_id, robot_id, payload) VALUES
                ('turn', 'pick', 'a', '{"event":{"kind":"model_turn","turn_id":"t"}}'),
                ('result', 'pick', 'a', '{"event":{"kind":"tool_result","turn_id":"t","tool_call_id":"call"}}'),
                ('outcome', 'pick', 'a', '{"event":{"kind":"task_finished"}}'),
                ('app', 'pick', NULL, '{"event":{"kind":"app_tool_call","tool_call_id":"call"}}');
            """
        )

    archive = tmp_path / "export"
    export_history(source, archive)
    with closing(sqlite3.connect(archive / "history.sqlite3")) as exported:
        traces = exported.execute(
            """
            SELECT run_id, model_event_id, tool_result_event_id, app_tool_call_event_id,
                   task_outcome_event_id, capture
            FROM history_archive_job_trace ORDER BY run_id
            """
        ).fetchall()
    assert traces == [
        ("first", "turn", "result", None, "outcome", "linked"),
        ("local", None, None, "app", None, "linked"),
        ("second", None, None, None, None, "partial"),
    ]


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("snapshots", ["export", "legacy", "overlap"])
def test_merged_traces_keep_unidentified_robots_separate(
    tmp_path: Path, *, reverse: bool, snapshots: str
) -> None:
    archives = []
    for run_id in ("local", "other"):
        source = tmp_path / run_id
        source.mkdir()
        with closing(sqlite3.connect(source / "history.sqlite3")) as history:
            history.executescript(
                """
                CREATE TABLE job_submissions (
                    run_id TEXT PRIMARY KEY, server_instance_id TEXT,
                    submitted_unix_nano TEXT, robot_id TEXT, session_id TEXT
                );
                CREATE TABLE job_events (
                    sequence INTEGER PRIMARY KEY, run_id TEXT, received_unix_nano TEXT,
                    kind TEXT, payload TEXT
                );
                CREATE TABLE agent_events (
                    sequence INTEGER PRIMARY KEY, event_id TEXT UNIQUE, task_id TEXT,
                    received_unix_nano TEXT, robot_id TEXT, session_id TEXT, payload TEXT
                );
                """
            )
            history.execute(
                "INSERT INTO job_submissions VALUES (?, ?, '1', NULL, NULL)",
                (run_id, run_id),
            )
            history.execute(
                """
                INSERT INTO job_events VALUES (1, ?, '1', 'submitted',
                    '{"trace_context":{"task_id":"pick","turn_id":"t","tool_call_id":"call"}}')
                """,
                (run_id,),
            )
            if run_id == "local":
                if snapshots == "overlap":
                    history.commit()
                    early = tmp_path / "before-agent-events"
                    export_history(source, early)
                    archives.append(early)
                history.execute(
                    """
                    INSERT INTO agent_events VALUES
                        (1, 'turn', 'pick', '1', NULL, NULL, '{"event":{"kind":"model_turn","turn_id":"t"}}'),
                        (2, 'result', 'pick', '2', NULL, NULL, '{"event":{"kind":"tool_result","turn_id":"t","tool_call_id":"call"}}'),
                        (3, 'app', 'pick', '3', NULL, NULL, '{"event":{"kind":"app_tool_call","tool_call_id":"call"}}'),
                        (4, 'outcome', 'pick', '4', NULL, NULL, '{"event":{"kind":"task_finished"}}')
                    """
                )
            history.commit()
        # WHY: Older snapshots have only the original history tables for trace lookup.
        if snapshots == "legacy":
            archives.append(source)
        else:
            archive = tmp_path / f"{run_id}-archive"
            export_history(source, archive)
            archives.append(archive)

    merged = tmp_path / "merged"
    ordered = archives[::-1] if reverse else archives
    merge_history(ordered, merged)
    combined = tmp_path / "combined"
    merge_history([ordered[0], merged] if reverse else [merged, ordered[0]], combined)

    for directory in (merged, combined):
        with closing(sqlite3.connect(directory / "history.sqlite3")) as history:
            traces = history.execute(
                """
                SELECT run_id, model_event_id, tool_result_event_id, app_tool_call_event_id,
                       task_outcome_event_id, capture
                FROM history_archive_job_trace ORDER BY run_id
                """
            ).fetchall()
        assert traces == [
            ("local", "turn", "result", "app", "outcome", "linked"),
            ("other", None, None, None, None, "partial"),
        ]


def test_archives_merge_two_robots_and_reconstruct_a_model_decision(
    server_binary: Path, tmp_path: Path
) -> None:
    async def capture_run(server: str, *, manual: bool) -> str:
        async with RuaClient(server) as client, client.session(record=False):
            assert (await client.control_group(CONTROL_GROUP).enable()).completed
            trace = JobTraceContext(task_id="pick", turn_id="turn", tool_call_id="tool")

            async def save_event(event_id: str, event: dict[str, object]) -> None:
                await client.record_agent_history_event(
                    AgentHistoryEvent.model_validate(
                        {
                            "event_id": event_id,
                            "task_id": trace.task_id,
                            "occurred_unix_nano": str(time.time_ns()),
                            "event": event,
                        }
                    )
                )

            joints = (await client.control_group(CONTROL_GROUP).state()).measured_joints
            if not manual:
                await save_event(
                    "turn-event",
                    {
                        "kind": "model_turn",
                        "provider": "example",
                        "model": "robot-model",
                        "turn_id": trace.turn_id,
                        "input": {"observed_joints": joints},
                        "settings": {},
                        "output": {},
                        "reasoning_summary": "Hold the inspected pose",
                        "tool_calls": [
                            {
                                "tool_call_id": trace.tool_call_id,
                                "name": "run_job",
                                "arguments": {"joints": joints},
                            }
                        ],
                    },
                )

            execution = await client.start_job_execution(
                Job(
                    steps=[
                        JobStep(
                            control_groups={
                                CONTROL_GROUP: JobMove(
                                    goal=JobJointsGoal(joints=joints)
                                )
                            }
                        )
                    ]
                ),
                demonstration_label="hold pose demonstration" if manual else None,
                operator=JobOperator(
                    holder=OperatorRole.manual if manual else OperatorRole.agent,
                    label="archive test",
                ),
                trace_context=None if manual else trace,
                purpose="Verify job execution",
            )
            run = await execution.wait()
            assert run.phase.state == "completed"

            if not manual:
                await save_event(
                    "tool-event",
                    {
                        "kind": "tool_result",
                        "tool_call_id": trace.tool_call_id,
                        "turn_id": trace.turn_id,
                        "result": {"run_id": run.id},
                    },
                )
                await save_event(
                    "finished-event", {"kind": "task_finished", "outcome": "succeeded"}
                )
            return run.id

    archives: list[Path] = []
    run_ids: list[str] = []
    for robot in ("agent", "manual"):
        recordings = tmp_path / f"{robot}-recordings"
        archive = tmp_path / f"{robot}-archive"
        with server_process(server_binary, recordings_directory=recordings) as server:
            server = server.http_server()
            wait_until_server_live(server)
            run_ids.append(asyncio.run(capture_run(server, manual=robot == "manual")))
            export_history(recordings, archive)
        archives.append(archive)

    # WHY: An archive from an older release keeps its own view definition, which
    # the merged archive must replace.
    with closing(sqlite3.connect(archives[0] / "history.sqlite3")) as older:
        older.executescript(
            "DROP VIEW history_archive_job_trace;"
            "CREATE VIEW history_archive_job_trace AS SELECT run_id FROM job_events;"
        )
    merged = tmp_path / "merged"
    merge_history([*archives, archives[0]], merged)

    def records(statement: str) -> list[dict[str, object]]:
        output = io.StringIO()
        query_history(merged, statement, output)
        return [json.loads(line) for line in output.getvalue().splitlines()]

    sources = records("SELECT DISTINCT server_instance_id FROM job_submissions")
    assert len(sources) == 2
    indexed_jobs = records(
        """
        SELECT events.run_id FROM job_event_text
        JOIN job_events events ON events.sequence = job_event_text.rowid
        WHERE job_event_text MATCH '"Verify job execution"'
        """
    )
    assert {job["run_id"] for job in indexed_jobs} == set(run_ids)
    (decision,) = records(
        """
        SELECT trace.run_id, trace.capture, turn.payload -> '$.event.input' AS observation,
               state.payload ->> '$.phase.state' AS job_outcome,
               result.payload ->> '$.event.result.run_id' AS tool_run_id,
               outcome.payload ->> '$.event.outcome' AS task_outcome
        FROM history_archive_job_trace trace
        JOIN agent_events turn ON turn.event_id = trace.model_event_id
        JOIN agent_events result ON result.event_id = trace.tool_result_event_id
        JOIN agent_events outcome ON outcome.event_id = trace.task_outcome_event_id
        JOIN job_events state ON state.run_id = trace.run_id
        WHERE state.kind = 'run_state' AND state.payload ->> '$.phase.state' = 'completed'
        """
    )
    assert decision["run_id"] == decision["tool_run_id"] == run_ids[0]
    assert decision["job_outcome"] == "completed"
    assert decision["task_outcome"] == "succeeded"
    assert decision["capture"] == "linked"
    observation = decision["observation"]
    assert isinstance(observation, str)
    assert json.loads(observation)["observed_joints"]
    assert records(
        "SELECT run_id, capture FROM history_archive_job_trace WHERE operator = 'manual'"
    ) == [{"run_id": run_ids[1], "capture": "manual"}]
    assert records(
        """
        SELECT events.run_id FROM job_event_text
        JOIN job_events events ON events.sequence = job_event_text.rowid
        WHERE job_event_text MATCH '"hold pose demonstration"'
        """
    ) == [{"run_id": run_ids[1]}]
    assert records("SELECT count(*) AS events FROM agent_events") == [{"events": 3}]


def test_a_history_write_failure_stops_the_job_before_its_next_step(
    server_binary: Path, tmp_path: Path
) -> None:
    recordings = tmp_path / "recordings"

    async def exercise(url: str) -> None:
        async with RuaClient(url) as client, client.session(record=False):
            assert (await client.control_group(CONTROL_GROUP).enable()).completed
            job = Job(
                steps=[
                    JobStep(
                        control_groups={CONTROL_GROUP: JobGripper(gripper_opening=0.85)}
                    ),
                    JobStep(
                        control_groups={CONTROL_GROUP: JobGripper(gripper_opening=0.1)}
                    ),
                ]
            )
            handle = await client.start_job_execution(
                job, purpose="Verify job execution"
            )
            run = await handle.wait()
            assert run.phase.state == "stopped"
            assert isinstance(run.phase.failure, RuntimeFailure)
            assert run.phase.failure.detail == "Job history is unavailable"
            assert len(run.steps) == 1
            opening = (
                await client.control_group(CONTROL_GROUP).state()
            ).gripper_opening
            assert opening is not None
            assert opening > 0.5

            history = await client.inspect_execution_trace(run.id)
            assert history.run == run

    with server_process(server_binary, recordings_directory=recordings) as server:
        url = server.http_server()
        wait_until_server_live(url)
        with closing(sqlite3.connect(robot_history_database(recordings))) as history:
            history.executescript(
                """
                CREATE TRIGGER refuse_step_checkpoint BEFORE INSERT ON job_events
                WHEN NEW.kind = 'run_state'
                     AND NEW.payload ->> '$.phase.state' = 'preparing'
                     AND json_array_length(NEW.payload, '$.steps') > 0
                BEGIN
                    SELECT RAISE(ABORT, 'step checkpoint unavailable');
                END;
                """
            )
        asyncio.run(exercise(url))


def _history_archive(tmp_path: Path) -> Path:
    archive = tmp_path / "archive"
    archive.mkdir()
    with closing(sqlite3.connect(archive / "history.sqlite3")):
        pass
    return archive


def _query_records(archive: Path, statement: str) -> list[object]:
    output = io.StringIO()
    query_history(archive, statement, output)
    return [json.loads(line) for line in output.getvalue().splitlines()]


def _insert_robots(archive: Path) -> None:
    with closing(sqlite3.connect(archive / "history.sqlite3")) as history:
        history.execute("CREATE TABLE robots (id TEXT NOT NULL, name TEXT NOT NULL)")
        history.executemany(
            "INSERT INTO robots VALUES (?, ?)",
            [("robot-a", "alpha"), ("robot-b", "beta")],
        )
        history.commit()


def test_history_query_preserves_case_differing_column_names(tmp_path: Path) -> None:
    archive = _history_archive(tmp_path)
    statement = "SELECT 'robot-a' AS id, 'robot-b' AS ID"
    expected = [{"id": "robot-a", "ID": "robot-b"}]
    assert _query_records(archive, statement) == expected

    output = io.StringIO()
    history_command(["query", str(archive), statement], output)
    assert [json.loads(line) for line in output.getvalue().splitlines()] == expected


def test_history_query_keeps_distinct_aliases_numbers_and_nulls(
    tmp_path: Path,
) -> None:
    archive = _history_archive(tmp_path)
    assert _query_records(archive, "SELECT 7 AS n, 1.5 AS f, NULL AS z") == [
        {"n": 7, "f": 1.5, "z": None}
    ]


def test_history_query_writes_one_json_object_per_row(tmp_path: Path) -> None:
    archive = _history_archive(tmp_path)
    _insert_robots(archive)
    assert _query_records(archive, "SELECT id, name FROM robots ORDER BY id") == [
        {"id": "robot-a", "name": "alpha"},
        {"id": "robot-b", "name": "beta"},
    ]


def test_history_query_writes_nothing_for_empty_results(tmp_path: Path) -> None:
    archive = _history_archive(tmp_path)
    output = io.StringIO()
    query_history(archive, "SELECT 1 AS n WHERE 0", output)
    assert output.getvalue() == ""


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT 'a' AS id, 'b' AS id",
        "SELECT 'a' AS id, 'b' AS id WHERE 0",
        "SELECT id, id FROM robots",
    ],
)
def test_history_query_rejects_duplicate_column_names_before_json(
    tmp_path: Path, statement: str
) -> None:
    archive = _history_archive(tmp_path)
    _insert_robots(archive)
    output = io.StringIO()
    with pytest.raises(HistoryArchiveError, match="distinct SQL aliases"):
        query_history(archive, statement, output)
    assert output.getvalue() == ""


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT 'a' AS id, 'b' AS id",
        "SELECT 'a' AS id, 'b' AS id WHERE 0",
        "SELECT id, id FROM robots",
    ],
)
def test_history_command_rejects_duplicate_column_names(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    statement: str,
) -> None:
    archive = _history_archive(tmp_path)
    _insert_robots(archive)
    output = io.StringIO()
    with pytest.raises(SystemExit) as raised:
        history_command(["query", str(archive), statement], output)
    assert raised.value.code == 1
    assert output.getvalue() == ""
    assert "distinct SQL aliases" in capsys.readouterr().err


def test_history_query_rejects_writes(tmp_path: Path) -> None:
    archive = _history_archive(tmp_path)
    output = io.StringIO()
    with pytest.raises(sqlite3.Error):
        query_history(archive, "CREATE TABLE written (value TEXT)", output)
    assert output.getvalue() == ""
    with closing(sqlite3.connect(archive / "history.sqlite3")) as history:
        tables = history.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table' AND name = 'written'"
        ).fetchall()
    assert tables == []

    with pytest.raises(SystemExit) as raised:
        history_command(
            ["query", str(archive), "CREATE TABLE written (value TEXT)"], output
        )
    assert raised.value.code != 0
    assert output.getvalue() == ""
    with closing(sqlite3.connect(archive / "history.sqlite3")) as history:
        tables = history.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table' AND name = 'written'"
        ).fetchall()
    assert tables == []
