"""One finished Harbor trial -> Langfuse: a trace that is an experiment item result, plus scores.

Langfuse builds an experiment run from observations that carry the experiment
attributes the Langfuse SDK's run_experiment sets (langfuse.experiment.*), so
nothing else has to be created: the trial's trace *is* the item's result.

    dataset       the trial's Harbor dataset (result.json "source"), or harbor/<job name>
    dataset item  one per task, id derived from dataset and task name (stable across jobs)
    experiment    one run per job, agent, model and dataset
    trace         the agent trajectory (harbor-atif2otel's conversion), root = AGENT span; each model call's
                  input is the conversation so far and its output the response with its tool calls
    scores        each numeric verifier reward on the trace's root observation, with the verifier's
                  test results as its comment
    usage, cost   per model call from the trajectory; the trial's totals on the root observation when
                  the trajectory records none (Goose, OpenHands SDK)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from opentelemetry.proto.common.v1.common_pb2 import AnyValue, ArrayValue, KeyValue
from opentelemetry.proto.resource.v1.resource_pb2 import Resource
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

from .client import LangfuseClient

NAMESPACE = uuid.UUID("9f3c7a52-6a7e-4f0e-9a43-5e2f7b6d0c11")
EXPERIMENT_ENVIRONMENT = "sdk-experiment"  # the environment of Langfuse SDK experiment traces
USAGE_PREFIXES = ("llm.token_count.", "llm.cost.", "gen_ai.usage.")
LLM_KINDS = {"LLM"}
TOOL_ARGUMENTS_LIMIT = 4000  # characters of one tool call's arguments in a model call's input and output
TOOL_RESULT_LIMIT = 2000  # characters of one tool result in a model call's input
TOOL_OUTPUT_LIMIT = 10000  # characters of a tool observation's output (the converter keeps 2,048 bytes)
USER_MESSAGE_LIMIT = 20000  # characters of one user or system message in a model call's input
COMMENT_LIMIT = 3000  # characters of verifier output on a score
MIN_TIME = 946_684_800 * 10**9  # 2000-01-01: an earlier span time means the trajectory had no timestamp

logger = logging.getLogger("harbor_langfuse")


@dataclass
class TrialExport:
    """What was sent for one trial."""

    trial: str
    task: str
    dataset: str
    item_id: str
    experiment_id: str
    experiment_name: str
    trace_id: str = ""  # empty for a trial that was only summarized, not sent
    root_observation_id: str = ""
    rewards: dict = field(default_factory=dict)
    error: str | None = None
    agent: str = ""
    model: str = ""


# ---------------------------------------------------------------- ids and names

def item_id_for(dataset: str, task: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"{dataset}\n{task}"))


def experiment_id_for(job_id: str, agent: str, model: str, dataset: str) -> str:
    # 16 hex characters, like the ids the Langfuse SDK gives experiment runs. A run belongs to one
    # dataset, so a job over several Harbor datasets gives one run per dataset.
    return hashlib.sha256(f"{job_id}\n{agent}\n{model}\n{dataset}".encode()).hexdigest()[:16]


def dataset_for(result: dict, job_name: str) -> str:
    source = (result.get("source") or "").split("@")[0]  # without the version: one dataset across versions
    if "/" in source:
        return source
    return f"harbor/{source or job_name}"


def short_model(model: str | None) -> str:
    return (model or "default").split("/")[-1]


# ---------------------------------------------------------------- spans

def _kv(key: str, value) -> KeyValue:
    if isinstance(value, bool):
        return KeyValue(key=key, value=AnyValue(bool_value=value))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return KeyValue(key=key, value=AnyValue(double_value=float(value)))
    if isinstance(value, (list, tuple)):
        return KeyValue(key=key, value=AnyValue(array_value=ArrayValue(values=[AnyValue(string_value=str(v)) for v in value])))
    return KeyValue(key=key, value=AnyValue(string_value=value if isinstance(value, str) else json.dumps(value, default=str)))


def _attr(span: Span, key: str) -> str | None:
    for a in span.attributes:
        if a.key == key:
            return a.value.string_value
    return None


def _set(span: Span, key: str, value) -> None:
    keep = [a for a in span.attributes if a.key != key]
    del span.attributes[:]
    span.attributes.extend(keep + [_kv(key, value)])


def _drop_usage(span: Span) -> None:
    """Agent and chain spans repeat the usage and cost of their model calls; Langfuse would count it twice."""
    keep = [a for a in span.attributes if not a.key.startswith(USAGE_PREFIXES)]
    del span.attributes[:]
    span.attributes.extend(keep)


def _nanos(ts: str | None) -> int:
    if not ts:
        return 0
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1e9)


def _trial_times(result: dict) -> tuple[int, int]:
    """When the agent ran, for spans the trajectory gives no time; now if the result has none either."""
    execution = result.get("agent_execution") or {}
    start = _nanos(execution.get("started_at") or result.get("started_at")) or time.time_ns()
    end = _nanos(execution.get("finished_at") or result.get("finished_at"))
    return start, max(start, end)


def _error_message(exc: dict, limit: int) -> str:
    return f"{exc.get('exception_type')}: {str(exc.get('exception_message') or '')}"[:limit]


def _fallback_spans(result: dict, trial: str) -> ResourceSpans:
    """A trial without a trajectory (it failed before or during the agent run): one root span."""
    trace_id = hashlib.sha256(trial.encode()).digest()[:16]
    span_id = hashlib.sha256(("root\n" + trial).encode()).digest()[:8]
    agent = (result.get("config") or {}).get("agent") or {}
    start, end = _trial_times(result)
    span = Span(trace_id=trace_id, span_id=span_id, name=agent.get("name") or "agent",
                start_time_unix_nano=start, end_time_unix_nano=end,
                attributes=[_kv("openinference.span.kind", "AGENT")])
    return ResourceSpans(resource=Resource(attributes=[_kv("service.name", "harbor")]),
                         scope_spans=[ScopeSpans(spans=[span])])


def trial_spans(trial_dir: Path, result: dict) -> ResourceSpans:
    traj_path = trial_dir / "agent" / "trajectory.json"
    if traj_path.exists():
        try:
            from harbor_atif2otel.convert import convert_trajectory

            rs = convert_trajectory(json.loads(traj_path.read_text()), trace_seed=trial_dir.name)
            if any(ss.spans for ss in rs.scope_spans):
                return rs
        except Exception as exc:  # noqa: BLE001 - an unreadable trajectory still gets a root span
            logger.warning("harbor-langfuse: could not convert %s, sending the trial without its trajectory: %r",
                           traj_path, exc)
    return _fallback_spans(result, trial_dir.name)


def _message_text(message) -> str:
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    try:
        from harbor_atif2otel.convert import _stringify_message

        return _stringify_message(message)
    except Exception:  # noqa: BLE001 - a newer converter without the helper
        return json.dumps(message, default=str)


_SECTION = re.compile(r"^\[(stdout|stderr)\]\n|^\[(metadata|error)\] ", re.MULTILINE)
_NO_INFORMATION = {"metadata": '{"noOutputExpected": false}'}


def clean_tool_output(text: str) -> str:
    """Drops what Harbor's Claude Code trajectories repeat after a tool's output.

    Such a result is the output, then "[stdout]" and "[stderr]" sections with the same text,
    and "[metadata] {...}". A [stdout] or [stderr] section is dropped only when the text above
    it already contains it, and the metadata only when it says nothing; [error] and other
    metadata stay."""
    if not isinstance(text, str):
        return text
    first = _SECTION.search(text)
    if first is None or first.start() == 0:
        return text
    head = text[: first.start()].rstrip("\n")
    marks = list(_SECTION.finditer(text, first.start()))
    kept = []
    for i, mark in enumerate(marks):
        name = mark.group(1) or mark.group(2)
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[mark.end():end].strip("\n")
        repeated = body.removesuffix("...[truncated]").strip()  # a repeat the converter cut off
        if name in ("stdout", "stderr") and repeated in head:
            continue
        if _NO_INFORMATION.get(name) == body.strip():
            continue
        kept.append(text[mark.start():end].strip("\n"))
    return "\n\n".join([head, *kept])


def _assistant_message(step: dict) -> dict | None:
    """A step's model response as a chat message: its text and the tools it called."""
    message = {"role": "assistant", "content": _message_text(step.get("message")) or None}
    tool_calls = []
    for call in step.get("tool_calls") or []:
        arguments = call.get("arguments")
        arguments = arguments if isinstance(arguments, str) else json.dumps(arguments, default=str)
        tool_calls.append({"id": call.get("tool_call_id"), "type": "function",
                           "function": {"name": call.get("function_name"),
                                        "arguments": arguments[:TOOL_ARGUMENTS_LIMIT]}})
    if tool_calls:
        message["tool_calls"] = tool_calls
    elif not message["content"]:
        return None
    return message


def _result_messages(step: dict, call_ids: set) -> list[dict]:
    """What the harness sent back after a step: tool results, or feedback such as a parse error."""
    out = []
    for result in (step.get("observation") or {}).get("results") or []:
        content = clean_tool_output(_message_text(result.get("content")))[:TOOL_RESULT_LIMIT]
        call_id = result.get("source_call_id")
        if call_id and call_id in call_ids:
            out.append({"role": "tool", "tool_call_id": call_id, "content": content})
        elif content:
            out.append({"role": "user", "content": content})
    return out


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 14] + "...[truncated]"


def tool_outputs(trajectory: dict, trace_seed: str) -> dict[bytes, str]:
    """Each tool call's result, cleaned of repeats and then cut, by the converter's span id for it.

    The converter cuts a result at 2,048 bytes before anything can be cleaned, so a repeated
    [stdout] section takes up half of what is kept."""
    from harbor_atif2otel.ids import sha256_span_id, sha256_trace_id, trajectory_span_seed

    base = trajectory_span_seed(trajectory, sha256_trace_id(trace_seed).hex())
    steps = trajectory.get("steps") or []
    active = [s for s in steps if not s.get("is_copied_context")] or steps
    results = {r.get("source_call_id"): r for s in active for r in (s.get("observation") or {}).get("results") or []
               if r.get("source_call_id")}
    outputs = {}
    for index, step in enumerate(active):
        if step.get("source") != "agent":
            continue
        for position, call in enumerate(step.get("tool_calls") or []):
            result = results.get(call.get("tool_call_id"))
            if result and result.get("content"):
                text = clean_tool_output(_message_text(result.get("content")))
                outputs[sha256_span_id(f"{base}:tool:{index}:{position}")] = _truncate(text, TOOL_OUTPUT_LIMIT)
    return outputs


def model_call_messages(trajectory: dict, trace_seed: str) -> dict[bytes, tuple[list[dict], dict]]:
    """Input and output of each model call, by the converter's span id for it.

    The converter gives each model call only the user's messages as input, and only the step's
    text as output. Langfuse links model calls into one conversation (the session transcript)
    when each call's input repeats the earlier turns, as a real model call's input does. So the
    input here is the conversation so far: user and system messages, every earlier response
    with its tool calls, and the tool results; the output is the response with its tool calls."""
    from harbor_atif2otel.ids import sha256_span_id, sha256_trace_id, trajectory_span_seed

    base = trajectory_span_seed(trajectory, sha256_trace_id(trace_seed).hex())
    steps = trajectory.get("steps") or []
    active = [s for s in steps if not s.get("is_copied_context")] or steps  # the converter's step indices
    history: list[dict] = []
    messages = {}
    for index, step in enumerate(active):
        source = step.get("source")
        if source in ("user", "system"):
            text = _message_text(step.get("message"))
            if text:
                history.append({"role": source, "content": text[:USER_MESSAGE_LIMIT]})
            continue
        if source != "agent":
            continue
        response = _assistant_message(step)
        if step.get("llm_call_count") != 0 and response is not None:
            messages[sha256_span_id(f"{base}:llm:{index}")] = (list(history), response)
        if response is not None:
            history.append(response)
        history.extend(_result_messages(step, {c.get("tool_call_id") for c in step.get("tool_calls") or []}))
    return messages


def _fill_model_call_messages(trial_dir: Path, spans: list[Span]) -> None:
    try:
        trajectory = json.loads((trial_dir / "agent" / "trajectory.json").read_text())
        messages = model_call_messages(trajectory, trial_dir.name)
        outputs = tool_outputs(trajectory, trial_dir.name)
    except Exception:  # noqa: BLE001 - no or unreadable trajectory, or a converter with other ids
        return
    for span in spans:
        if span.span_id in outputs and _attr(span, "openinference.span.kind") == "TOOL":
            _set(span, "output.value", outputs[span.span_id])
        if span.span_id in messages and _attr(span, "openinference.span.kind") in LLM_KINDS:
            history, response = messages[span.span_id]
            _set(span, "input.value", json.dumps(history))
            _set(span, "input.mime_type", "application/json")
            _set(span, "output.value", json.dumps(response))
            _set(span, "output.mime_type", "application/json")


# ---------------------------------------------------------------- one trial

def task_instruction(trial_dir: Path) -> str | None:
    """The task's instruction.md, from the task directory Harbor resolved for the trial."""
    try:
        from harbor.models.trial.config import TrialConfig

        config = TrialConfig.model_validate_json((trial_dir / "config.json").read_text())
        path = Path(config.task.get_local_path()) / "instruction.md"
        return path.read_text().strip() or None
    except Exception:  # noqa: BLE001 - fall back to the trajectory's first user message
        return None


def _has_usage(span: Span) -> bool:
    return any(a.key.startswith(USAGE_PREFIXES) for a in span.attributes)


def trial_usage(result: dict) -> dict:
    """The trial's token and cost totals from Harbor's agent result, as the converter's attributes."""
    agent = result.get("agent_result") or {}
    values = {"llm.token_count.prompt": agent.get("n_input_tokens"),
              "llm.token_count.completion": agent.get("n_output_tokens"),
              "llm.token_count.prompt_details.cache_read": agent.get("n_cache_tokens"),
              "llm.cost.total": agent.get("cost_usd")}
    out = {k: v for k, v in values.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if "llm.token_count.prompt" in out or "llm.token_count.completion" in out:
        out["llm.token_count.total"] = out.get("llm.token_count.prompt", 0) + out.get("llm.token_count.completion", 0)
    return out


def _test_name(name: str) -> str:
    return name.rsplit("::", 1)[-1]


def _failure_reason(test: dict) -> str:
    """The assertion message from a failed test's trace (pytest's E lines), else the report's message."""
    lines = [line.strip()[1:].strip() for line in str(test.get("trace") or "").splitlines() if line.strip().startswith("E ")]
    reason = next((line for line in lines if line), "") or str(test.get("message") or "")  # the assertion line
    return reason[:300]


def verifier_comment(trial_dir: Path) -> str | None:
    """What the verifier's tests found: a summary of its CTRF report, else the end of its output."""
    verifier = trial_dir / "verifier"
    try:
        report = json.loads((verifier / "ctrf.json").read_text())["results"]
        summary, tests = report.get("summary") or {}, report.get("tests") or []
        total = summary.get("tests", len(tests))
        passed = summary.get("passed", sum(1 for t in tests if t.get("status") == "passed"))
        lines = [f"{passed}/{total} tests passed."]
        failed = [t for t in tests if t.get("status") not in ("passed", "skipped")]
        if failed:
            lines.append("Failed:")
            lines += [f"- {_test_name(str(t.get('name')))}: {_failure_reason(t)}".rstrip(": ") for t in failed]
        return "\n".join(lines)[:COMMENT_LIMIT]
    except Exception:  # noqa: BLE001 - no or unreadable report: the end of the test output
        pass
    try:
        output = (verifier / "test-stdout.txt").read_text(errors="replace").strip()
    except OSError:
        return None
    if not output:
        return None
    return output if len(output) <= COMMENT_LIMIT else "..." + output[-(COMMENT_LIMIT - 3):]


LOCKFILE = "langfuse-skills.lock"  # written by `langfuse skills install`


def _skill_name(folder: Path) -> str:
    """The name in SKILL.md's frontmatter, else the folder name."""
    try:
        text = (folder / "SKILL.md").read_text(errors="replace")
        if text.startswith("---"):
            for line in text.split("---", 2)[1].splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "name" and value.strip():
                    return value.strip().strip("\"'")
    except OSError:
        pass
    return folder.name


def _locked_versions(folder: Path, cwd: Path) -> dict[str, object]:
    """Skill versions from the lockfile next to a skill folder or in the working directory."""
    for lockfile in (folder.parent / LOCKFILE, cwd / LOCKFILE):
        try:
            entries = json.loads(lockfile.read_text()).get("skills") or []
        except (OSError, ValueError, AttributeError):
            continue
        versions = {}
        for entry in entries:
            if isinstance(entry, dict) and entry.get("version") is not None:
                for key in (entry.get("path"), entry.get("name")):
                    if key:
                        versions[str(key).rstrip("/").split("/")[-1]] = entry["version"]
        return versions
    return {}


def trial_skills(trial_dir: Path, result: dict) -> list[dict]:
    """The skills passed to the agent (`harbor run --skill`), with their Langfuse versions.

    Each entry is a skill folder, or a folder of skill folders. The version comes from the
    langfuse-skills.lock that `langfuse skills install` writes, like the Langfuse SDKs' skill
    discovery; a skill without a lockfile entry has no version."""
    specs = ((result.get("config") or {}).get("agent") or {}).get("skills") or []
    if isinstance(specs, str):
        specs = [specs]
    job_cwd = trial_dir.resolve().parent.parent.parent  # <cwd>/jobs/<job>/<trial>
    skills, seen = [], set()
    for spec in specs:
        spec = str(spec.get("path") or spec.get("name") or "") if isinstance(spec, dict) else str(spec)
        if not spec:
            continue
        path = Path(spec).expanduser()
        candidates = [path] if path.is_absolute() else [Path.cwd() / path, job_cwd / path]
        root = next((c for c in candidates if c.is_dir()), None)
        if root is None:  # not a local folder: keep the name
            name = spec.rstrip("/").split("/")[-1]
            if name and name not in seen:
                seen.add(name)
                skills.append({"name": name})
            continue
        cwd = job_cwd if root is candidates[-1] and not path.is_absolute() else Path.cwd()
        folders = [root] if (root / "SKILL.md").exists() else sorted(
            d for d in root.iterdir() if d.is_dir() and (d / "SKILL.md").exists())
        for folder in folders:
            name = _skill_name(folder)
            if name in seen:
                continue
            seen.add(name)
            version = _locked_versions(folder, cwd).get(folder.name)
            skills.append({"name": name, **({"version": version} if version is not None else {})})
    return skills


def numeric_rewards(result: dict) -> dict[str, float]:
    rewards = ((result.get("verifier_result") or {}).get("rewards")) or {}
    return {k: float(v) for k, v in rewards.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def summarize_trial(trial_dir: Path, *, job_name: str, job_id: str | None = None, dataset: str | None = None,
                    run_name: str | None = None) -> TrialExport:
    """Where a finished trial belongs in Langfuse and how it scored, read from its result.json; sends nothing."""
    return _summarize(json.loads((trial_dir / "result.json").read_text()), trial_dir, job_name, job_id, dataset,
                      run_name)


def _summarize(result: dict, trial_dir: Path, job_name: str, job_id: str | None, dataset: str | None,
               run_name: str | None) -> TrialExport:
    config = result.get("config") or {}
    agent_cfg = config.get("agent") or {}
    agent, model = agent_cfg.get("name") or "agent", agent_cfg.get("model_name") or ""
    task = result.get("task_name") or trial_dir.name.split("__")[0]
    dataset = dataset or dataset_for(result, job_name)
    job_id = job_id or config.get("job_id") or job_name
    return TrialExport(trial=trial_dir.name, task=task, dataset=dataset, item_id=item_id_for(dataset, task),
                       experiment_id=experiment_id_for(job_id, agent, model, dataset),
                       experiment_name=run_name or f"{job_name} ({agent}, {short_model(model)})",
                       rewards=numeric_rewards(result), error=(result.get("exception_info") or {}).get("exception_type"),
                       agent=agent, model=model)


def _ensure_item(client: LangfuseClient, ex: TrialExport, task_text: str | None, first_message: str | None,
                 metadata: dict) -> None:
    """Creates the task's dataset item, or updates it when the task changed. The instruction is the task's
    instruction.md; the trajectory's first user message stands in for it only on an item that has none,
    because it differs per agent. A trial that knows neither must not overwrite an item that has one."""
    existing = client.get_item(ex.item_id)
    if existing is not None:
        current = existing.get("input")
        has_instruction = isinstance(current, dict) and bool(current.get("instruction"))
        if task_text:
            if current == {"task": ex.task, "instruction": task_text} and existing.get("metadata") == metadata:
                return
        elif has_instruction or not first_message:
            return
    instruction = task_text or first_message
    client.upsert_item(ex.item_id, ex.dataset,
                       {"task": ex.task, "instruction": instruction} if instruction else {"task": ex.task}, metadata)


def parse_metadata(value) -> dict[str, str]:
    """A dict, a JSON object string, or "key:value,key:value" (Harbor parses --pk values as JSON)."""
    if not value:
        return {}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            value = parsed
        else:
            pairs = (p.partition(":") for p in value.split(","))
            return {k.strip(): v.strip() for k, _, v in pairs if k.strip() and v.strip()}
    if not isinstance(value, dict):
        return {}
    return {str(k): str(v) for k, v in value.items() if v is not None and str(v) != ""}


_DEFAULT = object()


def export_trial(client: LangfuseClient, trial_dir: Path, *, job_name: str, job_id: str | None = None,
                 dataset: str | None = None, run_name: str | None = None, tags: list[str] | None = None,
                 ensure_dataset=None, environment: str | None = None, metadata: dict | None = None,
                 comment=_DEFAULT, extra_scores=None) -> TrialExport:
    """Sends one finished trial to Langfuse and returns what was sent.

    environment   Langfuse environment of the trace and scores (default: sdk-experiment)
    metadata      added to the trace metadata, the experiment run metadata and the score metadata
    comment       comment on the reward scores; default: the verifier's test results
    extra_scores  more score bodies (name, value, ...) for the trial; they are posted on its trace
    """
    environment = environment or EXPERIMENT_ENVIRONMENT
    metadata = {str(k): v for k, v in (metadata or {}).items() if v is not None}
    result = json.loads((trial_dir / "result.json").read_text())
    ex = _summarize(result, trial_dir, job_name, job_id, dataset, run_name)
    exc = result.get("exception_info") or {}

    skills = trial_skills(trial_dir, result)
    rs = trial_spans(trial_dir, result)
    spans = [s for ss in rs.scope_spans for s in ss.spans]
    root = next((s for s in spans if not s.parent_span_id), spans[0])
    instruction = _attr(root, "input.value")
    start, end = _trial_times(result)
    _fill_model_call_messages(trial_dir, spans)
    for s in spans:
        if _attr(s, "openinference.span.kind") == "TOOL" and _attr(s, "output.value"):
            _set(s, "output.value", clean_tool_output(_attr(s, "output.value")))
    model_calls_have_usage = any(_has_usage(s) for s in spans if _attr(s, "openinference.span.kind") in LLM_KINDS)
    for s in spans:
        if _attr(s, "openinference.span.kind") not in LLM_KINDS:
            _drop_usage(s)
        if s.start_time_unix_nano < MIN_TIME:  # a step without a timestamp would put the trace in 1970
            s.start_time_unix_nano += start  # keeps the converter's small offsets between such spans
        if s.end_time_unix_nano < MIN_TIME:
            s.end_time_unix_nano += start
        s.end_time_unix_nano = max(s.end_time_unix_nano, s.start_time_unix_nano)
    if not model_calls_have_usage:  # Goose and the OpenHands SDK record no usage per model call
        for k, v in trial_usage(result).items():
            _set(root, k, v)
    if exc:
        root.status.CopyFrom(Status(code=Status.STATUS_CODE_ERROR, message=_error_message(exc, 1000)))

    dataset_id = (ensure_dataset or (lambda name: client.ensure_dataset(name)))(ex.dataset)
    _ensure_item(client, ex, task_instruction(trial_dir), instruction,
                 {"harbor_task": ex.task, "harbor_dataset": result.get("source"),
                  "task_checksum": result.get("task_checksum")})

    meta = {**metadata,
            "skills": [k["name"] + (f"@{k['version']}" if "version" in k else "") for k in skills] or None,
            "harbor_job": job_name, "harbor_trial": ex.trial, "harbor_task": ex.task, "agent": ex.agent,
            "model": ex.model, "agent_version": (result.get("agent_info") or {}).get("version"),
            **{f"reward_{k}": v for k, v in ex.rewards.items()}}
    if exc:
        meta["exception"] = exc.get("exception_type")
    if skills:  # links the trace to the skill versions; Langfuse also detects when the agent loaded one
        manifest = json.dumps(skills)
        for s in spans:
            if _attr(s, "openinference.span.kind") in (*LLM_KINDS, "TOOL"):
                _set(s, "langfuse.observation.skills_available", manifest)
    _set(root, "langfuse.trace.name", ex.task)
    for k, v in meta.items():
        if v is not None:
            _set(root, f"langfuse.trace.metadata.{k}", v)
    _set(root, "langfuse.trace.tags", ["harbor", ex.agent, *(tags or [])])
    ex.trace_id, ex.root_observation_id = root.trace_id.hex(), root.span_id.hex()
    experiment_attrs = {
        "langfuse.environment": environment,
        "langfuse.experiment.id": ex.experiment_id,
        "langfuse.experiment.name": ex.experiment_name,
        "langfuse.experiment.dataset.id": dataset_id,
        "langfuse.experiment.item.id": ex.item_id,
        "langfuse.experiment.item.root_observation_id": ex.root_observation_id,
        "langfuse.experiment.metadata.harbor_job": job_name,
        "langfuse.experiment.metadata.agent": ex.agent,
        "langfuse.experiment.metadata.model": ex.model,
        **{f"langfuse.experiment.metadata.{k}": v for k, v in metadata.items()},
    }
    if skills:
        experiment_attrs["langfuse.experiment.metadata.skills"] = ", ".join(
            f"{k['name']}@{k['version']}" if "version" in k else k["name"] for k in skills)
    for s in spans:  # like the SDK: every observation of the item carries the experiment attributes
        for k, v in experiment_attrs.items():
            _set(s, k, v)
    client.send_spans(rs)

    score = {"traceId": ex.trace_id, "observationId": ex.root_observation_id, "environment": environment}
    score_meta = {**metadata, "harbor_trial": ex.trial, "harbor_task": ex.task}
    if comment is _DEFAULT:
        comment = verifier_comment(trial_dir) if ex.rewards else None
    for name, value in ex.rewards.items():
        body = {**score, "id": str(uuid.uuid5(NAMESPACE, f"{ex.trial}\n{name}")), "name": name, "value": value,
                "metadata": score_meta}
        if comment:
            body["comment"] = comment
        client.score(body)
    if exc:
        client.score({**score, "id": str(uuid.uuid5(NAMESPACE, f"{ex.trial}\ntrial_error")), "name": "trial_error",
                      "value": 1, "dataType": "BOOLEAN", "comment": _error_message(exc, 500)})
    for extra in extra_scores or []:
        name = extra["name"]
        client.score({**score, "id": str(uuid.uuid5(NAMESPACE, f"{ex.trial}\n{name}")), "metadata": score_meta,
                      **extra})
    return ex


def run_scores(client: LangfuseClient, exports: list[TrialExport], environment: str | None = None) -> list[dict]:
    """Run-level scores per experiment: the mean of each reward over the run's trials, and the error rate."""
    out = []
    for run_id in sorted({e.experiment_id for e in exports}):
        mine = [e for e in exports if e.experiment_id == run_id]
        names = sorted({k for e in mine for k in e.rewards})
        values = {n: [e.rewards[n] for e in mine if n in e.rewards] for n in names}
        scores = {f"mean_{n}": sum(v) / len(v) for n, v in values.items() if v}
        scores["error_rate"] = sum(1 for e in mine if e.error) / len(mine)
        for name, value in scores.items():
            body = {"id": str(uuid.uuid5(NAMESPACE, f"{run_id}\n{name}")), "datasetRunId": run_id, "name": name,
                    "environment": environment or EXPERIMENT_ENVIRONMENT,
                    "value": value, "metadata": {"trials": len(mine)}}
            client.score(body)
            out.append(body)
    return out


def job_name_of(job_dir: Path) -> str:
    cfg = job_dir / "config.json"
    if cfg.exists():
        return json.loads(cfg.read_text()).get("job_name") or job_dir.name
    return job_dir.name


def trial_dirs(job_dir: Path) -> list[Path]:
    return sorted(d for d in job_dir.iterdir() if d.is_dir() and (d / "result.json").exists())


__all__ = ["TrialExport", "export_trial", "parse_metadata", "summarize_trial", "run_scores", "item_id_for", "experiment_id_for", "trial_dirs", "job_name_of"]
