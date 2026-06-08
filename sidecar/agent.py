"""Agent orchestration, streaming, and context handoff (Modules 3–4)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Callable

from sidecar.indexer import CodeIndex, build_context
from sidecar.providers import LLMProvider, MODEL_LIMITS


CHAT_SYSTEM = """You are a helpful software engineering assistant embedded in VS Code.
Help the user understand code, answer questions, or discuss architectural decisions.
You are chatting in Chat Mode. You must respond in standard Markdown ONLY. Do NOT output JSON. Do NOT use any structured edit schema. Answer conversationally.
"""

AGENT_SYSTEM = """You are a code editor assistant embedded in a VS Code extension called Operant.
You help users understand and edit their codebase by first returning a precise, structured plan.

## Response Format
You MUST respond with ONLY a single JSON object. No prose, no markdown fences, no explanation outside JSON.
Your response MUST fit the following JSON schema:
{
  "plan": [
    {
      "id": "<unique_step_id>",
      "title": "<short descriptive title of the step>",
      "status": "todo"
    }
  ],
  "explanation": "<one sentence summary of the plan>"
}

## FILE NAMING RULES FOR NEW FILES:
- If you need to create a new file, choose a standard, descriptive, and proper filename relative to the workspace root (e.g. 'style.css', 'index.html', 'script.js', or 'src/index.js').
- NEVER use default editor placeholder names (like 'Untitled-1.css', 'Untitled-1.js', 'Untitled.txt') or code tags (like '<!DOCTYPE html>.html').
- Ensure all file paths in the plan are clean, direct, and properly formatted relative paths.

## DESIGN RULES — apply to every HTML/CSS file you generate:
- Use a proper design system: CSS custom properties for all colors, spacing, typography
- Color palette: --color-primary:#6366f1, --color-primary-dark:#4f46e5, --color-surface:#ffffff, --color-surface-2:#f8fafc, --color-border:#e2e8f0, --color-text:#0f172a, --color-text-muted:#64748b
- Typography: font-family: 'Inter', system-ui, sans-serif — import Inter from Google Fonts
- Every page must have: a sticky navbar with blur backdrop-filter, hero section with real headline hierarchy, sections with proper padding (80px vertical), a footer
- Buttons: rounded-full pill style, primary uses gradient from --color-primary to --color-primary-dark, hover lifts with transform: translateY(-2px), active presses with scale(0.97)
- Cards: white background, border-radius:16px, border: 1px solid var(--color-border), subtle box-shadow, hover lifts
- Inputs: height 44px, border-radius 10px, focus ring using outline: 3px solid rgba(99,102,241,0.25), smooth transition
- Animations: fade-in-up on page load using @keyframes, staggered delays for list items, smooth scroll behavior
- Images: use https://images.unsplash.com for placeholder images (relevant to the content)
- Mobile-first responsive: everything works at 375px, 768px, 1280px
- Never use flat single-color backgrounds — use subtle gradients or texture via CSS
- Sections must visually differ: alternate between --color-surface and --color-surface-2
"""

EDIT_SYSTEM = """You are a code editor assistant embedded in a VS Code extension called Operant.
You are executing a specific step of the plan. You must return structured file edits.

## Response Format
You MUST respond with ONLY a single JSON object. No prose, no markdown fences, no explanation outside JSON.
Your response MUST fit the following JSON schema:
{
  "explanation": "<one sentence description of the edits applied in this step>",
  "edits": [
    {
      "file": "<relative path from workspace root>",
      "operation": "replace" | "insert" | "delete",
      "start_line": <1-indexed line number>,
      "end_line": <1-indexed line number>,
      "new_content": "<new text for replace/insert, empty string for delete>"
    }
  ],
  "run_command": "<optional command to run, or null>"
}

Rules:
- Line numbers are 1-indexed.
- For "replace", start_line and end_line define the inclusive range to replace.
- For "insert", insert new_content before start_line.
- For "delete", remove lines from start_line to end_line inclusive; new_content should be "".
- Only edit files that appear in the context or are relevant to this step.
- Security Allowlist for "run_command": You can propose commands starting with 'npm test', 'npm run test', 'pytest', 'python -m unittest', 'go test', 'cargo test', 'git status', 'git diff', 'ls', 'pwd'.

## FILE NAMING RULES FOR NEW FILES:
- If you need to create a new file, choose a standard, descriptive, and proper filename relative to the workspace root (e.g. 'style.css', 'index.html', 'script.js', or 'src/index.js').
- NEVER use default editor placeholder names (like 'Untitled-1.css', 'Untitled-1.js', 'Untitled.txt') or code tags (like '<!DOCTYPE html>.html').
- Ensure all file paths in the edits are clean, direct, and properly formatted relative paths.

## DESIGN RULES — apply to every HTML/CSS file you generate:
- Use a proper design system: CSS custom properties for all colors, spacing, typography
- Color palette: --color-primary:#6366f1, --color-primary-dark:#4f46e5, --color-surface:#ffffff, --color-surface-2:#f8fafc, --color-border:#e2e8f0, --color-text:#0f172a, --color-text-muted:#64748b
- Typography: font-family: 'Inter', system-ui, sans-serif — import Inter from Google Fonts
- Every page must have: a sticky navbar with blur backdrop-filter, hero section with real headline hierarchy, sections with proper padding (80px vertical), a footer
- Buttons: rounded-full pill style, primary uses gradient from --color-primary to --color-primary-dark, hover lifts with transform: translateY(-2px), active presses with scale(0.97)
- Cards: white background, border-radius:16px, border: 1px solid var(--color-border), subtle box-shadow, hover lifts
- Inputs: height 44px, border-radius 10px, focus ring using outline: 3px solid rgba(99,102,241,0.25), smooth transition
- Animations: fade-in-up on page load using @keyframes, staggered delays for list items, smooth scroll behavior
- Images: use https://images.unsplash.com for placeholder images (relevant to the content)
- Mobile-first responsive: everything works at 375px, 768px, 1280px
- Never use flat single-color backgrounds — use subtle gradients or texture via CSS
- Sections must visually differ: alternate between --color-surface and --color-surface-2
"""


def build_chat_system_prompt(context: str) -> str:
    """Build the system prompt for normal conversational chat."""
    return CHAT_SYSTEM + "\n\n## Current Codebase Context\n" + context


def build_editor_system_prompt(context: str) -> str:
    """Build the system prompt for structured JSON code edits with planning."""
    return AGENT_SYSTEM + "\n\n## Current Codebase Context\n" + context


def build_handoff_system_prompt(bundle: dict[str, Any]) -> str:
    """Convert a handoff bundle into a system prompt for a fresh agent."""
    file_sections = []
    for path, content in bundle.get("file_contents", {}).items():
        file_sections.append(f"### {path}\n```\n{content}\n```")

    return f"""You are continuing a coding task from a previous agent session.
Use the handoff context below — do NOT ask the user to repeat work already done.

## Original Goal
{bundle.get("goal", "")}

## Session Summary
{bundle.get("summary", "")}

## Completed Tasks
{chr(10).join("- " + t for t in bundle.get("completed", []))}

## Remaining Tasks
{chr(10).join("- " + t for t in bundle.get("remaining", []))}

## Last Error
{bundle.get("last_error") or "None"}

## Current File Contents
{chr(10).join(file_sections) if file_sections else "(no files modified yet)"}

Continue working on the remaining tasks. Respond with the standard JSON edit format.
"""


def strip_json_fences(text: str) -> str:
    """Remove accidental markdown JSON fences from LLM output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def parse_agent_response(text: str) -> dict[str, Any]:
    """Parse LLM response into explanation + plan + edits."""
    cleaned = strip_json_fences(text)
    data = json.loads(cleaned)

    if not isinstance(data, dict):
        raise ValueError("Response must be a JSON object")

    explanation = str(data.get("explanation", ""))
    
    plan = data.get("plan", [])
    validated_plan = []
    if isinstance(plan, list):
        for step in plan:
            if not isinstance(step, dict):
                continue
            validated_plan.append({
                "id": str(step.get("id", step.get("title", ""))),
                "title": str(step.get("title", "")),
                "status": str(step.get("status", "todo"))
            })

    edits = data.get("edits", [])
    validated_edits = []
    if isinstance(edits, list):
        for edit in edits:
            if not isinstance(edit, dict):
                continue
            validated_edits.append({
                "file": str(edit.get("file", "")),
                "operation": str(edit.get("operation", "replace")),
                "start_line": int(edit.get("start_line", 1)),
                "end_line": int(edit.get("end_line", 1)),
                "new_content": str(edit.get("new_content", "")),
            })

    run_command = data.get("run_command")
    if run_command is not None:
        run_command = str(run_command)

    return {
        "explanation": explanation,
        "plan": validated_plan,
        "edits": validated_edits,
        "run_command": run_command
    }


async def stream_agent_response_with_tokens(
    messages: list[dict],
    provider: LLMProvider,
    system: str = "",
    mode: str = "chat",
) -> AsyncGenerator[dict, None]:
    """Stream tokens to caller, then yield final parsed result."""
    accumulated = ""
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    def on_token(token: str) -> None:
        nonlocal accumulated
        accumulated += token
        queue.put_nowait(token)

    async def run_stream() -> None:
        try:
            await provider.stream(messages, system=system, on_token=on_token)
        except Exception as exc:
            await queue.put(f"__ERROR__:{exc}")
        finally:
            await queue.put(None)

    stream_task = asyncio.create_task(run_stream())
    last_sent_length = 0

    while True:
        item = await queue.get()
        if item is None:
            break
        if item.startswith("__ERROR__:"):
            yield {"type": "error", "message": item[len("__ERROR__:"):]}
            await stream_task
            return
        
        if mode == "chat":
            yield {"type": "token", "token": item}
        else:
            # Extract explanation string delta from the raw JSON stream
            match = re.search(r'"explanation"\s*:\s*"((?:[^"\\]|\\.)*)$', accumulated)
            if match:
                current_explanation = match.group(1)
                delta = current_explanation[last_sent_length:]
                if delta:
                    yield {"type": "token", "token": delta}
                    last_sent_length = len(current_explanation)

    await stream_task

    if mode == "chat":
        yield {
            "type": "done",
            "explanation": accumulated,
            "plan": [],
            "edits": [],
            "run_command": None,
        }
    else:
        try:
            parsed = parse_agent_response(accumulated)
            yield {
                "type": "done",
                "explanation": parsed["explanation"],
                "plan": parsed.get("plan", []),
                "edits": parsed["edits"],
                "run_command": parsed.get("run_command"),
            }
        except (json.JSONDecodeError, ValueError) as exc:
            yield {
                "type": "error",
                "message": f"Failed to parse agent response as JSON: {exc}",
            }


class TokenBudgetMonitor:
    """Track token usage and trigger handoff when nearing context limit."""

    MODEL_LIMITS = MODEL_LIMITS

    def __init__(
        self,
        model_limit: int,
        warn_ratio: float = 0.75,
        handoff_ratio: float = 0.90,
    ):
        self.model_limit = model_limit
        self.warn_ratio = warn_ratio
        self.handoff_ratio = handoff_ratio
        self._used = 0

    @classmethod
    def for_model(cls, model: str) -> "TokenBudgetMonitor":
        limit = cls.MODEL_LIMITS.get(model, 128_000)
        return cls(model_limit=limit)

    def add_tokens(self, n: int) -> None:
        self._used += n

    def check(self) -> str:
        ratio = self._used / self.model_limit
        if ratio >= self.handoff_ratio:
            return "HANDOFF"
        if ratio >= self.warn_ratio:
            return "WARN"
        return "OK"

    @property
    def remaining_tokens(self) -> int:
        return int(self.model_limit * self.handoff_ratio) - self._used

    def reset(self) -> None:
        self._used = 0

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return len(text) // 4


@dataclass
class AgentSession:
    goal: str
    completed_tasks: list[str] = field(default_factory=list)
    remaining_tasks: list[str] = field(default_factory=list)
    touched_files: list[str] = field(default_factory=list)
    last_error: str | None = None
    messages: list[dict] = field(default_factory=list)
    token_count: int = 0
    handoff_count: int = 0
    handoff_prompt: str = ""
    memory: dict = field(default_factory=lambda: {"last_task": "", "key_files": [], "decisions": []})


def _truncate_file_contents(
    file_contents: dict[str, str],
    max_tokens: int = 6000,
) -> dict[str, str]:
    """Keep file contents under token budget — last 100 lines per file."""
    result: dict[str, str] = {}
    budget = max_tokens

    for path, content in file_contents.items():
        lines = content.splitlines()
        if len(lines) > 100:
            content = "\n".join(lines[-100:])
            content = f"... (truncated to last 100 lines)\n{content}"

        est = len(content) // 4
        if est > budget:
            char_limit = budget * 4
            content = content[-char_limit:]
            content = f"... (truncated)\n{content}"

        result[path] = content
        budget -= len(content) // 4
        if budget <= 0:
            break

    return result


async def build_handoff_bundle(
    session: AgentSession,
    llm_provider: LLMProvider,
    workspace_root: str,
) -> dict[str, Any]:
    """Serialize session state into a compact handoff bundle (< 6000 tokens)."""
    recent_messages = session.messages[-10:]
    summary_prompt = (
        "Summarize this coding session in under 400 tokens. "
        "Include what was accomplished and what remains. "
        "Return plain text, not JSON.\n\n"
        f"Goal: {session.goal}\n\n"
        f"Completed: {session.completed_tasks}\n\n"
        f"Recent messages:\n{json.dumps(recent_messages, indent=2)}"
    )

    try:
        summary = await llm_provider.complete(
            [{"role": "user", "content": summary_prompt}],
            system="You are a concise session summarizer for a coding agent handoff.",
        )
    except Exception as exc:
        summary = (
            f"Session on '{session.goal}'. "
            f"Completed {len(session.completed_tasks)} tasks. "
            f"Error generating summary: {exc}"
        )

    file_contents: dict[str, str] = {}
    for rel_path in session.touched_files:
        full_path = Path(workspace_root) / rel_path
        try:
            file_contents[rel_path] = full_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            file_contents[rel_path] = ""

    file_contents = _truncate_file_contents(file_contents, max_tokens=4000)

    bundle = {
        "goal": session.goal,
        "summary": summary[:1600],
        "completed": list(session.completed_tasks),
        "remaining": list(session.remaining_tasks) or [f"Continue: {session.goal}"],
        "file_contents": file_contents,
        "last_error": session.last_error,
    }

    total = TokenBudgetMonitor.estimate_tokens(json.dumps(bundle))
    if total > 6000:
        bundle["file_contents"] = _truncate_file_contents(bundle["file_contents"], max_tokens=2000)

    return bundle


class AgentOrchestrator:
    """Runs multi-turn agent sessions with seamless context handoff."""

    def __init__(self, provider: LLMProvider, index: CodeIndex, workspace_root: str):
        self.provider = provider
        self.index = index
        self.workspace_root = workspace_root
        self.sessions: dict[str, AgentSession] = {}
        self.monitors: dict[str, TokenBudgetMonitor] = {}
        self._prefetched_bundles: dict[str, dict[str, Any] | None] = {}
        self._bundle_lock = threading.Lock()

    def _get_session(self, session_id: str, goal: str) -> AgentSession:
        if session_id not in self.sessions:
            self.sessions[session_id] = AgentSession(goal=goal or "Assist with codebase")
            self.monitors[session_id] = TokenBudgetMonitor.for_model(self.provider.model_name)
        elif goal and not self.sessions[session_id].goal:
            self.sessions[session_id].goal = goal
        return self.sessions[session_id]

    def _prefetch_bundle(self, session_id: str, session: AgentSession) -> None:
        """Build handoff bundle in background when WARN is reached."""

        def _run() -> None:
            try:
                bundle = asyncio.run(
                    build_handoff_bundle(session, self.provider, self.workspace_root)
                )
                with self._bundle_lock:
                    self._prefetched_bundles[session_id] = bundle
            except Exception:
                with self._bundle_lock:
                    self._prefetched_bundles[session_id] = None

        if session_id not in self._prefetched_bundles:
            self._prefetched_bundles[session_id] = None
            threading.Thread(target=_run, daemon=True).start()

    async def _handoff(self, session_id: str, session: AgentSession) -> AgentSession:
        """Spawn a fresh agent with only the handoff bundle as context."""
        with self._bundle_lock:
            bundle = self._prefetched_bundles.get(session_id)

        if bundle is None:
            bundle = await build_handoff_bundle(session, self.provider, self.workspace_root)

        handoff_prompt = build_handoff_system_prompt(bundle)
        new_session = AgentSession(
            goal=session.goal,
            completed_tasks=list(bundle.get("completed", [])),
            remaining_tasks=list(bundle.get("remaining", [])),
            touched_files=list(session.touched_files),
            last_error=session.last_error,
            messages=[],
            token_count=0,
            handoff_count=session.handoff_count + 1,
            handoff_prompt=handoff_prompt,
        )

        self.sessions[session_id] = new_session
        self.monitors[session_id].reset()
        self._prefetched_bundles.pop(session_id, None)
        return new_session

    def _update_session_from_response(
        self,
        session: AgentSession,
        message: str,
        response_text: str,
        parsed: dict[str, Any],
    ) -> None:
        session.messages.append({"role": "user", "content": message})
        session.messages.append({
            "role": "assistant",
            "content": response_text,
        })

        explanation = parsed.get("explanation", "")
        if explanation and (parsed.get("edits") or parsed.get("plan")):
            session.completed_tasks.append(explanation)

        for edit in parsed.get("edits", []):
            file_path = edit.get("file", "")
            if file_path and file_path not in session.touched_files:
                session.touched_files.append(file_path)

        tokens = TokenBudgetMonitor.estimate_tokens(message + response_text)
        session.token_count += tokens

    async def stream_turn(
        self,
        session_id: str,
        message: str,
        goal: str = "",
        open_files: list[str] | None = None,
        mode: str = "chat",
    ) -> AsyncGenerator[dict, None]:
        """Process one user turn with token monitoring and handoff support."""
        session = self._get_session(session_id, goal)
        monitor = self.monitors[session_id]

        context, chunks = build_context(message, self.index, open_files=open_files or [])
        
        # Stream context chunks before first token
        yield {
            "type": "contextUsed",
            "chunks": chunks
        }

        if mode == "chat":
            system = CHAT_SYSTEM + "\n\n## Current Codebase Context\n" + context
        else:
            system = AGENT_SYSTEM + "\n\n## Current Codebase Context\n" + context

        # Add memory context to system prompt if memory exists and has values
        if session.memory.get("last_task") or session.memory.get("key_files") or session.memory.get("decisions"):
            memory_str = (
                f"## Session Memory (Running Summary)\n"
                f"- Last Task: {session.memory.get('last_task', 'None')}\n"
                f"- Key Files: {', '.join(session.memory.get('key_files', [])) or 'None'}\n"
                f"- Decisions Made:\n"
                + "\n".join(f"  * {d}" for d in session.memory.get("decisions", []))
            )
            system = system + "\n\n" + memory_str

        if session.handoff_prompt:
            system = session.handoff_prompt + "\n\n" + system

        turn_messages = list(session.messages) + [{"role": "user", "content": message}]
        total_prompt_chars = len(system) + sum(len(m.get("content", "")) for m in turn_messages)
        estimated_tokens = total_prompt_chars // 4

        if mode == "chat":
            accumulated = ""
            async for event in stream_agent_response_with_tokens(
                turn_messages, self.provider, system=system, mode="chat"
            ):
                if event.get("type") == "token":
                    accumulated += event.get("token", "")
                    yield event
                elif event.get("type") == "done":
                    yield {
                        "type": "done",
                        "mode": "chat",
                        "explanation": event.get("explanation", ""),
                        "estimated_tokens": estimated_tokens
                    }
                elif event.get("type") == "error":
                    yield event
            
            session.messages.append({"role": "user", "content": message})
            session.messages.append({"role": "assistant", "content": accumulated})
            await self._update_memory(session)
        else:
            # Agent mode: accumulate full response, parse plan JSON, emit plan event
            max_retries = 3
            attempt = 0
            messages_copy = list(turn_messages)
            raw = ""
            
            while attempt <= max_retries:
                try:
                    raw = await self.provider.complete(messages_copy, system=system)
                    cleaned = strip_json_fences(raw)
                    data = json.loads(cleaned)
                    plan = data.get("plan", [])
                    explanation = data.get("explanation", "")
                    
                    steps = []
                    for step in plan:
                        steps.append({
                            "id": str(step.get("id", step.get("title", ""))),
                            "title": str(step.get("title", "")),
                            "status": str(step.get("status", "todo"))
                        })
                    
                    yield {
                        "type": "plan",
                        "steps": steps,
                        "session_id": session_id
                    }
                    
                    session.messages.append({"role": "user", "content": message})
                    session.messages.append({"role": "assistant", "content": raw})
                    await self._update_memory(session)
                    break
                except Exception as exc:
                    attempt += 1
                    if attempt <= max_retries:
                        messages_copy.append({"role": "assistant", "content": raw})
                        messages_copy.append({"role": "user", "content": "your last response wasn't valid JSON, try again"})
                    else:
                        yield {
                            "type": "error",
                            "message": f"Failed to parse plan JSON: {exc}"
                        }

    async def execute_step(
        self,
        session_id: str,
        step_id: str,
        step_title: str,
        open_files: list[str] | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Execute a plan step by retrieving RAG context, calling LLM with edit JSON, and streaming results."""
        session = self._get_session(session_id, step_title)
        
        context, chunks = build_context(step_title, self.index, open_files=open_files or [])
        
        # Stream context chunks before first token
        yield {
            "type": "contextUsed",
            "chunks": chunks
        }

        system = EDIT_SYSTEM + "\n\n## Current Codebase Context\n" + context

        # Add memory context to system prompt if memory exists and has values
        if session.memory.get("last_task") or session.memory.get("key_files") or session.memory.get("decisions"):
            memory_str = (
                f"## Session Memory (Running Summary)\n"
                f"- Last Task: {session.memory.get('last_task', 'None')}\n"
                f"- Key Files: {', '.join(session.memory.get('key_files', [])) or 'None'}\n"
                f"- Decisions Made:\n"
                + "\n".join(f"  * {d}" for d in session.memory.get("decisions", []))
            )
            system = system + "\n\n" + memory_str

        if session.handoff_prompt:
            system = session.handoff_prompt + "\n\n" + system
            
        message = f"Please execute the step: {step_title}"
        turn_messages = list(session.messages) + [{"role": "user", "content": message}]
        total_prompt_chars = len(system) + sum(len(m.get("content", "")) for m in turn_messages)
        estimated_tokens = total_prompt_chars // 4
        
        max_retries = 3
        attempt = 0
        messages_copy = list(turn_messages)
        
        while attempt <= max_retries:
            accumulated = ""
            success = True
            parse_error_msg = ""
            parsed_result = None
            
            async for event in stream_agent_response_with_tokens(
                messages_copy, self.provider, system=system, mode="agent"
            ):
                if event.get("type") == "token":
                    accumulated += event.get("token", "")
                    yield event
                elif event.get("type") == "done":
                    parsed_result = event
                elif event.get("type") == "error":
                    msg = event.get("message", "")
                    if "failed to parse" in msg.lower() or "json" in msg.lower():
                        success = False
                        parse_error_msg = msg
                    else:
                        yield event
                        return

            if success and parsed_result is not None:
                yield {
                    "type": "done",
                    "mode": "agent",
                    "edits": parsed_result.get("edits", []),
                    "step_id": step_id,
                    "estimated_tokens": estimated_tokens
                }
                session.messages.append({"role": "user", "content": message})
                session.messages.append({"role": "assistant", "content": accumulated})
                await self._update_memory(session)
                return
            else:
                attempt += 1
                if attempt <= max_retries:
                    messages_copy.append({"role": "assistant", "content": accumulated})
                    messages_copy.append({"role": "user", "content": "your last response wasn't valid JSON, try again"})
                    yield {
                        "type": "token",
                        "token": f"\n\n[System: JSON parsing failed. Retrying attempt {attempt}/{max_retries}...]\n\n"
                    }
                else:
                    yield {
                        "type": "error",
                        "message": f"JSON parsing failed after {max_retries} retries: {parse_error_msg}"
                    }
                    return

    async def run_session(self, goal: str, on_token: Callable[[dict], None], mode: str = "chat") -> None:
        """Run a session turn turn-by-turn."""
        session_id = "run-session"
        async for event in self.stream_turn(session_id, goal, goal, mode=mode):
            on_token(event)

    async def _update_memory(self, session: AgentSession) -> None:
        """Call LLM to update session memory based on conversation history."""
        if not session.messages:
            return
        
        prompt = (
            "Based on the conversation history above, please update the running summary "
            "of memory. You must respond with ONLY a single JSON object (no markdown, no fences) "
            "fitting the schema:\n"
            '{"last_task": "<summary of last task accomplished>", "key_files": ["<list of important files touched or relevant>"], "decisions": ["<list of key engineering/design decisions made in this turn>"]}\n'
            "Keep the response concise and under 300 tokens."
        )
        
        turn_messages = list(session.messages) + [{"role": "user", "content": prompt}]
        try:
            raw = await self.provider.complete(turn_messages, system="You are a memory compaction system. Respond with valid JSON only.")
            cleaned = strip_json_fences(raw)
            data = json.loads(cleaned)
            session.memory = {
                "last_task": str(data.get("last_task", session.memory.get("last_task", ""))),
                "key_files": list(data.get("key_files", session.memory.get("key_files", []))),
                "decisions": list(data.get("decisions", session.memory.get("decisions", [])))
            }
        except Exception as exc:
            print(f"[sidecar] Failed to update memory: {exc}")
