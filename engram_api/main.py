#!/usr/bin/env python3
"""
Engram API MCP Server

Exposes Engram memory operations as MCP tools to agent sessions.
Runs via stdio transport (Claude Code connects as subprocess).
"""
import asyncio
import mcp.server.stdio
import mcp.types as types
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions

from . import memory

app = Server("engram-api")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="engram_remember",
            description="Store a memory in Engram. Use for decisions, lessons learned, user preferences, integration details, and project status changes.",
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The memory text to store"},
                    "source": {
                        "type": "string",
                        "description": "Where this memory came from (e.g. claude_code, scheduled_task, slack, consolidation, pendant, bulk_import)",
                        "default": "claude_code",
                    },
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Importance score 0-1 (default 0.7)",
                        "default": 0.7,
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Optional structured metadata. Keys: lifecycle ('memory'|'synthesis'), topics (array of strings), related_to (array of IDs), covers_memory_ids (array of IDs), supersedes (string ID), core_claim (string), positions (array), decisions (array), open_questions (array), author_agent (string), role (string), confidence (number 0-1).",
                    },
                },
                "required": ["text"],
            },
        ),
        types.Tool(
            name="engram_search",
            description="Vector similarity search over Engram memories (excludes forgotten). Use for general retrieval by meaning. Prefer engram_search_by_provenance when you need to filter by who wrote it; prefer engram_get_context when you have multiple distinct topics to retrieve.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {
                        "type": "integer",
                        "description": "Max results to return (default 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="engram_forget",
            description="Soft-delete a memory by ID. Sets forgotten=True — memory is preserved but excluded from future searches.",
            inputSchema={
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Memory ID to forget"},
                },
                "required": ["id"],
            },
        ),
        types.Tool(
            name="engram_get_context",
            description="Retrieve memories relevant to multiple topics at once, deduplicated. Use at session start to load situational context, or when you have a list of distinct topic strings (not a single semantic query). For a single query, use engram_search.",
            inputSchema={
                "type": "object",
                "properties": {
                    "topics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of topics to retrieve context for",
                    },
                },
                "required": ["topics"],
            },
        ),
        types.Tool(
            name="engram_synthesize",
            description="Retrieve synthesised understanding for a topic. Returns synthesis records (current accumulated understanding across past conversations) followed by supporting episodic memories with positions, decisions, and open questions. Use when you need insight across related memories, not just raw search results.",
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Topic, person, project, or question to synthesise understanding for",
                    },
                },
                "required": ["topic"],
            },
        ),
        types.Tool(
            name="promem_retrieve",
            description="Retrieve procedural memory — stored procedures that worked for similar tasks. Use before starting complex tasks (device work, integration debugging, agent dispatch, data pipelines).",
            inputSchema={
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Description of the task you're about to do"},
                    "top_k": {
                        "type": "integer",
                        "description": "Max procedures to return (default 3)",
                        "default": 3,
                    },
                },
                "required": ["task"],
            },
        ),
        types.Tool(
            name="promem_check",
            description="Check for known anti-patterns before starting a task. Surfaces failure patterns to avoid — things that went wrong in similar past tasks.",
            inputSchema={
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Description of the task you're about to do"},
                    "top_k": {
                        "type": "integer",
                        "description": "Max anti-patterns to return (default 3)",
                        "default": 3,
                    },
                },
                "required": ["task"],
            },
        ),
        types.Tool(
            name="engram_search_by_provenance",
            description="Vector similarity search filtered by provenance fields (role and/or author_agent). Use when scoping a query to a specific agent's writes or to memories written under a specific organizational role. If you don't need provenance filtering, use engram_search instead.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "role": {"type": "string", "description": "Filter to memories written under this role (optional)"},
                    "author_agent": {"type": "string", "description": "Filter to memories written by this agent identifier (optional)"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 5},
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="engram_create_task",
            description="Create a claimable task on the blackboard. Returns the task ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "What needs to be done"},
                    "role_required": {"type": "string", "description": "Role required to claim this task (optional, e.g. 'builder', 'researcher')"},
                    "priority": {"type": "integer", "minimum": 0, "maximum": 10, "default": 5},
                    "author_agent": {"type": "string", "description": "Identifier of the agent creating this task"},
                    "topics": {"type": "array", "items": {"type": "string"}},
                    "related_to": {"type": "array", "items": {"type": "string"}, "description": "Memory IDs this task is related to"},
                },
                "required": ["description", "author_agent"],
            },
        ),
        types.Tool(
            name="engram_list_tasks",
            description="List tasks on the blackboard. Default returns pending tasks. Use status='any' to see all.",
            inputSchema={
                "type": "object",
                "properties": {
                    "role": {"type": "string", "description": "Filter to tasks requiring this role (optional)"},
                    "status": {"type": "string", "description": "pending | claimed | in_progress | done | failed | any", "default": "pending"},
                    "limit": {"type": "integer", "default": 50},
                },
                "required": [],
            },
        ),
        types.Tool(
            name="engram_claim_task",
            description="Atomically claim a pending task. Returns true if claim succeeded; false if task missing/already claimed/race lost.",
            inputSchema={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "agent_id": {"type": "string", "description": "Identifier of the claiming agent"},
                },
                "required": ["task_id", "agent_id"],
            },
        ),
        types.Tool(
            name="engram_complete_task",
            description="Mark a claimed task done. Only the claiming agent may complete.",
            inputSchema={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "agent_id": {"type": "string"},
                    "result_id": {"type": "string", "description": "Memory ID of the artifact produced (optional)"},
                },
                "required": ["task_id", "agent_id"],
            },
        ),
        types.Tool(
            name="engram_fail_task",
            description="Mark a claimed task failed with a reason. Only the claiming agent may fail.",
            inputSchema={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "agent_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["task_id", "agent_id", "reason"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    try:
        if name == "engram_remember":
            result = memory.remember(
                text=arguments["text"],
                source=arguments.get("source", "claude_code"),
                importance=arguments.get("importance", 0.7),
                metadata=arguments.get("metadata"),
            )
        elif name == "engram_search":
            result = memory.search(
                query=arguments["query"],
                limit=arguments.get("limit", 5),
            )
        elif name == "engram_forget":
            result = memory.forget(memory_id=arguments["id"])
        elif name == "engram_get_context":
            result = memory.get_context(topics=arguments["topics"])
        elif name == "engram_synthesize":
            result = memory.synthesize(topic=arguments["topic"])
        elif name == "promem_retrieve":
            result = memory.retrieve_procedures(
                task=arguments["task"],
                top_k=arguments.get("top_k", 3),
            )
        elif name == "promem_check":
            result = memory.check_antipatterns(
                task=arguments["task"],
                top_k=arguments.get("top_k", 3),
            )
        elif name == "engram_search_by_provenance":
            return [types.TextContent(
                type="text",
                text=memory.search_by_provenance(
                    query=arguments["query"],
                    role=arguments.get("role"),
                    author_agent=arguments.get("author_agent"),
                    limit=arguments.get("limit", 5),
                ),
            )]
        elif name == "engram_create_task":
            tid = memory.create_task(
                description=arguments["description"],
                role_required=arguments.get("role_required"),
                priority=arguments.get("priority", 5),
                author_agent=arguments.get("author_agent"),
                topics=arguments.get("topics"),
                related_to=arguments.get("related_to"),
            )
            return [types.TextContent(type="text", text=f"Task created: {tid}")]
        elif name == "engram_list_tasks":
            return [types.TextContent(
                type="text",
                text=memory.list_tasks(
                    role=arguments.get("role"),
                    status=arguments.get("status", "pending"),
                    limit=arguments.get("limit", 50),
                ),
            )]
        elif name == "engram_claim_task":
            ok = memory.claim_task(arguments["task_id"], arguments["agent_id"])
            return [types.TextContent(type="text", text=f"claimed={ok}")]
        elif name == "engram_complete_task":
            ok = memory.complete_task(
                arguments["task_id"],
                arguments["agent_id"],
                result_id=arguments.get("result_id"),
            )
            return [types.TextContent(type="text", text=f"completed={ok}")]
        elif name == "engram_fail_task":
            ok = memory.fail_task(
                arguments["task_id"],
                arguments["agent_id"],
                reason=arguments["reason"],
            )
            return [types.TextContent(type="text", text=f"failed={ok}")]
        else:
            result = f"Unknown tool: {name}"
    except (RuntimeError, ValueError, KeyError) as e:
        result = f"Error: {e}"

    return [types.TextContent(type="text", text=result)]


async def main():
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="engram-api",
                server_version="1.0.0",
                capabilities=app.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())
