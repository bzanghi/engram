import pytest
from unittest.mock import patch, MagicMock

from engram_api import memory


class TestRememberWithMetadata:
    def test_metadata_merged_into_payload(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(
                text="phased delivery decided",
                source="pendant",
                importance=0.8,
                metadata={
                    "lifecycle": "memory",
                    "topics": ["nt-v2-roadmap"],
                    "related_to": ["abc123"],
                    "core_claim": "Phased delivery preferred",
                },
            )
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["topics"] == ["nt-v2-roadmap"]
        assert payload["related_to"] == ["abc123"]
        assert payload["core_claim"] == "Phased delivery preferred"
        assert payload["source"] == "pendant"
        assert payload["importance"] == 0.8

    def test_metadata_none_stores_without_error(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.remember("hello world", metadata=None)
        assert "Memory stored" in result

    def test_consolidation_source_sets_lifecycle_synthesis(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(text="synthesis text", source="consolidation", importance=0.9)
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["lifecycle"] == "synthesis"

    def test_pendant_source_sets_lifecycle_memory(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(text="episodic text", source="pendant")
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["lifecycle"] == "memory"

    def test_metadata_lifecycle_overrides_source_default(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(
                text="override test",
                source="pendant",
                metadata={"lifecycle": "synthesis"},
            )
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["lifecycle"] == "synthesis"

    def test_metadata_empty_dict_still_runs_update(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.remember("hello world", metadata={})
        assert "Memory stored" in result
        # Should not raise, and upsert should still be called
        mock_client.upsert.assert_called_once()


class TestSynthesize:
    def _make_result(self, id_, lifecycle, timestamp, **extra):
        payload = {
            "lifecycle": lifecycle,
            "timestamp": timestamp,
            "text": f"text for {id_}",
            "source": "pendant" if lifecycle == "memory" else "consolidation",
            "topics": ["nt-v2"],
            **extra,
        }
        return {"id": id_, "score": 0.9, "payload": payload}

    def test_synthesis_section_appears_before_episodic(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            self._make_result("syn1", "synthesis", "2026-04-12T23:00:00Z", related_to=[]),
            self._make_result("ep1", "memory", "2026-04-12T14:00:00Z", related_to=[]),
        ]
        mock_client.get_by_ids.return_value = []
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.synthesize("nt-v2 roadmap")
        assert "## Synthesis Records" in result
        assert "## Episodic Records" in result
        assert result.index("## Synthesis Records") < result.index("## Episodic Records")

    def test_related_to_traversal_fetches_linked_memories(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            self._make_result("ep1", "memory", "2026-04-12T14:00:00Z", related_to=["ep_linked"]),
        ]
        mock_client.get_by_ids.return_value = []
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.synthesize("topic")
        mock_client.get_by_ids.assert_called_once_with(["ep_linked"])

    def test_deduplication_prevents_duplicate_records(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        ep1 = self._make_result("ep1", "memory", "2026-04-12T14:00:00Z", related_to=[])
        mock_client.search_with_filter.return_value = [ep1]
        mock_client.get_by_ids.return_value = [ep1]  # Same record returned by both paths
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.synthesize("topic")
        # ep1's text should appear exactly once in the output
        assert result.count("text for ep1") == 1

    def test_no_results_returns_message(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = []
        mock_client.get_by_ids.return_value = []
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.synthesize("unknown topic")
        assert "No memories found" in result

    def test_episodic_fields_included_in_output(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            self._make_result(
                "ep1", "memory", "2026-04-12T14:00:00Z",
                related_to=[],
                core_claim="Phased delivery preferred",
                positions=[{"person": "Jon", "stance": "concerned about timeline"}],
                decisions=["Demo phase 1 by end of month"],
                open_questions=["Phase 2 resourcing unclear"],
            )
        ]
        mock_client.get_by_ids.return_value = []
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.synthesize("nt-v2")
        assert "Phased delivery preferred" in result
        assert "Jon: concerned about timeline" in result
        assert "Demo phase 1 by end of month" in result
        assert "Phase 2 resourcing unclear" in result

    def test_empty_related_to_skips_get_by_ids(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            self._make_result("ep1", "memory", "2026-04-12T14:00:00Z", related_to=[]),
            self._make_result("ep2", "memory", "2026-04-12T15:00:00Z", related_to=[]),
        ]
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.synthesize("topic")
        mock_client.get_by_ids.assert_not_called()

    def test_forgotten_linked_records_excluded(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            self._make_result("ep1", "memory", "2026-04-12T14:00:00Z", related_to=["ep_forgotten"]),
        ]
        # The linked record is forgotten
        mock_client.get_by_ids.return_value = [
            {"id": "ep_forgotten", "payload": {"forgotten": True, "lifecycle": "memory", "timestamp": "2026-04-11T10:00:00Z", "text": "should not appear", "topics": []}}
        ]
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.synthesize("topic")
        assert "should not appear" not in result


class TestRetrieveProcedures:
    def test_returns_formatted_procedures(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            {
                "id": "proc1",
                "score": 0.9,
                "payload": {
                    "lifecycle": "procedure",
                    "title": "Parallel pipeline pattern",
                    "text": "Fetch sources in parallel with individual error handling",
                    "steps": [
                        {
                            "intent": "Fetch all sources in parallel",
                            "approach": "ThreadPoolExecutor with per-source try/except",
                            "common_failures": ["Shared timeout kills all sources"],
                        }
                    ],
                    "success_criteria": "All available sources fetched",
                    "failure_modes": ["One source down kills the whole run"],
                    "reliability_score": 0.85,
                    "use_count": 3,
                    "forgotten": False,
                },
            }
        ]
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.retrieve_procedures("build data pipeline")
        assert "Parallel pipeline pattern" in result
        assert "ThreadPoolExecutor" in result
        assert "reliability: 0.85" in result
        mock_client.search_with_filter.assert_called_once()
        call_kwargs = mock_client.search_with_filter.call_args[1]
        conditions = call_kwargs["must_conditions"]
        assert any(c["key"] == "lifecycle" and c["match"]["value"] == "procedure" for c in conditions)

    def test_returns_no_match_message(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = []
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.retrieve_procedures("something obscure")
        assert "No matching procedures found" in result

    def test_increments_use_count(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            {
                "id": "proc1",
                "score": 0.9,
                "payload": {
                    "lifecycle": "procedure",
                    "title": "Test procedure",
                    "text": "test",
                    "steps": [],
                    "success_criteria": "",
                    "failure_modes": [],
                    "reliability_score": 0.8,
                    "use_count": 1,
                    "forgotten": False,
                },
            }
        ]
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.retrieve_procedures("test task")
        mock_client.set_payload.assert_called_once()
        call_args = mock_client.set_payload.call_args
        assert call_args[1]["payload"]["use_count"] == 2


class TestCheckAntipatterns:
    def test_returns_formatted_warnings(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = [
            {
                "id": "ap1",
                "score": 0.88,
                "payload": {
                    "lifecycle": "antipattern",
                    "title": "Mock/prod divergence",
                    "text": "Don't mock the database in integration tests",
                    "category": "testing",
                    "warning": "Test against real services for integration tests.",
                    "checklist": ["Is this testing integration or unit behavior?", "Are mocked interfaces stable?"],
                    "forgotten": False,
                },
            }
        ]
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.check_antipatterns("write integration tests for database")
        assert "Mock/prod divergence" in result
        assert "testing" in result
        assert "Is this testing integration or unit behavior?" in result
        call_kwargs = mock_client.search_with_filter.call_args[1]
        conditions = call_kwargs["must_conditions"]
        assert any(c["key"] == "lifecycle" and c["match"]["value"] == "antipattern" for c in conditions)

    def test_returns_no_match_message(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        mock_client.search_with_filter.return_value = []
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.check_antipatterns("something safe")
        assert "No matching anti-patterns found" in result


class TestRememberProvenance:
    def test_provenance_fields_default_to_none(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(text="hi")
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["author_agent"] is None
        assert payload["role"] is None
        assert payload["confidence"] is None

    def test_provenance_fields_from_metadata(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(
                text="hi",
                metadata={
                    "author_agent": "claude-opus-4.7",
                    "role": "researcher",
                    "confidence": 0.85,
                },
            )
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["author_agent"] == "claude-opus-4.7"
        assert payload["role"] == "researcher"
        assert payload["confidence"] == 0.85

    def test_confidence_clamped_to_unit_interval(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(text="hi", metadata={"confidence": 1.5})
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["confidence"] == 1.0

        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.remember(text="hi", metadata={"confidence": -0.2})
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["confidence"] == 0.0


class TestSearchByProvenance:
    def test_search_by_role_passes_filter_to_qdrant(self):
        mock_client = MagicMock()
        mock_client.search_with_filter.return_value = [
            {"id": "p1", "score": 0.9, "payload": {"text": "x", "source": "s", "role": "researcher"}}
        ]
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            result = memory.search_by_provenance("query", role="researcher", limit=3)
        call = mock_client.search_with_filter.call_args
        must = call[1]["must_conditions"]
        assert {"key": "role", "match": {"value": "researcher"}} in must
        assert call[1]["limit"] == 3
        assert "[0.9]" in result and "researcher" in result

    def test_search_by_author_agent_passes_filter(self):
        mock_client = MagicMock()
        mock_client.search_with_filter.return_value = []
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.search_by_provenance("query", author_agent="claude-opus-4.7")
        must = mock_client.search_with_filter.call_args[1]["must_conditions"]
        assert {"key": "author_agent", "match": {"value": "claude-opus-4.7"}} in must

    def test_search_by_provenance_no_filters_uses_empty_must(self):
        mock_client = MagicMock()
        mock_client.search_with_filter.return_value = []
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.search_by_provenance("query")
        must = mock_client.search_with_filter.call_args[1]["must_conditions"]
        assert must == []


class TestCreateTask:
    def test_create_task_writes_task_lifecycle_record(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            tid = memory.create_task(
                description="Federate Qdrant across private hosts",
                role_required="builder",
                priority=8,
                author_agent="claude-opus-4.7",
            )
        assert isinstance(tid, str) and len(tid) > 0
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["lifecycle"] == "task"
        assert payload["task_status"] == "pending"
        assert payload["task_role_required"] == "builder"
        assert payload["task_priority"] == 8
        assert payload["task_claimed_by"] is None
        assert payload["task_claimed_at"] is None
        assert payload["task_completed_at"] is None
        assert payload["author_agent"] == "claude-opus-4.7"
        assert "Federate Qdrant" in payload["text"]

    def test_create_task_default_priority_is_5(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.create_task(description="something", role_required=None)
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["task_priority"] == 5
        assert payload["task_role_required"] is None

    def test_create_task_priority_clamped(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.create_task(description="x", priority=99)
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["task_priority"] == 10
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.create_task(description="x", priority=-3)
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["task_priority"] == 0

    def test_create_task_optional_fields_only_present_when_provided(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        # When topics + related_to are provided, both land in payload
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.create_task(
                description="x",
                topics=["nt-v2", "research"],
                related_to=["abc123", "def456"],
            )
        payload = mock_client.upsert.call_args[1]["payload"]
        assert payload["topics"] == ["nt-v2", "research"]
        assert payload["related_to"] == ["abc123", "def456"]

        # When omitted, the keys are absent from payload (not None)
        mock_client.reset_mock()
        with patch("engram_api.memory.embed_text", return_value=[0.1] * 768):
            memory.create_task(description="y")
        payload = mock_client.upsert.call_args[1]["payload"]
        assert "topics" not in payload
        assert "related_to" not in payload


class TestListTasks:
    def test_list_tasks_filters_by_lifecycle_task(self):
        mock_client = MagicMock()
        mock_client.scroll_with_filter.return_value = [
            {"id": "t1", "payload": {"text": "task one", "task_status": "pending", "task_priority": 5, "task_role_required": "builder"}},
        ]
        memory.qdrant_client = mock_client
        result = memory.list_tasks()
        must = mock_client.scroll_with_filter.call_args[1]["must_conditions"]
        assert {"key": "lifecycle", "match": {"value": "task"}} in must
        assert "task one" in result

    def test_list_tasks_filters_by_role_and_status(self):
        mock_client = MagicMock()
        mock_client.scroll_with_filter.return_value = []
        memory.qdrant_client = mock_client
        memory.list_tasks(role="researcher", status="claimed")
        must = mock_client.scroll_with_filter.call_args[1]["must_conditions"]
        assert {"key": "task_role_required", "match": {"value": "researcher"}} in must
        assert {"key": "task_status", "match": {"value": "claimed"}} in must

    def test_list_tasks_default_status_is_pending(self):
        mock_client = MagicMock()
        mock_client.scroll_with_filter.return_value = []
        memory.qdrant_client = mock_client
        memory.list_tasks()
        must = mock_client.scroll_with_filter.call_args[1]["must_conditions"]
        # Default behavior: only show pending tasks unless caller asks otherwise
        assert {"key": "task_status", "match": {"value": "pending"}} in must

    def test_list_tasks_status_any_omits_status_filter(self):
        mock_client = MagicMock()
        mock_client.scroll_with_filter.return_value = []
        memory.qdrant_client = mock_client
        memory.list_tasks(status="any")
        must = mock_client.scroll_with_filter.call_args[1]["must_conditions"]
        # No task_status filter applied when status="any"
        for cond in must:
            assert cond.get("key") != "task_status"

    def test_list_tasks_returns_no_match_message_when_empty(self):
        mock_client = MagicMock()
        mock_client.scroll_with_filter.return_value = []
        memory.qdrant_client = mock_client
        result = memory.list_tasks()
        assert "No tasks" in result

    def test_list_tasks_missing_timestamp_sorts_last_in_priority_bucket(self):
        mock_client = MagicMock()
        mock_client.scroll_with_filter.return_value = [
            {"id": "no_ts", "payload": {"text": "no timestamp", "task_priority": 5, "task_status": "pending", "task_role_required": None}},
            {"id": "old", "payload": {"text": "old", "task_priority": 5, "task_status": "pending", "task_role_required": None, "timestamp": "2026-04-01T00:00:00+00:00"}},
            {"id": "new", "payload": {"text": "new", "task_priority": 5, "task_status": "pending", "task_role_required": None, "timestamp": "2026-04-24T00:00:00+00:00"}},
        ]
        memory.qdrant_client = mock_client
        result = memory.list_tasks()
        # Same priority bucket: oldest timestamp first, missing-timestamp last
        old_pos = result.index("old")
        new_pos = result.index("new")
        no_ts_pos = result.index("no timestamp")
        assert old_pos < new_pos < no_ts_pos


class TestListTasksIntegration:
    def test_list_tasks_calls_qdrant_scroll_endpoint_with_correct_filter(self):
        # Real QdrantClient, mocked HTTP only — exercises the kwarg chain
        # memory.list_tasks -> qdrant_client.scroll_with_filter -> requests.post
        from engram_api.qdrant import QdrantClient
        real_client = QdrantClient("http://localhost:6333", "test")
        memory.qdrant_client = real_client
        with patch("engram_api.qdrant.requests.post") as mock_post:
            mock_post.return_value = MagicMock(
                status_code=200,
                json=lambda: {"result": {"points": [], "next_page_offset": None}},
            )
            memory.list_tasks(role="builder", status="pending")
        # Verify the HTTP call hit /points/scroll with the right filters
        url = mock_post.call_args[0][0]
        assert url.endswith("/collections/test/points/scroll")
        body = mock_post.call_args[1]["json"]
        must = body["filter"]["must"]
        # forgotten False (from scroll_with_filter), lifecycle task, role builder, status pending
        assert {"key": "forgotten", "match": {"value": False}} in must
        assert {"key": "lifecycle", "match": {"value": "task"}} in must
        assert {"key": "task_role_required", "match": {"value": "builder"}} in must


class TestClaimTask:
    def _task_point(self, status="pending", claimed_by=None):
        return {
            "id": "t1",
            "payload": {
                "lifecycle": "task",
                "text": "do thing",
                "task_status": status,
                "task_claimed_by": claimed_by,
                "task_claimed_at": None,
                "task_role_required": "builder",
                "task_priority": 5,
            },
        }

    def test_claim_succeeds_when_pending(self):
        mock_client = MagicMock()
        # First get_by_ids: pending. set_payload succeeds. Second get_by_ids: claimed by us.
        mock_client.get_by_ids.side_effect = [
            [self._task_point(status="pending")],
            [self._task_point(status="claimed", claimed_by="agent-a")],
        ]
        memory.qdrant_client = mock_client
        ok = memory.claim_task("t1", agent_id="agent-a")
        assert ok is True
        # set_payload called with expected fields
        sp_call = mock_client.set_payload.call_args
        assert sp_call[1]["point_id"] == "t1"
        sp_payload = sp_call[1]["payload"]
        assert sp_payload["task_status"] == "claimed"
        assert sp_payload["task_claimed_by"] == "agent-a"
        assert sp_payload["task_claimed_at"] is not None

    def test_claim_fails_when_already_claimed(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [self._task_point(status="claimed", claimed_by="agent-b")]
        memory.qdrant_client = mock_client
        ok = memory.claim_task("t1", agent_id="agent-a")
        assert ok is False
        mock_client.set_payload.assert_not_called()

    def test_claim_fails_when_task_not_found(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = []
        memory.qdrant_client = mock_client
        ok = memory.claim_task("nope", agent_id="agent-a")
        assert ok is False

    def test_claim_fails_when_not_a_task(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [{"id": "m1", "payload": {"lifecycle": "memory", "text": "x"}}]
        memory.qdrant_client = mock_client
        ok = memory.claim_task("m1", agent_id="agent-a")
        assert ok is False

    def test_claim_loses_race_returns_false(self):
        # We see pending, patch, re-read shows someone else claimed first
        mock_client = MagicMock()
        mock_client.get_by_ids.side_effect = [
            [self._task_point(status="pending")],
            [self._task_point(status="claimed", claimed_by="agent-b")],  # someone beat us
        ]
        memory.qdrant_client = mock_client
        ok = memory.claim_task("t1", agent_id="agent-a")
        assert ok is False

    def test_claim_returns_false_when_re_read_empty(self):
        # set_payload succeeds but re-read returns [] (point deleted between patch and confirm)
        mock_client = MagicMock()
        mock_client.get_by_ids.side_effect = [
            [self._task_point(status="pending")],
            [],  # re-read empty
        ]
        memory.qdrant_client = mock_client
        ok = memory.claim_task("t1", agent_id="agent-a")
        assert ok is False

    def test_claim_returns_false_when_agent_id_empty(self):
        mock_client = MagicMock()
        memory.qdrant_client = mock_client
        ok = memory.claim_task("t1", agent_id="")
        assert ok is False
        mock_client.get_by_ids.assert_not_called()
        mock_client.set_payload.assert_not_called()

    def test_claim_propagates_qdrant_set_payload_error(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [self._task_point(status="pending")]
        mock_client.set_payload.side_effect = RuntimeError("Qdrant down")
        memory.qdrant_client = mock_client
        with pytest.raises(RuntimeError, match="Qdrant down"):
            memory.claim_task("t1", agent_id="agent-a")


class TestCompleteAndFailTask:
    def _claimed_task(self, claimed_by="agent-a"):
        return {
            "id": "t1",
            "payload": {
                "lifecycle": "task",
                "text": "do thing",
                "task_status": "claimed",
                "task_claimed_by": claimed_by,
                "task_claimed_at": "2026-04-24T12:00:00+00:00",
                "task_completed_at": None,
                "task_result_id": None,
            },
        }

    def test_complete_succeeds_for_claimer(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [self._claimed_task(claimed_by="agent-a")]
        memory.qdrant_client = mock_client
        ok = memory.complete_task("t1", agent_id="agent-a", result_id="artifact-xyz")
        assert ok is True
        sp_payload = mock_client.set_payload.call_args[1]["payload"]
        assert sp_payload["task_status"] == "done"
        assert sp_payload["task_result_id"] == "artifact-xyz"
        assert sp_payload["task_completed_at"] is not None

    def test_complete_rejects_non_claimer(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [self._claimed_task(claimed_by="agent-b")]
        memory.qdrant_client = mock_client
        ok = memory.complete_task("t1", agent_id="agent-a", result_id="x")
        assert ok is False
        mock_client.set_payload.assert_not_called()

    def test_complete_rejects_unclaimed(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [{
            "id": "t1",
            "payload": {"lifecycle": "task", "task_status": "pending", "task_claimed_by": None},
        }]
        memory.qdrant_client = mock_client
        ok = memory.complete_task("t1", agent_id="agent-a", result_id="x")
        assert ok is False

    def test_fail_task_marks_failed_with_reason(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [self._claimed_task(claimed_by="agent-a")]
        memory.qdrant_client = mock_client
        ok = memory.fail_task("t1", agent_id="agent-a", reason="model timeout")
        assert ok is True
        sp_payload = mock_client.set_payload.call_args[1]["payload"]
        assert sp_payload["task_status"] == "failed"
        assert sp_payload["task_failure_reason"] == "model timeout"
        assert sp_payload["task_completed_at"] is not None

    def test_fail_rejects_non_claimer(self):
        mock_client = MagicMock()
        mock_client.get_by_ids.return_value = [self._claimed_task(claimed_by="agent-b")]
        memory.qdrant_client = mock_client
        ok = memory.fail_task("t1", agent_id="agent-a", reason="should not happen")
        assert ok is False
        mock_client.set_payload.assert_not_called()
