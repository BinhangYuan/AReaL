# SPDX-License-Identifier: Apache-2.0
"""AReaL CPU integration tests for group collection and verifier-driven export."""

import unittest
from unittest.mock import patch

from examples.harbor.train import resolve_min_train_items
from examples.harbor.workflow import HarborAgentWorkflow


class TestHarborCollection(unittest.TestCase):
    def test_unusable_streak_follows_worker_and_run_across_fresh_instances(self):
        from areal.infra import workflow_context
        from areal.infra.workflow_executor import WorkflowContractError

        def observe(run, rewards):
            HarborAgentWorkflow(
                harbor_config={"max_consecutive_unusable_groups": 3}, run_key=run
            ).record_group_metrics({}, rewards, 2)

        empty = [None, None]
        singleton = [0.0, None]
        usable = [0.0, 1.0]
        with patch("examples.harbor.workflow._UNUSABLE_STREAKS", {}):
            observe("train", empty)
            observe("train", singleton)
            observe("train", usable)
            observe("train", empty)
            observe("another-run", singleton)
            with patch("examples.harbor.workflow.os.getpid", return_value=-1):
                observe("train", empty)
                observe("train", singleton)
            observe("train", singleton)
            with patch.object(
                workflow_context,
                "get",
                return_value=workflow_context.WorkflowContext(is_eval=True),
            ):
                observe("train", empty)
                observe("train", usable)
            with self.assertRaisesRegex(WorkflowContractError, "streak=3"):
                observe("train", empty)

    def test_manifest_length_must_allow_a_training_batch(self):
        def minimum(rows, *, requested=0, manifest=True, drop=True):
            return resolve_min_train_items(
                rows,
                manifest=manifest,
                min_train_items=requested,
                batch_size=4,
                drop_last=drop,
            )

        for requested in (0, 3):
            with self.assertRaisesRegex(ValueError, "harbor.min_train_items"):
                minimum(3, requested=requested)
        self.assertEqual(minimum(3, requested=4), 4)
        self.assertEqual(minimum(3, manifest=False), 4)
        self.assertEqual(minimum(3, drop=False), 0)
        self.assertEqual(minimum(41), 0)

    def test_verified_concat_artifacts_keep_credit_only_with_valid_tool_syntax(self):
        from areal.api import ModelResponse
        from areal.experimental.openai.cache import InteractionCache
        from areal.experimental.openai.finalization import (
            finalize_interactions,
            response_validator_for_policy,
        )
        from areal.experimental.openai.types import InteractionWithTokenLogpReward

        workflow = HarborAgentWorkflow()
        self.assertIsNone(
            workflow.get_episode_reward_for_export({}, 1.0, export_style="individual")
        )
        self.assertEqual(
            workflow.get_response_validation_policy_for_export(
                {}, 1.0, export_style="individual"
            ),
            "final_response",
        )
        for score, malformed, expected in [
            (1.0, False, 1.0),
            (1.0, True, 0.0),
            (0.0, False, 0.0),
        ]:
            with self.subTest(score=score, malformed=malformed):
                cache = InteractionCache()
                turn = InteractionWithTokenLogpReward(
                    messages=[{"role": "user", "content": "Create a file."}],
                    output_message_list=[{"role": "assistant", "content": None}],
                    chat_template_type="concat",
                    model_response=ModelResponse(
                        input_tokens=[1, 2],
                        output_tokens=[3],
                        output_logprobs=[-0.1],
                        output_versions=[0],
                    ),
                )
                turn.interaction_id = "last"
                turn.metadata["response_parse"] = {
                    "has_content": False,
                    "has_tool_calls": False,
                    "tool_call_parse_failed": malformed,
                }
                cache["last"] = turn
                cache.set_last_reward(score)
                policy = workflow.get_response_validation_policy_for_export(
                    {}, score, export_style="concat"
                )
                result = finalize_interactions(
                    cache,
                    style="concat",
                    reward_discount=1.0,
                    episode_reward=workflow.get_episode_reward_for_export(
                        {}, score, export_style="concat"
                    ),
                    response_validator=response_validator_for_policy(policy),
                )
                self.assertEqual(result["last"].reward, expected)
                self.assertEqual(result["last"].rollout_reward, expected)

    def test_stalled_collection_wakes_real_dispatcher(self):
        from types import SimpleNamespace

        from examples.harbor.train import CollectionStallWatchdog

        from areal.infra.workflow_executor import BatchTaskDispatcher

        stats = SimpleNamespace(accepted=0, rejected=2, running=0, enqueued=0)
        manager = SimpleNamespace(get_stats=lambda: stats)
        dispatcher = BatchTaskDispatcher(
            max_queue_size=1, task_factory=lambda _: None, staleness_manager=manager
        )
        with CollectionStallWatchdog(
            staleness_manager=manager,
            dispatcher=dispatcher,
            max_stall_seconds=0.05,
            poll_interval_seconds=0.01,
        ) as watchdog:
            with self.assertRaisesRegex(RuntimeError, "collection stalled") as caught:
                dispatcher.wait_results(1, timeout=3)
        self.assertIs(caught.exception.__cause__, watchdog.trigger_error)


class TestHarborGroupResolution(unittest.IsolatedAsyncioTestCase):
    async def test_worker_resolves_new_proxy_for_each_unusable_group(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, Mock

        from examples.harbor.train import WORKFLOW_PATH

        from areal.api.cli_args import AgentConfig
        from areal.infra.remote_inf_engine import RemoteInfEngine
        from areal.infra.workflow_executor import WorkflowContractError

        class Worker:
            _resolve_workflow = RemoteInfEngine._resolve_workflow
            _wrap_openai_agent = RemoteInfEngine._wrap_openai_agent
            config = SimpleNamespace(
                agent=AgentConfig(agent_cls_path=WORKFLOW_PATH, mode="inline")
            )
            logger = Mock()
            _proxy_gateway_addr = None

        worker = Worker()

        def resolve():
            group = worker._resolve_workflow(
                WORKFLOW_PATH,
                {
                    "harbor_config": {"max_consecutive_unusable_groups": 2},
                    "run_key": "repeat",
                },
                group_size=2,
                proxy_addr="http://localhost",
            )
            # Keep the production wrapper and group callbacks, without starting a server.
            group.workflow.arun_episode = AsyncMock(return_value=None)
            group.workflow._afinalize_processor_cache_group = AsyncMock(
                return_value=None
            )
            return group

        with patch("examples.harbor.workflow._UNUSABLE_STREAKS", {}):
            first = resolve()
            self.assertIsNone(await first.arun_episode(engine=None, data={}))
            second = resolve()
            self.assertIsNot(first.workflow.agent, second.workflow.agent)
            with self.assertRaisesRegex(WorkflowContractError, "streak=2"):
                await second.arun_episode(engine=None, data={})
