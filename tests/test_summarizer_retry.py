import os
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import (
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from src.ai.summarizer import Summarizer
from src.runtime import config


def _make_response(status_code: int, headers: dict[str, str] | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://api-inference.modelscope.cn/v1/chat/completions")
    return httpx.Response(status_code, headers=headers or {}, request=req)


def _make_ok_completion(text: str = "总结内容"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


class SummarizerRetryTests(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key"}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_client_initialized_with_sdk_max_retries_zero(self):
        with patch("src.ai.summarizer.OpenAI") as openai_cls:
            Summarizer()
            openai_cls.assert_called_once()
            _, kwargs = openai_cls.call_args
            self.assertEqual(kwargs.get("max_retries"), 0)

    def test_rate_limit_retries_with_exponential_backoff_then_succeeds(self):
        err = RateLimitError(
            "Too many requests.",
            response=_make_response(429),
            body={"error": {"message": "Too many requests."}},
        )
        with (
            patch("src.ai.summarizer.OpenAI") as openai_cls,
            patch("src.ai.summarizer.time.sleep") as sleep_mock,
            patch("src.ai.summarizer.random.uniform", return_value=0.0),
        ):
            create = openai_cls.return_value.chat.completions.create
            create.side_effect = [err, err, _make_ok_completion("ok")]

            summarizer = Summarizer(max_retries=5, retry_base_delay=15.0, retry_max_delay=120.0)
            summary, model_used = summarizer.summarize("测试课程", "课程正文")

            self.assertEqual(summary, "ok")
            self.assertEqual(model_used, "modelscope/deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(create.call_count, 3)
            self.assertEqual([c.args[0] for c in sleep_mock.call_args_list], [15.0, 30.0])

    def test_timeout_and_server_error_are_retried_then_succeed(self):
        req = httpx.Request("POST", "https://api-inference.modelscope.cn/v1/chat/completions")
        timeout_err = APITimeoutError(request=req)
        server_err = InternalServerError(
            "Server error",
            response=_make_response(500),
            body={"error": {"message": "Server error"}},
        )
        with (
            patch("src.ai.summarizer.OpenAI") as openai_cls,
            patch("src.ai.summarizer.time.sleep") as sleep_mock,
            patch("src.ai.summarizer.random.uniform", return_value=0.0),
        ):
            create = openai_cls.return_value.chat.completions.create
            create.side_effect = [timeout_err, server_err, _make_ok_completion("recovered")]

            summarizer = Summarizer(max_retries=3, retry_base_delay=10.0, retry_max_delay=60.0)
            summary, _ = summarizer.summarize("测试课程", "课程正文")

            self.assertEqual(summary, "recovered")
            self.assertEqual(create.call_count, 3)
            self.assertEqual([c.args[0] for c in sleep_mock.call_args_list], [10.0, 20.0])

    def test_retry_after_header_numeric_and_http_date_clamped(self):
        numeric_err = RateLimitError(
            "Too many requests.",
            response=_make_response(429, headers={"Retry-After": "45"}),
            body={"error": {"message": "Too many requests."}},
        )
        future_dt = datetime.now(timezone.utc) + timedelta(seconds=300)
        date_err = RateLimitError(
            "Too many requests.",
            response=_make_response(429, headers={"retry-after": format_datetime(future_dt)}),
            body={"error": {"message": "Too many requests."}},
        )
        with (
            patch("src.ai.summarizer.OpenAI") as openai_cls,
            patch("src.ai.summarizer.time.sleep") as sleep_mock,
            patch("src.ai.summarizer.random.uniform", return_value=0.0),
        ):
            create = openai_cls.return_value.chat.completions.create
            create.side_effect = [numeric_err, date_err, _make_ok_completion("done")]

            summarizer = Summarizer(max_retries=4, retry_base_delay=15.0, retry_max_delay=120.0)
            summary, _ = summarizer.summarize("测试课程", "课程正文")

            self.assertEqual(summary, "done")
            self.assertEqual([c.args[0] for c in sleep_mock.call_args_list], [45.0, 120.0])

    def test_non_retryable_errors_fail_without_sleeping(self):
        bad_req = BadRequestError(
            "Invalid request",
            response=_make_response(400),
            body={"error": {"message": "Invalid request"}},
        )
        empty_choices = SimpleNamespace(choices=[], usage=None)
        none_content = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None))],
            usage=None,
        )
        blank_content = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="   "))],
            usage=None,
        )

        for side_effect in (
            [bad_req] * 2,
            [empty_choices] * 2,
            [none_content] * 2,
            [blank_content] * 2,
        ):
            with self.subTest(side_effect=side_effect[0]):
                with (
                    patch("src.ai.summarizer.OpenAI") as openai_cls,
                    patch("src.ai.summarizer.time.sleep") as sleep_mock,
                ):
                    create = openai_cls.return_value.chat.completions.create
                    create.side_effect = side_effect

                    summarizer = Summarizer(
                        max_retries=2,
                        retry_base_delay=10.0,
                        retry_max_delay=60.0,
                    )
                    with self.assertRaisesRegex(RuntimeError, "All LLM models failed"):
                        summarizer.summarize("测试课程", "课程正文")

                    self.assertEqual(create.call_count, 2)
                    sleep_mock.assert_not_called()

    def test_exhausting_retries_raises_runtime_error(self):
        err = RateLimitError(
            "Too many requests.",
            response=_make_response(429),
            body={"error": {"message": "Too many requests."}},
        )
        with (
            patch("src.ai.summarizer.OpenAI") as openai_cls,
            patch("src.ai.summarizer.time.sleep") as sleep_mock,
            patch("src.ai.summarizer.random.uniform", return_value=0.0),
        ):
            create = openai_cls.return_value.chat.completions.create
            create.side_effect = err

            summarizer = Summarizer(max_retries=2, retry_base_delay=10.0, retry_max_delay=60.0)
            with self.assertRaisesRegex(RuntimeError, "All LLM models failed"):
                summarizer.summarize("测试课程", "课程正文")

            self.assertEqual(create.call_count, 6)
            self.assertEqual(
                [c.args[0] for c in sleep_mock.call_args_list],
                [10.0, 20.0, 10.0, 20.0],
            )

    def test_falls_back_to_next_model_after_exhausting_retries(self):
        err = RateLimitError(
            "Too many requests.",
            response=_make_response(429),
            body={"error": {"message": "Too many requests."}},
        )
        with (
            patch("src.ai.summarizer.OpenAI") as openai_cls,
            patch("src.ai.summarizer.time.sleep") as sleep_mock,
            patch("src.ai.summarizer.random.uniform", return_value=0.0),
        ):
            create = openai_cls.return_value.chat.completions.create
            create.side_effect = [err, err, err, _make_ok_completion("fallback-ok")]

            summarizer = Summarizer(max_retries=2, retry_base_delay=10.0, retry_max_delay=60.0)
            summary, model_used = summarizer.summarize("测试课程", "课程正文")

            self.assertEqual(summary, "fallback-ok")
            self.assertEqual(model_used, "modelscope/deepseek-ai/DeepSeek-V4.1-Flash-1017")
            self.assertEqual(create.call_count, 4)
            self.assertEqual([c.args[0] for c in sleep_mock.call_args_list], [10.0, 20.0])

    def test_config_deduplicated_and_exposes_retry_constants(self):
        models = [m for p in config.MODEL_PROVIDERS for m in p["models"]]
        self.assertEqual(
            models,
            [
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            ],
        )
        self.assertEqual(config.LLM_MAX_RETRIES, 2)
        self.assertEqual(config.LLM_RETRY_BASE_DELAY, 10.0)
        self.assertEqual(config.LLM_RETRY_MAX_DELAY, 60.0)


if __name__ == "__main__":
    unittest.main()
