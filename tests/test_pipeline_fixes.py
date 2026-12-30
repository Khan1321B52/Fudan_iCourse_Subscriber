import importlib
import importlib.util
import os
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


REPO_ROOT = Path(__file__).resolve().parents[1]

_STUBBED_MODULES: list[str] = []
_IMPORTED_WITH_STUBS: list[str] = []

_main = None
_database_mod = None
_icourse_mod = None
_lecture_runner_mod = None
_summarizer_mod = None
_transcriber_mod = None
_config_mod = None
_merge_db_mod = None


def _ensure_stub(name: str, attrs: dict | None = None) -> None:
    root = name.split(".", 1)[0]
    if name in sys.modules:
        return
    if root == name:
        try:
            if importlib.util.find_spec(name) is not None:
                return
        except ModuleNotFoundError:
            pass
    elif root not in _STUBBED_MODULES:
        try:
            if importlib.util.find_spec(name) is not None:
                return
        except ModuleNotFoundError:
            pass

    mod = types.ModuleType(name)
    if attrs:
        for key, value in attrs.items():
            setattr(mod, key, value)
    sys.modules[name] = mod
    _STUBBED_MODULES.append(name)

    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        if parent_name in sys.modules:
            setattr(sys.modules[parent_name], child_name, mod)


def _install_missing_stubs() -> None:
    _ensure_stub("numpy")
    _ensure_stub("sherpa_onnx")

    class _RequestException(Exception):
        pass

    _ensure_stub(
        "requests",
        {
            "RequestException": _RequestException,
            "Response": object,
            "Session": object,
        },
    )
    _ensure_stub("requests.exceptions", {"RequestException": _RequestException})

    class _APIError(Exception):
        pass

    class _APIStatusError(_APIError):
        status_code = 500

    _ensure_stub(
        "openai",
        {
            "APIConnectionError": _APIError,
            "APIStatusError": _APIStatusError,
            "APITimeoutError": _APIError,
            "InternalServerError": _APIError,
            "OpenAI": MagicMock,
            "RateLimitError": _APIError,
        },
    )
    _ensure_stub("markdown", {"markdown": lambda text, **_: text})

    class _HtmlFormatter:
        def __init__(self, **_kwargs):
            pass

        def get_style_defs(self, _selector):
            return ""

    _ensure_stub("pygments")
    _ensure_stub("pygments.formatters", {"HtmlFormatter": _HtmlFormatter})
    _ensure_stub("Crypto")
    _ensure_stub("Crypto.Cipher", {"AES": object, "PKCS1_v1_5": object})
    _ensure_stub("Crypto.PublicKey", {"RSA": object})
    _ensure_stub("rapidocr_onnxruntime", {"RapidOCR": object})
    _ensure_stub("imagehash")


def setUpModule() -> None:
    global _main, _database_mod, _icourse_mod, _lecture_runner_mod
    global _summarizer_mod, _transcriber_mod, _config_mod, _merge_db_mod

    _install_missing_stubs()
    before_modules = set(sys.modules)

    _config_mod = importlib.import_module("src.runtime.config")
    _database_mod = importlib.import_module("src.data.database")
    _icourse_mod = importlib.import_module("src.api.icourse")
    _transcriber_mod = importlib.import_module("src.ai.transcriber")
    _lecture_runner_mod = importlib.import_module("src.pipeline.lecture_runner")
    _summarizer_mod = importlib.import_module("src.ai.summarizer")
    _main = importlib.import_module("main")
    _merge_db_mod = importlib.import_module("scripts.merge_db")

    if _STUBBED_MODULES:
        _IMPORTED_WITH_STUBS.extend(
            name for name in sys.modules
            if name not in before_modules
            and (name == "main" or name.startswith(("src.", "scripts.")))
        )


def tearDownModule() -> None:
    for name in reversed(_IMPORTED_WITH_STUBS):
        sys.modules.pop(name, None)
    for name in reversed(_STUBBED_MODULES):
        sys.modules.pop(name, None)
    _IMPORTED_WITH_STUBS.clear()
    _STUBBED_MODULES.clear()


class _FakeProc:
    def __init__(self, returncode: int | None):
        self.returncode = returncode

    def poll(self):
        return self.returncode


class _QuietReporter:
    def __init__(self):
        self.messages: list[str] = []

    def info(self, msg: str) -> None:
        self.messages.append(msg)

    def course_header(self, *_args, **_kwargs) -> None:
        pass

    def course_dedup_skip(self, *_args, **_kwargs) -> None:
        pass

    def course_new_count(self, *_args, **_kwargs) -> None:
        pass

    def course_enumeration_error(self, *_args, **_kwargs) -> None:
        pass

    def lecture_skip_no_video(self, *_args, **_kwargs) -> None:
        pass

    def crawl_courses_start(self, *_args, **_kwargs) -> None:
        pass

    def crawl_courses_done(self, *_args, **_kwargs) -> None:
        pass

    def crawl_courses_failed(self, *_args, **_kwargs) -> None:
        pass


class TranscriberEarlyExitTests(unittest.TestCase):
    def test_video_only_early_exit_waits_for_stderr_thread_and_raises_no_audio(self):
        transcriber = _transcriber_mod.Transcriber(backend="sensevoice", model_dir=".")
        stderr_chunks: list[bytes] = []

        def delayed_stderr():
            time.sleep(0.05)
            stderr_chunks.append(
                b"[out#0/f32le] Output file does not contain any stream\n"
            )

        thread = threading.Thread(target=delayed_stderr, daemon=True)
        thread.start()

        with tempfile.TemporaryDirectory() as tmp:
            missing_path = os.path.join(tmp, "video_only.raw")
            with self.assertRaises(_transcriber_mod.NoAudioStreamError):
                transcriber.transcribe_tail(
                    missing_path,
                    _FakeProc(returncode=234),
                    stderr_chunks,
                    stderr_thread=thread,
                )

    def test_non_audio_stream_early_exit_raises_runtime_error(self):
        transcriber = _transcriber_mod.Transcriber(backend="sensevoice", model_dir=".")
        with tempfile.TemporaryDirectory() as tmp:
            missing_path = os.path.join(tmp, "broken.raw")
            with self.assertRaisesRegex(RuntimeError, "ffmpeg exited \\(rc=1\\)"):
                transcriber.transcribe_tail(
                    missing_path,
                    _FakeProc(returncode=1),
                    [b"Connection reset by peer\n"],
                )


class LectureRunnerVideoOnlyTests(unittest.TestCase):
    def _make_runner(self, db, client, transcriber):
        downloader = MagicMock()
        downloader.get.return_value = SimpleNamespace(
            path="data/audio/100.raw",
            process=_FakeProc(returncode=234),
            stderr_chunks=[b"Output file does not contain any stream"],
            stderr_thread=None,
        )
        scheduler = SimpleNamespace(audio_downloader=downloader)
        reporter = _QuietReporter()
        runner = _lecture_runner_mod.LectureRunner(
            client=client,
            db=db,
            scheduler=scheduler,
            transcriber=transcriber,
            summarizer=MagicMock(),
            reporter=reporter,
        )
        return runner, downloader, reporter

    def test_no_audio_stream_falls_back_to_official_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _database_mod.Database(os.path.join(tmp, "test.db"))
            db.upsert_course("c1", "Course 1", "Teacher")
            db.insert_lecture("100", "c1", "2026-10-13第11-13节", "2026-10-13")

            client = MagicMock()
            client.get_transcript_segments.return_value = [
                {"start_ms": 0, "end_ms": 5000, "text": "官方字幕内容"},
            ]
            transcriber = MagicMock()
            transcriber.transcribe_tail.side_effect = _transcriber_mod.NoAudioStreamError(
                "no audio stream"
            )
            runner, downloader, _ = self._make_runner(db, client, transcriber)

            with patch.object(_config_mod, "USE_OFFICIAL_TRANSCRIPT", False):
                transcript, segments = runner._get_transcript(
                    db.get_lecture("100"), "c1", "100"
                )

            self.assertEqual(transcript, "官方字幕内容")
            self.assertEqual(len(segments), 1)
            self.assertEqual(db.get_lecture("100")["transcript"], "官方字幕内容")
            downloader.release.assert_called_with("100")

    def test_no_audio_stream_without_official_transcript_marks_processed_and_clears_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _database_mod.Database(os.path.join(tmp, "test.db"))
            db.upsert_course("c1", "Course 1", "Teacher")
            db.insert_lecture("101", "c1", "2026-10-20第11-13节", "2026-10-20")
            db.update_error("101", "transcribe", "old failure")

            client = MagicMock()
            client.get_transcript_segments.return_value = []
            transcriber = MagicMock()
            transcriber.transcribe_tail.side_effect = _transcriber_mod.NoAudioStreamError(
                "no audio stream"
            )
            runner, downloader, _ = self._make_runner(db, client, transcriber)

            with patch.object(_config_mod, "USE_OFFICIAL_TRANSCRIPT", False):
                transcript, segments = runner._get_transcript(
                    db.get_lecture("101"), "c1", "101"
                )

            row = db.get_lecture("101")
            self.assertIsNone(transcript)
            self.assertIsNone(segments)
            self.assertIsNotNone(row["processed_at"])
            self.assertIsNone(row["error_stage"])
            self.assertIsNone(row["error_msg"])
            self.assertEqual(row["error_count"], 0)
            downloader.release.assert_called_once_with("101")


class AbandonedLectureEnumerateTests(unittest.TestCase):
    def test_enumerate_skips_processed_and_abandoned_but_keeps_retry_and_new(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _database_mod.Database(os.path.join(tmp, "test.db"))
            db.upsert_course("c1", "Course 1", "Teacher")
            for sid in ("done", "abandoned", "retryable"):
                db.insert_lecture(sid, "c1", sid, "2026-10-01")
            db.mark_processed("done")
            for _ in range(3):
                db.update_error("abandoned", "transcribe", "boom")
            for _ in range(2):
                db.update_error("retryable", "transcribe", "transient")

            self.assertEqual(db.get_abandoned_sub_ids("c1"), {"abandoned"})

            client = MagicMock()
            client.check_alive.return_value = True
            client.get_course_detail.return_value = {
                "title": "Course 1",
                "teacher": "Teacher",
                "lectures": [
                    {"sub_id": "done", "sub_title": "L1", "date": "2026-10-01", "has_playback": True},
                    {"sub_id": "abandoned", "sub_title": "L2", "date": "2026-10-02", "has_playback": True},
                    {"sub_id": "retryable", "sub_title": "L3", "date": "2026-10-03", "has_playback": True},
                    {"sub_id": "brand_new", "sub_title": "L4", "date": "2026-10-04", "has_playback": True},
                ],
            }
            reporter = _QuietReporter()

            with patch.object(_config_mod, "COURSE_IDS", ["c1"]):
                out = _main._enumerate_lectures(client, db, reporter)

            self.assertEqual([item[2]["sub_id"] for item in out], ["retryable", "brand_new"])
            self.assertTrue(any("reached max retry errors" in m for m in reporter.messages))


class CatalogCompletenessTests(unittest.TestCase):
    def _make_course(self, cid: str) -> dict:
        return {"id": cid, "title": f"Course {cid}", "realname": "T", "kkxy_name": "Dept"}

    def test_list_semester_courses_tracks_duplicates_and_server_capped_pages(self):
        client = _icourse_mod.ICourseClient(vpn_session=MagicMock())
        pages = {
            1: {"total": 5, "courses": [self._make_course("1"), self._make_course("2")]},
            2: {"total": 5, "courses": [self._make_course("2"), self._make_course("3")]},
            3: {"total": 5, "courses": [self._make_course("4")]},
        }
        client.get_course_list = MagicMock(side_effect=lambda term, page, per_page: pages[page])

        rows = client.list_semester_courses("25", per_page=500)
        self.assertEqual([r["course_id"] for r in rows], ["1", "2", "3", "4"])
        self.assertEqual(
            client.last_catalog_stats,
            {
                "expected": 5,
                "raw_fetched": 5,
                "unique": 4,
                "duplicates": 1,
                "skipped_no_id": 0,
                "pages_fetched": 3,
                "total_pages": 3,
            },
        )
        self.assertTrue(_main._is_catalog_complete(len(rows), 5, client.last_catalog_stats))

    def test_is_catalog_complete_handles_drift_and_early_stop(self):
        self.assertTrue(
            _main._is_catalog_complete(
                4329, 4333,
                {"raw_fetched": 4329, "pages_fetched": 9, "total_pages": 9},
            )
        )
        self.assertFalse(
            _main._is_catalog_complete(
                4329, 4333,
                {"raw_fetched": 4329, "pages_fetched": 8, "total_pages": 9},
            )
        )
        self.assertFalse(
            _main._is_catalog_complete(
                500, 4333,
                {"raw_fetched": 500, "pages_fetched": 9, "total_pages": 9},
            )
        )
        self.assertFalse(_main._is_catalog_complete(0, 10, None))

    def test_crawl_semester_catalog_saves_catalog_within_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _database_mod.Database(os.path.join(tmp, "test.db"))
            client = MagicMock()
            client.check_alive.return_value = True
            client.discover_terms.return_value = [
                {"code": "25", "name": "2025-20262", "count": 100},
            ]
            client.list_semester_courses.return_value = [
                {"course_id": str(i), "title": f"C{i}", "teacher": "T", "dept": "D"}
                for i in range(99)
            ]
            client.last_catalog_stats = {
                "expected": 100,
                "raw_fetched": 99,
                "unique": 99,
                "duplicates": 0,
                "skipped_no_id": 0,
                "pages_fetched": 1,
                "total_pages": 1,
            }
            reporter = _QuietReporter()
            _main._crawl_semester_catalog(client, db, reporter)

            self.assertEqual(db.list_catalog_terms(), {"2025-20262"})
            self.assertEqual(len(db.list_all_courses("2025-20262")), 99)


class MergeDbPptPagesTests(unittest.TestCase):
    def test_merge_progresses_pending_rows_without_overwriting_terminal_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            local_path = os.path.join(tmp, "local.db")
            remote_path = os.path.join(tmp, "remote.db")
            local_db = _database_mod.Database(local_path)
            remote_db = _database_mod.Database(remote_path)

            for db in (local_db, remote_db):
                db.upsert_course("c1", "Course 1", "Teacher")
                db.insert_lecture("s1", "c1", "L1", "2026-10-01")

            # Remote state
            remote_db.insert_ppt_pages_pending("s1", [
                {"page_num": 1, "created_sec": 10, "pptimgurl": "u1"},
                {"page_num": 2, "created_sec": 20, "pptimgurl": "u2"},
                {"page_num": 3, "created_sec": 30, "pptimgurl": "u3"},
                {"page_num": 4, "created_sec": 40, "pptimgurl": "u4"},
            ])
            remote_db.update_ppt_page_dhash("s1", 1, "old_dhash_1")
            remote_db.update_ppt_page("s1", 3, "remote done text", "done")
            remote_db.update_ppt_page("s1", 4, "noise", "invalid")

            # Local state
            local_db.insert_ppt_pages_pending("s1", [
                {"page_num": 1, "created_sec": 10, "pptimgurl": "u1"},
                {"page_num": 2, "created_sec": 20, "pptimgurl": "u2"},
                {"page_num": 3, "created_sec": 30, "pptimgurl": "u3"},
                {"page_num": 4, "created_sec": 40, "pptimgurl": "u4"},
                {"page_num": 5, "created_sec": 50, "pptimgurl": "u5"},
            ])
            local_db.update_ppt_page("s1", 1, "ocr done text", "done")
            local_db.update_ppt_page_dhash("s1", 2, "new_dhash_2")
            local_db.update_ppt_page("s1", 2, None, "dedup_dropped")
            local_db.update_ppt_page("s1", 3, "stale local text", "done")
            local_db.update_ppt_page("s1", 4, "should not overwrite", "done")
            local_db.update_ppt_page("s1", 5, "local only text", "done")

            local_db.conn.close()
            remote_db.conn.close()

            _merge_db_mod.merge(local_path, remote_path)

            conn = sqlite3.connect(remote_path)
            conn.row_factory = sqlite3.Row
            rows = {
                r["page_num"]: dict(r)
                for r in conn.execute("SELECT * FROM ppt_pages WHERE sub_id='s1'")
            }
            conn.close()

            self.assertEqual(rows[1]["ocr_status"], "done")
            self.assertEqual(rows[1]["text"], "ocr done text")
            self.assertEqual(rows[1]["dhash"], "old_dhash_1")
            self.assertEqual(rows[2]["ocr_status"], "dedup_dropped")
            self.assertEqual(rows[2]["dhash"], "new_dhash_2")
            self.assertEqual(rows[3]["ocr_status"], "done")
            self.assertEqual(rows[3]["text"], "remote done text")
            self.assertEqual(rows[4]["ocr_status"], "invalid")
            self.assertEqual(rows[4]["text"], "noise")
            self.assertEqual(rows[5]["ocr_status"], "done")
            self.assertEqual(rows[5]["text"], "local only text")


class SummarizerEmptyContentTests(unittest.TestCase):
    def test_none_and_blank_content_fail_over_without_sleeping(self):
        for bad_content in (None, "   "):
            with self.subTest(bad_content=bad_content):
                bad_resp = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=bad_content))],
                    usage=None,
                )
                ok_resp = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="ok summary"))],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
                with (
                    patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key"}, clear=False),
                    patch.object(_summarizer_mod, "OpenAI") as openai_cls,
                    patch.object(_summarizer_mod.time, "sleep") as sleep_mock,
                ):
                    create = openai_cls.return_value.chat.completions.create
                    create.side_effect = [bad_resp, ok_resp]
                    summarizer = _summarizer_mod.Summarizer(max_retries=2, retry_base_delay=5.0)
                    summary, model_used = summarizer.summarize("课程", "正文")

                self.assertEqual(summary, "ok summary")
                self.assertEqual(model_used, "modelscope/deepseek-ai/DeepSeek-V4.1-Flash-1017")
                self.assertEqual(create.call_count, 2)
                sleep_mock.assert_not_called()


class WorkflowHygieneTests(unittest.TestCase):
    def test_no_legacy_node20_actions_or_dead_rapidocr_cache(self):
        legacy_refs = (
            "actions/checkout@v4",
            "actions/setup-python@v5",
            "actions/cache@v4",
            "actions/setup-node@v4",
            "actions/configure-pages@v5",
            "actions/upload-pages-artifact@v3",
            "actions/deploy-pages@v4",
        )
        workflows = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
        self.assertTrue(workflows)
        for wf in workflows:
            text = wf.read_text(encoding="utf-8")
            for legacy in legacy_refs:
                self.assertNotIn(legacy, text, f"{wf.name} still references {legacy}")
            self.assertNotIn("~/.cache/rapidocr", text, f"{wf.name} still caches ~/.cache/rapidocr")


if __name__ == "__main__":
    unittest.main()
