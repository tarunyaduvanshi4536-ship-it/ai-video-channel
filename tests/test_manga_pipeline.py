"""मंगा-टू-YouTube पाइपलाइन के मुख्य हिस्सों की यूनिट जाँच।"""
import json
import os
import tempfile
import unittest
import zipfile
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from agents import common, edit_agent, manga_panels, manga_watcher, script_agent, voice_agent
from scripts import trigger_kaggle


class MangaPipelineTests(unittest.TestCase):
    def test_detect_and_sort_rtl_panels_without_splitting_heads(self):
        with tempfile.TemporaryDirectory() as tmp:
            page_path = os.path.join(tmp, "page.png")
            img = Image.new("RGB", (800, 1000), "white")
            draw = ImageDraw.Draw(img)
            # टॉप-राइट और टॉप-लेफ्ट पैनल, फिर नीचे पूरा चौड़ा पैनल
            draw.rectangle([420, 40, 760, 440], fill="black")
            draw.rectangle([40, 40, 380, 440], fill="black")
            draw.rectangle([40, 490, 760, 950], fill="black")
            img.save(page_path)

            cbz_path = os.path.join(tmp, "ch1.cbz")
            with zipfile.ZipFile(cbz_path, "w") as zf:
                zf.write(page_path, "001.png")

            panels = manga_panels.extract_manga_panels(cbz_path, os.path.join(tmp, "out"), reading_order="rtl")
            self.assertEqual(len(panels), 3)
            # RTL क्रम: पहले टॉप-राइट (x1 > 350), फिर टॉप-लेफ्ट (x1 < 100), फिर नीचे वाला
            self.assertGreater(panels[0]["bbox"][0], 350)
            self.assertLess(panels[1]["bbox"][0], 100)
            self.assertGreater(panels[2]["bbox"][1], 450)

    def test_word_alignment_and_ass_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            arr = np.zeros(voice_agent.SAMPLE_RATE * 2, dtype=np.float32)
            # 0.2s से 1.6s के बीच सक्रिय आवाज़
            arr[int(0.2 * voice_agent.SAMPLE_RATE):int(1.6 * voice_agent.SAMPLE_RATE)] = 0.2
            words = voice_agent.align_words_proportional("यह एक टेस्ट संवाद है", arr, offset_sec=1.0)
            self.assertEqual(len(words), 5)
            self.assertGreaterEqual(words[0]["start"], 1.1)
            self.assertLessEqual(words[-1]["end"], 2.7)

            ass_path = os.path.join(tmp, "subs.ass")
            edit_agent.build_word_ass(words, ass_path, width=1920, height=1080, lang="hi")
            with open(ass_path, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("Noto Sans Devanagari", content)
            self.assertIn(r"\c&H0000FFFF&", content)

    def test_multilayer_audio_ducking(self):
        sr = voice_agent.SAMPLE_RATE
        voice = np.zeros(sr * 2, dtype=np.float32)
        voice[sr // 2:sr] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            import soundfile as sf
            bgm_path = os.path.join(tmp, "bgm.wav")
            sf.write(bgm_path, np.ones(sr, dtype=np.float32) * 0.4, sr)
            mixed = voice_agent.mix_multilayer_audio(voice, bgm_path=bgm_path)
            self.assertEqual(len(mixed), len(voice))
            self.assertLessEqual(float(np.max(np.abs(mixed))), 0.93)

    def test_manga_watcher_single_active_task_and_history_restart(self):
        with mock.patch("agents.manga_watcher._today_str", return_value="2099-01-01"), \
             mock.patch("agents.manga_watcher.load_history", return_value={"series": {"hero": {"completed_files": ["hero_ch01.cbz"], "last_chapter_num": 1}}, "last_checked": "2099-01-01"}), \
             mock.patch("agents.manga_watcher.save_history"), \
             mock.patch("agents.manga_watcher.list_drive_manga_files", return_value=["hero_ch01.cbz", "hero_ch02.cbz", "other_ch01.cbz"]):
            q = {"tasks": [{"id": "hero_ch01", "manga_file": "hero_ch01.cbz", "status": "finished"}]}
            updated_q, changed = manga_watcher.sync_and_queue_next(q)
            self.assertTrue(changed)
            self.assertEqual(len(updated_q["tasks"]), 2)
            self.assertEqual(updated_q["tasks"][1]["manga_file"], "hero_ch02.cbz")
            self.assertTrue(updated_q["tasks"][1].get("restarted_from_history"))
            self.assertTrue(script_agent.is_manga_task(updated_q["tasks"][1]))

    def test_mangadex_auto_discovery_and_chapter_download(self):
        fake_feed = [
            {"chapter_id": "ch-uuid-1", "chapter_num": 1.0, "chapter_str": "1", "title": "Start"},
            {"chapter_id": "ch-uuid-2", "chapter_num": 2.0, "chapter_str": "2", "title": "Next"},
        ]
        with mock.patch("agents.manga_watcher._today_str", return_value="2099-01-01"), \
             mock.patch("agents.manga_watcher.load_history", return_value={"series": {}, "last_checked": "2099-01-01"}), \
             mock.patch("agents.manga_watcher.save_history"), \
             mock.patch("agents.manga_watcher.list_drive_manga_files", return_value=[]), \
             mock.patch("agents.manga_watcher.discover_mangadex_trending", return_value=[{"mangadex_id": "mx-1", "title": "Estate Rebirth", "original_language": "ko", "reading_order": "webtoon"}]), \
             mock.patch("agents.manga_watcher.get_mangadex_chapters", return_value=fake_feed):
            q = {"tasks": []}
            updated_q, changed = manga_watcher.sync_and_queue_next(q)
            self.assertTrue(changed)
            self.assertEqual(len(updated_q["tasks"]), 1)
            t = updated_q["tasks"][0]
            self.assertEqual(t["mangadex_chapter_id"], "ch-uuid-1")
            self.assertEqual(t["reading_order"], "webtoon")
            self.assertTrue(script_agent.is_manga_task(t))

        with tempfile.TemporaryDirectory() as tmp:
            srv_resp = mock.Mock(status_code=200)
            srv_resp.json.return_value = {
                "baseUrl": "https://img.example",
                "chapter": {"hash": "abc", "data": ["01.png"]},
            }
            img_resp = mock.Mock(status_code=200, content=b"PNGDATA")
            with mock.patch("agents.script_agent.requests.get", side_effect=[srv_resp, img_resp]), \
                 mock.patch("agents.script_agent.time.sleep"):
                out_dir = script_agent._download_mangadex_chapter("ch-uuid-1", os.path.join(tmp, "raw"))
                self.assertTrue(os.path.exists(os.path.join(out_dir, "page_0000.png")))

    def test_memory_cleanup_and_numpy_panel_mode(self):
        with mock.patch.dict(os.environ, {"USE_CV2_PANELS": "0"}):
            self.assertFalse(manga_panels._should_use_cv2())
        common.cleanup_memory()

    def test_trigger_kaggle_auth_and_metadata_resolution(self):
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.dict(os.environ, {
                "KAGGLE_API_TOKEN": "KGAT_testtoken123",
                "KAGGLE_KERNEL_ID": "tarun_dev/my_manga_nb",
                "USERPROFILE": home,
                "HOME": home,
            }, clear=False):
                trigger_kaggle.configure_kaggle_auth()
                self.assertTrue(os.path.exists(os.path.join(home, ".kaggle", "access_token")))
                self.assertEqual(trigger_kaggle.resolve_kernel_id(mock.Mock()), "tarun_dev/my-manga-nb")

        api_mock = mock.Mock()
        api_mock.get_config_value.return_value = None
        api_mock.kernels_list.return_value = [mock.Mock(ref="tarun4536/existing-nb")]
        with mock.patch.dict(os.environ, {"KAGGLE_KERNEL_ID": "", "KAGGLE_USERNAME": ""}, clear=False):
            self.assertEqual(
                trigger_kaggle.resolve_kernel_id(api_mock),
                "tarun4536/ai-video-channel-manga",
            )

    def test_kaggle_notebook_json_valid_and_anti_crash(self):
        nb_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "kaggle_manga_runner.ipynb")
        with open(nb_path, encoding="utf-8") as f:
            nb = json.load(f)
        self.assertGreaterEqual(len(nb["cells"]), 3)
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("/tmp/work", joined)
        self.assertIn("USE_CV2_PANELS", joined)
        self.assertIn("cleanup_memory", joined)

    def test_trigger_kaggle_push_writes_metadata_and_pushes(self):
        with tempfile.TemporaryDirectory() as home:
            nb_file = os.path.join(home, "kaggle_manga_runner.ipynb")
            with open(nb_file, "w", encoding="utf-8") as f:
                json.dump({"cells": []}, f)
            fake_api = mock.Mock()
            fake_api.kernels_pull.side_effect = RuntimeError("not found yet")
            fake_api.kernels_push.return_value = "pushed"
            fake_api.kernels_status.return_value = {"status": "running"}
            fake_kaggle = mock.Mock(api=fake_api)

            pushed_metas = []
            def _capture_push(stage_dir):
                with open(os.path.join(stage_dir, "kernel-metadata.json"), encoding="utf-8") as f:
                    pushed_metas.append(json.load(f))
                return "pushed"
            fake_api.kernels_push.side_effect = _capture_push

            with mock.patch.dict(os.environ, {
                "KAGGLE_API_TOKEN": "KGAT_testtoken123",
                "KAGGLE_KERNEL_ID": "tarun_dev/ai_video_channel_manga",
                "USERPROFILE": home,
                "HOME": home,
            }, clear=False), mock.patch.dict("sys.modules", {"kaggle": fake_kaggle}):
                trigger_kaggle.push_and_trigger(nb_file)

            self.assertEqual(len(pushed_metas), 1)
            self.assertEqual(pushed_metas[0]["id"], "tarun_dev/ai-video-channel-manga")
            self.assertTrue(pushed_metas[0]["enable_gpu"])
            self.assertTrue(pushed_metas[0]["enable_internet"])


if __name__ == "__main__":
    unittest.main()
