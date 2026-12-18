"""Offline test of bot.on_photo. NO network, NO real Telegram, NO token, NO fake film.

We inject a fake Update + context and stub run_phase1 to verify handler LOGIC only.
This does NOT prove you sent a photo to a real bot or that a real bot is running.

Usage (venv active): python scripts/test_telegram_handler.py
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bot  # noqa: E402
from pipeline import Phase1Result  # noqa: E402


class FakeMessage:
    def __init__(self, photo, caption="", chat_id=12345):
        self.photo = photo
        self.caption = caption
        self._chat_id = chat_id
        self.texts = []
        self.documents = []

    async def reply_text(self, text, **kw):
        self.texts.append(text)

    async def reply_document(self, document=None, filename=None, **kw):
        self.documents.append(filename)


class FakeTgFile:
    async def download_to_drive(self, path):
        Path(path).write_bytes(b"\xff\xd8\xff\xe0fakejpeg")  # test bytes only; not a real photo


class FakeBot:
    def __init__(self):
        self.actions = []

    async def send_chat_action(self, chat_id=None, action=None):
        self.actions.append((chat_id, action))

    async def get_file(self, file_id):
        self.last_file_id = file_id
        return FakeTgFile()


def make_update(photo, caption="", chat_id=12345):
    msg = FakeMessage(photo, caption, chat_id)
    upd = types.SimpleNamespace(
        message=msg,
        effective_chat=types.SimpleNamespace(id=chat_id),
    )
    return upd, msg


async def main() -> int:
    results = {}
    with tempfile.TemporaryDirectory() as td:
        art = Path(td) / "script.json"
        art.write_text('{"ok": true}', encoding="utf-8")

        called = {}

        async def fake_run_phase1(img_path, **kw):
            called["img_path"] = img_path
            called["kw"] = kw
            called["img_exists"] = Path(img_path).exists()
            return Phase1Result(
                ok=True,
                story={"summary": "test story", "consent_warnings": []},
                script={"title": "T", "logline": "L", "scenes": [{"index": 1}]},
                artifacts=[str(art)],
                film_generated=False,
                film_status="blocked",
            )

        orig = bot.run_phase1
        bot.run_phase1 = fake_run_phase1
        try:
            # authorized chat id (set env-free default empty -> allow all; test explicit)
            photo = [types.SimpleNamespace(file_id="small"), types.SimpleNamespace(file_id="LARGE")]
            upd, msg = make_update(photo, caption="my caption", chat_id=12345)
            ctx = types.SimpleNamespace(bot=FakeBot())

            # simulate allowlist matching
            orig_allowed = bot.ALLOWED_CHAT_ID
            bot.ALLOWED_CHAT_ID = "12345"
            await bot.on_photo(upd, ctx)
            bot.ALLOWED_CHAT_ID = orig_allowed

            results["photo_processed"] = called.get("img_exists", False)
            results["largest_photo_used"] = ctx.bot.last_file_id == "LARGE"
            results["caption_passed"] = called.get("kw", {}).get("extra_context") == "my caption"
            results["style_reference_passed"] = called.get("kw", {}).get("style_reference") == bot.STYLE_REFERENCE
            results["replied_text"] = len(msg.texts) >= 1
            results["artifact_sent"] = msg.documents == ["script.json"]
            results["honest_no_fake_video"] = any("NO film was generated" in t for t in msg.texts)
            results["mentions_3_versions"] = any("Cantonese" in t and "Mandarin" in t and "English" in t for t in msg.texts)
            results["not_authorized_message"] = False

            # unauthorized chat
            upd2, msg2 = make_update(photo, chat_id=999)
            ctx2 = types.SimpleNamespace(bot=FakeBot())
            bot.ALLOWED_CHAT_ID = "12345"
            await bot.on_photo(upd2, ctx2)
            bot.ALLOWED_CHAT_ID = orig_allowed
            results["not_authorized_message"] = any("Not authorized" in t for t in msg2.texts)
            results["unauthorized_did_not_process"] = not msg2.documents

            # honest failure path (no fake output)
            async def boom(img_path, **kw):
                raise RuntimeError("local test failure")
            bot.run_phase1 = boom
            upd3, msg3 = make_update(photo, chat_id=12345)
            ctx3 = types.SimpleNamespace(bot=FakeBot())
            await bot.on_photo(upd3, ctx3)
            results["honest_failure_no_fake_video"] = (
                any("nothing was sent as a film" in t for t in msg3.texts) and not msg3.documents
            )
        finally:
            bot.run_phase1 = orig

    # no video sent anywhere
    results["no_video_document_sent"] = all(
        not any((d or "").lower().endswith((".mp4", ".mov", ".webm")) for d in m.documents)
        for m in [msg, msg2, msg3]
    )

    print("=== OFFLINE TELEGRAM HANDLER TEST ===")
    for k, v in results.items():
        print(f"  {k}: {v}")
    ok = all(results.values())
    print("\nOFFLINE_HANDLER_OK:", ok)
    print("NOTE: proves on_photo logic only; NOT that you sent a photo; NOT a running real bot; NO real Telegram; NO token; NO fake film.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
