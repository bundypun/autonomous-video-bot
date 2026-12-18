"""Telegram bot entry point (LOCAL-ONLY LLM; transport to Telegram needs internet).

- Photo from you -> local Ollama vision + local Ollama LLM -> story + 3-language
  photoreal screenplay (Mandarin / English / Cantonese; face-by-language).
- Sends back story.json + script.json + honest status.
- DOES NOT send a fake film. Film rendering stays BLOCKED until you install
  open-source local video + lip-sync + TTS backends (see README).

SECURITY:
- TELEGRAM_BOT_TOKEN comes from env / .env. Never committed. Never logged.
- TELEGRAM_ALLOWED_CHAT_ID restricts who can use your bot (strongly recommended).
- Synthetic characters only; no cloning real people; outputs marked AI-generated.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

from pipeline import OUTPUT_DIR, run_phase1

# --- safe logging: never log secrets ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("film-bot")
for noisy in ("httpx", "telegram", "httpcore"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from telegram import Update  # noqa: E402
from telegram.constants import ChatAction  # noqa: E402
from telegram.ext import Application, ContextTypes, MessageHandler, filters  # noqa: E402

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
ALLOWED_CHAT_ID = os.environ.get("TELEGRAM_ALLOWED_CHAT_ID", "").strip()
STYLE_REFERENCE = os.environ.get("STYLE_REFERENCE", os.path.expanduser("~/Desktop/589916970.mp4"))

HONEST_NOTE = (
    "⚠️ Phase-1 only. This is a *local* story analysis + trilingual screenplay "
    "(Mandarin / English / Cantonese; Western-face↔EN, Chinese-face↔ZH/Cantonese; "
    "photoreal real-human style matching your reference; synthetic characters, "
    "not a real person). NO film was generated: no local video-generation, "
    "lip-sync, or voiceover backend is installed, and cloud is disabled. "
    "Outputs are AI-generated; do not use to impersonate real people."
)


def _authorized(update: Update) -> bool:
    if not ALLOWED_CHAT_ID:
        return True  # not recommended; set TELEGRAM_ALLOWED_CHAT_ID
    chat = update.effective_chat
    return chat is not None and str(chat.id) == ALLOWED_CHAT_ID


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or not update.message.photo:
        return
    if not _authorized(update):
        await update.message.reply_text("Not authorized.")
        return

    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    # largest available photo size
    photo = update.message.photo[-1]
    tg_file = await context.bot.get_file(photo.file_id)

    with tempfile.TemporaryDirectory() as td:
        img_path = str(Path(td) / "input.jpg")
        await tg_file.download_to_drive(img_path)

        out_dir = OUTPUT_DIR / str(chat_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            result = await run_phase1(
                img_path,
                style_reference=STYLE_REFERENCE,
                extra_context=(update.message.caption or ""),
                out_dir=out_dir,
            )
        except Exception as e:  # honest failure; never send fake output
            log.exception("Phase-1 failed")
            await update.message.reply_text(
                "Sorry — local Phase-1 failed. Nothing was generated and nothing "
                f"was sent as a film. Reason: {type(e).__name__}: {e}"
            )
            return

        script = result.script
        summary = (
            f"Title: {script.get('title','(untitled)')}\n"
            f"Logline: {script.get('logline','')}\n\n"
            "3 localized versions ready as SCRIPT (not video):\n"
            "• Mandarin (Chinese-face synthetic)\n"
            "• English (Western-face synthetic)\n"
            "• Cantonese (Chinese-face synthetic)\n"
            f"Scenes: {len(script.get('scenes', []))}\n"
            + ("\nConsent warnings: " + "; ".join(result.story.get("consent_warnings", []))
               if result.story.get("consent_warnings") else "")
        )
        await update.message.reply_text(summary + "\n\n" + HONEST_NOTE)

        # send artifacts as documents (script/story JSON); NOT a video
        for art in result.artifacts:
            try:
                with open(art, "rb") as f:
                    await update.message.reply_document(document=f, filename=Path(art).name)
            except Exception:
                log.exception("Failed to send artifact %s", art)


def main() -> None:
    if not BOT_TOKEN:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is not set. Put it in .env (see .env.example) or "
            "export it. Never commit it. (Token is read from env; not logged.)"
        )
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    log.info("Starting LOCAL-only photo->script bot. No cloud LLM. No fake video.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
