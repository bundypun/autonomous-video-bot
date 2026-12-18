# Pilot API — drive this machine from another PC

`scripts/pilot_api_server.py` exposes the local WanGP + Kokoro pipeline over
HTTP. The other PC only sends a plan and job commands; **all inference stays on
this machine** and on a shared GPU that is never taken from another user.

- Server: `scripts/pilot_api_server.py` (needs the WanGP venv: fastapi/uvicorn live there)
- Client: `scripts/pilot_api_client.py` (standard library only, runs on Linux/macOS/Windows)

## 1. Start the server (this machine)

```bash
cd /home/yuekun/autonomous-video-bot
TOKEN=$(openssl rand -hex 24)
printf '%s\n' "$TOKEN" > ~/.config/pilot_api_token   # keep it out of shell history/logs
chmod 600 ~/.config/pilot_api_token

PILOT_API_TOKEN="$TOKEN" \
  backends/WanGP/env_venv/bin/python scripts/pilot_api_server.py \
    --host 127.0.0.1 --port 8799
```

Recommended access from the other PC: **SSH tunnel**, no firewall hole.

```bash
# on the other PC
ssh -N -L 8799:127.0.0.1:8799 yuekun@158.132.154.210
# leave that running, then use --server http://127.0.0.1:8799 from the other PC
```

Only if both machines are on a trusted LAN and you accept the exposure:

```bash
# server
... pilot_api_server.py --host 0.0.0.0 --port 8799

# this machine, allow the other PC (example subnet)
sudo ufw allow from 158.132.154.0/22 to any port 8799 proto tcp
```

There is no default token. Requests without the right `X-API-Key`
(or `Authorization: Bearer <token>`) get `401`.

## 2. Use it from the other PC

```bash
export PILOT_API_TOKEN='<token from this machine>'
export PILOT_API_SERVER='http://127.0.0.1:8799'      # via SSH tunnel
# or: http://158.132.154.210:8799                     # direct LAN

python pilot_api_client.py health
python pilot_api_client.py models
```

Upload a plan, then run the whole pipeline (voices → guarded render → assembly):

```bash
python pilot_api_client.py plan --work my_film --plan plan.json
python pilot_api_client.py pipeline --work my_film --steps 30 --gpu 1

# pipeline returns immediately with a job id; follow it:
python pilot_api_client.py wait  pipeline_20261209_201500_ab12cd34
python pilot_api_client.py log   pipeline_20261209_201500_ab12cd34 --tail 80
python pilot_api_client.py work  --work my_film
python pilot_api_client.py download --path my_film/FILM_pilot_zh.mp4 --out FILM.mp4
```

Renders are resumable: re-running `render` (or `pipeline`) skips shots that
already exist. To redo selected shots:

```bash
python pilot_api_client.py render --work my_film --only s01,s17 --steps 30
```

## 3. Endpoints

| Method | Path | Body / query | Purpose |
|---|---|---|---|
| GET | `/health` | — | liveness, no auth |
| GET | `/models` | — | local checkpoints and TTS models with sizes |
| POST | `/plan` | `{work_dir, plan}` | write/replace `output/<work_dir>/plan.json` (validated) |
| GET | `/work` | `?work_dir=` | plan present? shots + probe info, voice manifest, film |
| POST | `/tts` | `{work_dir}` | Kokoro voices from the plan (CPU) |
| POST | `/render` | `{work_dir, steps, only, gpu, min_free_mib, max_util, wait_for_gpu, wait_timeout_s}` | WanGP shots (GPU, guarded) |
| POST | `/assemble` | `{work_dir}` | cards, cuts, captions, music, loudnorm (CPU/ffmpeg) |
| POST | `/pipeline` | same as `/render` | tts → render → assemble as one job |
| GET | `/jobs` | `?limit=` | recent jobs |
| GET | `/jobs/{id}` | — | status, stage, return code, timings |
| GET | `/jobs/{id}/log` | `?tail=` | job log tail (plain text) |
| POST | `/jobs/{id}/cancel` | — | stop a queued/running job (terminates only our process) |
| GET | `/file` | `?path=` | download a file under `output/` |

GPU defaults: `gpu=1`, `min_free_mib=28000`, `max_util=100`, `wait_for_gpu=true`,
`wait_timeout_s=21600`. The server polls every 60 s until the thresholds fit,
then runs through `scripts/gpu_guard.sh` (which re-checks and pins
`CUDA_VISIBLE_DEVICES`). Only one GPU job runs at a time. Set `--no-wait` in the
client to fail fast instead of queueing. Defaults are deliberately permissive
about utilisation because GPU 1 is often used by another user's isaac-sim; raise
the bar with `--max-util 45` if you prefer to wait for a truly idle GPU.

Everything is serialized per job; concurrent `render`/`pipeline` requests queue
on a server-side GPU lock, so two clients cannot oversubscribe the card.

## 4. Plan format

`plan.json` is the same file used by the pilot. Minimum shape:

```json
{
  "language": "zh",
  "resolution": "1280x704",
  "fps": 24,
  "shot_frames": 121,
  "cast": [
    {"id": "narrator", "name": "旁白", "role": "叙述者",
     "look": "warm female narrator voice", "voice_sid": 13, "voice_speed": 0.95,
     "color": "#D8D8D8"},
    {"id": "zhou", "name": "老周", "role": "夜班编辑, 58岁",
     "look": "58-year-old Chinese man, navy cardigan", "voice_sid": 68,
     "voice_speed": 0.88, "color": "#E8C07A"}
  ],
  "base_style": "cinematic 35mm, natural light, ...",
  "shots": [
    {"id": "s01", "title": "清晨的老街", "cast": [],
     "prompt": "Wide cinematic shot ... no text, no watermark",
     "lines": [{"who": "narrator", "text": "清晨五点四十……", "at": 0.3}]}
  ],
  "cards": {
    "title": {"text": "街角新闻", "sub": "一条街的三件小事", "sec": 3.5},
    "end":   {"text": "新闻快报", "sub": "街角的故事，明天继续", "sec": 5.0}
  }
}
```

Validation on `/plan`: 1–200 shots, unique `id` of `[A-Za-z0-9_-]{1,32}`, a
non-empty `prompt`, non-empty `cast`, and a `cards` object. `work_dir` must be a
single safe folder name under `output/`; `api_jobs` is reserved.

## 5. Security checklist

- Keep the token in a file or env var, never in shell history or git.
- Prefer the SSH tunnel; bind to `127.0.0.1` unless the LAN is trusted.
- Rotate the token by restarting the server with a new one.
- `/file` is confined to `output/`; plan shot ids are sanitised so they cannot
  escape the work folder.
- The server never kills or resets other users' GPU processes. `cancel` only
  terminates the process it started.

## 6. Running it as a service (optional)

`~/.config/systemd/user/pilot-api.service`:

```ini
[Unit]
Description=Local video pilot API
After=network.target

[Service]
WorkingDirectory=/home/yuekun/autonomous-video-bot
EnvironmentFile=%h/.config/pilot_api.env
ExecStart=/home/yuekun/autonomous-video-bot/backends/WanGP/env_venv/bin/python scripts/pilot_api_server.py --host 127.0.0.1 --port 8799
Restart=on-failure

[Install]
WantedBy=default.target
```

with `~/.config/pilot_api.env` containing `PILOT_API_TOKEN=...` (mode 600), then:

```bash
systemctl --user daemon-reload
systemctl --user enable --now pilot-api
journalctl --user -u pilot-api -f
```

## 7. Notes / limits

- The API is a thin wrapper: it does not reimplement the pipeline, so behaviour
  matches `docs/WANGP_PILOT_01.md` exactly (same prompts, voices, captions,
  loudness targets, no watermark, no cloud).
- A render job holds the GPU lock for its whole duration (17 shots ≈ 1.5–2.5 h
  on one A6000 at 30 steps). Other CPU jobs (tts/assemble) still run.
- Job history lives in `output/api_jobs/*.json`, logs in `output/api_jobs/logs/`.
  They survive a server restart; jobs that were running are marked `interrupted`.
- Disk guard: `/plan` and `/file` are restricted to `output/`; nothing else on
  the machine is reachable through the API.
