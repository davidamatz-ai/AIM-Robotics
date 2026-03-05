#!/usr/bin/env python3
"""
G1 Realtime Multimodal (Voice + Vision) with Google Gemini Live
"""

import os, asyncio, json, base64, time, subprocess, re, glob
import queue
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from google import genai
from google.genai import types

# ---- Optional: RealSense ----
try:
    import pyrealsense2 as rs
    HAS_RS = True
except Exception:
    HAS_RS = False

# ---- ALSA ----
try:
    import alsaaudio
except ImportError:
    print("❌ pyalsaaudio not installed. `pip install pyalsaaudio`")
    raise

from dotenv import load_dotenv
load_dotenv()

import config
import prompts

# ================== Config from config.py ==================
GEMINI_API_KEY = config.GEMINI_API_KEY
MODEL = config.GEMINI_MODEL

AUDIO_IN_RATE = config.AUDIO_IN_RATE
AUDIO_OUT_RATE = config.AUDIO_OUT_RATE
AUDIO_CHANNELS = config.AUDIO_CHANNELS
S16LE_BYTES = config.S16LE_BYTES
MIC_CHUNK_FRAMES = 1600 # 100ms @ 16k
SPEAKER_CHUNK_FRAMES = 1200 # 50ms @ 24k
PREBUFFER_MS = config.PREBUFFER_MS
PREBUFFER_BYTES = int(AUDIO_OUT_RATE * S16LE_BYTES * PREBUFFER_MS / 1000)

# Vision
SEND_IMAGES = config.SEND_IMAGES
IMAGE_INTERVAL_SEC = 1.0 # Gemini Live recommends ~1 FPS
JPEG_QUALITY = config.JPEG_QUALITY
RS_WIDTH, RS_HEIGHT, RS_FPS = config.REALSENSE_WIDTH, config.REALSENSE_HEIGHT, config.REALSENSE_FPS
WARMUP_FRAMES = config.WARMUP_FRAMES

MIC_NAME_PATTERNS = config.MIC_NAME_PATTERNS
SPEAKER_NAME_PATTERNS = config.SPEAKER_NAME_PATTERNS

# System prompt
SYSTEM_PROMPT = prompts.get_prompt(config.SYSTEM_PROMPT_NAME)

# ================== Helpers ==================
def find_usb_audio_device(patterns, device_type="input"):
    cmd = 'arecord' if device_type == "input" else 'aplay'
    try:
        out = subprocess.check_output([cmd, '-l'], universal_newlines=True)
    except Exception as e:
        print(f"❌ {cmd} -l failed: {e}")
        return None, None, None

    for line in out.splitlines():
        m = re.search(r'card (\d+):\s+(\S+)\s+\[([^\]]+)\].*device (\d+)', line)
        if not m: continue
        card_num, card_id, card_name, dev_num = m.group(1), m.group(2), m.group(3), m.group(4)
        for p in patterns:
            if p in card_name or p in card_id:
                dev = f"plughw:CARD={card_id},DEV={dev_num}"
                return dev, card_num, dev_num
    return None, None, None

def list_status_paths(card_num: str, dev_num: str):
    base = f"/proc/asound/card{card_num}/pcm{dev_num}p"
    return sorted(glob.glob(f"{base}/sub*/status"))

def speaker_is_playing(card_num: str, dev_num: str) -> bool:
    for path in list_status_paths(card_num, dev_num):
        try:
            with open(path, "r") as f:
                s = f.read()
                if "state: RUNNING" in s or "state: DRAINING" in s:
                    return True
        except Exception:
            pass
    return False

def encode_bgr_to_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok: return None
    return buf.tobytes()

# ================== RealSense ==================
def init_realsense():
    if not HAS_RS:
        print("⚠️ pyrealsense2 not available, vision disabled")
        return None
    print("🎥 Initializing RealSense…")
    try:
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
        pipe.start(cfg)
        for _ in range(WARMUP_FRAMES):
            pipe.wait_for_frames()
        print("✅ RealSense ready")
        return pipe
    except Exception as e:
        print(f"❌ RealSense init failed: {e}")
        return None

# ================== Main ==================
async def main():
    assert GEMINI_API_KEY, "❌ Set GEMINI_API_KEY in .env"

    mic_device, mic_card, mic_dev = find_usb_audio_device(MIC_NAME_PATTERNS, "input")
    spk_device, spk_card, spk_dev = find_usb_audio_device(SPEAKER_NAME_PATTERNS, "output")
    if not mic_device or not spk_device:
        print("💡 Connect USB mic & speaker")
        return

    mic = alsaaudio.PCM(
        alsaaudio.PCM_CAPTURE,
        alsaaudio.PCM_NORMAL,
        device=mic_device,
        channels=AUDIO_CHANNELS,
        rate=AUDIO_IN_RATE,
        format=alsaaudio.PCM_FORMAT_S16_LE,
        periodsize=MIC_CHUNK_FRAMES,
    )

    def open_speaker():
        return alsaaudio.PCM(
            alsaaudio.PCM_PLAYBACK,
            alsaaudio.PCM_NONBLOCK,
            device=spk_device,
            channels=AUDIO_CHANNELS,
            rate=AUDIO_OUT_RATE,
            format=alsaaudio.PCM_FORMAT_S16_LE,
            periodsize=SPEAKER_CHUNK_FRAMES,
        )
    speaker = open_speaker()

    rs_pipeline = init_realsense() if SEND_IMAGES else None

    client = genai.Client(api_key=GEMINI_API_KEY, http_options={'api_version': 'v1alpha'})

    config_session = {
        "system_instruction": SYSTEM_PROMPT,
        "response_modalities": ["AUDIO"],
    }

    print("🔌 Connecting to Gemini Live…")

    try:
        async with client.aio.live.connect(model=MODEL, config=config_session) as session:
            print("✅ Gemini Live connected")

            print("\n" + "="*60)
            print("🎙️  GEMINI LIVE 멀티모달(음성+시각) 시작")
            print("말하면 인식 → 응답은 스피커로 재생")
            print("📷 주기적으로 최신 프레임을 실시간 입력으로 주입 (~1 FPS)")
            print("Ctrl+C 로 종료")
            print("="*60 + "\n")

            buffer_audio = bytearray()
            mic_enabled = True
            prebuffered = False
            playing = False
            is_running = True
            retry_chunk = None
            last_image_ts = 0.0
            latest_image = None

            mic_q = queue.Queue(maxsize=200)
            executor = ThreadPoolExecutor(max_workers=2)

            def mic_reader():
                while is_running:
                    try:
                        nframes, data = mic.read()
                        if nframes > 0:
                            try: mic_q.put(data, timeout=0.1)
                            except queue.Full: pass
                    except Exception as e:
                        if is_running: print(f"⚠️ Mic read error: {e}")
                        break
            executor.submit(mic_reader)

            def cam_reader():
                nonlocal latest_image
                if not rs_pipeline: return
                while is_running:
                    try:
                        frames = rs_pipeline.wait_for_frames()
                        c = frames.get_color_frame()
                        if c: latest_image = np.asanyarray(c.get_data())
                    except Exception: time.sleep(0.05)
            if rs_pipeline: executor.submit(cam_reader)

            async def feeder():
                nonlocal playing, prebuffered, retry_chunk, speaker
                bytes_per_chunk = SPEAKER_CHUNK_FRAMES * S16LE_BYTES
                while is_running:
                    await asyncio.sleep(0)
                    if not prebuffered and not playing:
                        if len(buffer_audio) >= PREBUFFER_BYTES:
                            prebuffered = True
                        else:
                            await asyncio.sleep(0.005)
                            continue

                    if retry_chunk is not None:
                        chunk = retry_chunk
                        retry_chunk = None
                    elif len(buffer_audio) >= bytes_per_chunk:
                        chunk = bytes(buffer_audio[:bytes_per_chunk])
                        del buffer_audio[:bytes_per_chunk]
                    else:
                        await asyncio.sleep(0.004)
                        continue

                    try:
                        written_frames = speaker.write(chunk)
                        if written_frames <= 0:
                            retry_chunk = chunk
                            await asyncio.sleep(0.01)
                            continue

                        written_bytes = written_frames * S16LE_BYTES
                        if written_bytes < len(chunk):
                            rest = chunk[written_bytes:]
                            buffer_audio[:0] = rest
                            await asyncio.sleep(0.005)
                        else:
                            playing = True
                            await asyncio.sleep(0.045)
                    except alsaaudio.ALSAAudioError:
                        retry_chunk = chunk
                        await asyncio.sleep(0.01)
                    except Exception as e:
                        print(f"⚠️ Speaker error: {e}")
                        await asyncio.sleep(0.05)

            async def mic_sender():
                nonlocal mic_enabled
                while is_running:
                    try:
                        if mic_enabled:
                            try:
                                data = mic_q.get_nowait()
                                await session.send_realtime_input(audio={"data": data, "mime_type": "audio/pcm"})
                            except queue.Empty: pass
                        else:
                            try: mic_q.get_nowait()
                            except queue.Empty: pass
                        await asyncio.sleep(0.008)
                    except Exception as e:
                        if is_running: print(f"⚠️ Mic send error: {e}")
                        break

            async def image_injector():
                nonlocal last_image_ts
                if not SEND_IMAGES or not rs_pipeline: return
                while is_running:
                    now = time.time()
                    if (now - last_image_ts) >= IMAGE_INTERVAL_SEC and latest_image is not None:
                        jpeg_data = encode_bgr_to_jpeg(latest_image)
                        if jpeg_data:
                            await session.send_realtime_input(media=types.Blob(data=jpeg_data, mime_type="image/jpeg"))
                            last_image_ts = now
                    await asyncio.sleep(0.1)

            async def receiver():
                nonlocal mic_enabled, prebuffered, playing, speaker
                async for msg in session.receive():
                    if not is_running: break

                    if msg.server_content:
                        if msg.server_content.interrupted:
                            print("👂 Listening(바지인)")
                            try: speaker.close()
                            except: pass
                            speaker = open_speaker()
                            buffer_audio.clear()
                            prebuffered = False
                            playing = False
                            mic_enabled = True
                            continue

                        if msg.server_content.model_turn:
                            for part in msg.server_content.model_turn.parts:
                                if part.inline_data:
                                    if mic_enabled:
                                        mic_enabled = False
                                        print("🔇 Mic muted (AI speaking)")
                                    buffer_audio.extend(part.inline_data.data)
                                if part.text:
                                    print(part.text, end="", flush=True)

                        if msg.server_content.turn_complete:
                            while len(buffer_audio) > 0:
                                await asyncio.sleep(0.01)
                            checks = 0
                            while speaker_is_playing(spk_card, spk_dev):
                                await asyncio.sleep(0.05)
                                checks += 1
                                if checks > 200: break
                            await asyncio.sleep(0.12)
                            playing = False
                            prebuffered = False
                            mic_enabled = True
                            print("\n🔊 Mic enabled")

            feeder_t = asyncio.create_task(feeder())
            mic_t = asyncio.create_task(mic_sender())
            img_t = asyncio.create_task(image_injector())
            recv_t = asyncio.create_task(receiver())

            try:
                await asyncio.gather(feeder_t, mic_t, img_t, recv_t)
            finally:
                is_running = False

    except KeyboardInterrupt:
        print("\n👋 Bye")
    finally:
        try: mic.close()
        except: pass
        try: speaker.close()
        except: pass
        if rs_pipeline:
            try: rs_pipeline.stop()
            except: pass

if __name__ == "__main__":
    asyncio.run(main())
