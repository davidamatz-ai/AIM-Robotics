#!/usr/bin/env python3
"""
External USB mic/speaker on Unitree G1 + Google Gemini Live
"""

import os, asyncio, json, base64, time, subprocess, re, glob
import queue
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
import prompts

from google import genai
from google.genai import types

try:
    import alsaaudio
except ImportError:
    print("❌ pyalsaaudio not installed. `pip install pyalsaaudio`")
    raise

load_dotenv()

# ----------------- Config -----------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")
SYSTEM_PROMPT_NAME = "JEFFREY"

AUDIO_IN_RATE = 16000
AUDIO_OUT_RATE = 24000
AUDIO_CHANNELS = 1
S16LE_BYTES = 2

MIC_CHUNK_FRAMES = 1600  # 100ms @ 16k
SPEAKER_CHUNK_FRAMES = 1200  # 50ms @ 24k
PREBUFFER_MS = 250
PREBUFFER_BYTES = int(AUDIO_OUT_RATE * S16LE_BYTES * PREBUFFER_MS / 1000)

MIC_NAME_PATTERNS = ["N550", "ABKO", "USB", "Headset", "Microphone"]
SPEAKER_NAME_PATTERNS = ["V720", "Fenda", "USB", "Speaker", "Headphones"]

# ----------------- Helpers -----------------
def load_system_prompt():
    prompt = prompts.get_prompt(SYSTEM_PROMPT_NAME)
    print(f"✅ System prompt: {SYSTEM_PROMPT_NAME}")
    return prompt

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
                dev_str = f"plughw:CARD={card_id},DEV={dev_num}"
                return dev_str, card_num, dev_num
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
            continue
    return False

SPEAKER_PARAMS = {
    "device": None,
    "channels": AUDIO_CHANNELS,
    "rate": AUDIO_OUT_RATE,
    "format": alsaaudio.PCM_FORMAT_S16_LE,
    "periodsize": SPEAKER_CHUNK_FRAMES,
    "mode": alsaaudio.PCM_NONBLOCK,
}

def open_speaker():
    return alsaaudio.PCM(
        alsaaudio.PCM_PLAYBACK,
        SPEAKER_PARAMS["mode"],
        device=SPEAKER_PARAMS["device"],
        channels=SPEAKER_PARAMS["channels"],
        rate=SPEAKER_PARAMS["rate"],
        format=SPEAKER_PARAMS["format"],
        periodsize=SPEAKER_PARAMS["periodsize"],
    )

# ----------------- Main -----------------
async def main():
    assert GEMINI_API_KEY, "❌ GEMINI_API_KEY not set"

    mic_device, mic_card, mic_dev = find_usb_audio_device(MIC_NAME_PATTERNS, "input")
    if not mic_device:
        print("❌ Microphone not found")
        return
    print(f"   🎤 Mic -> {mic_device}")

    speaker_device, speaker_card, speaker_dev = find_usb_audio_device(SPEAKER_NAME_PATTERNS, "output")
    if not speaker_device:
        print("❌ Speaker not found")
        return
    print(f"   🔊 Speaker -> {speaker_device}")

    mic = alsaaudio.PCM(
        alsaaudio.PCM_CAPTURE,
        alsaaudio.PCM_NORMAL,
        device=mic_device,
        channels=AUDIO_CHANNELS,
        rate=AUDIO_IN_RATE,
        format=alsaaudio.PCM_FORMAT_S16_LE,
        periodsize=MIC_CHUNK_FRAMES,
    )

    SPEAKER_PARAMS["device"] = speaker_device
    speaker = open_speaker()

    system_prompt = load_system_prompt()
    client = genai.Client(api_key=GEMINI_API_KEY, http_options={'api_version': 'v1alpha'})

    config = {
        "system_instruction": system_prompt,
        "response_modalities": ["AUDIO"],
    }

    print("🔌 Connecting to Gemini Live...")

    try:
        async with client.aio.live.connect(model=MODEL, config=config) as session:
            print("✅ Connected to Gemini Live API")

            print("\n" + "="*60)
            print("🎙️  REALTIME CHAT (USB mic & speaker + Gemini)")
            print("="*60)
            print("말하면 인식 → 응답은 스피커로 재생")
            print("하드웨어 재생 종료 시점에 정확히 마이크 재개")
            print("Ctrl+C 로 종료")
            print("="*60 + "\n")

            buffer_audio = bytearray()
            mic_enabled = True
            prebuffered = False
            playing = False
            is_running = True

            playback_queue = deque()
            mic_queue = queue.Queue(maxsize=200)
            executor = ThreadPoolExecutor(max_workers=1)

            def mic_reader():
                while is_running:
                    try:
                        nframes, data = mic.read()
                        if nframes > 0:
                            try:
                                mic_queue.put(data, timeout=0.1)
                            except queue.Full:
                                pass
                    except Exception as e:
                        if is_running:
                            print(f"⚠️ Mic read error: {e}")
                        break

            executor.submit(mic_reader)

            async def feeder():
                nonlocal playing, prebuffered, speaker
                BYTES_PER_CHUNK = SPEAKER_CHUNK_FRAMES * S16LE_BYTES
                retry_chunk = None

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
                    elif len(buffer_audio) >= BYTES_PER_CHUNK:
                        chunk = bytes(buffer_audio[:BYTES_PER_CHUNK])
                        del buffer_audio[:BYTES_PER_CHUNK]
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
                            playback_queue.append((time.time(), SPEAKER_CHUNK_FRAMES / AUDIO_OUT_RATE))
                            await asyncio.sleep(0.045)

                    except alsaaudio.ALSAAudioError:
                        retry_chunk = chunk
                        await asyncio.sleep(0.01)
                    except Exception as e:
                        print(f"⚠️ Speaker write error: {e}")
                        await asyncio.sleep(0.05)

            async def mic_sender():
                nonlocal mic_enabled
                while is_running:
                    try:
                        if mic_enabled:
                            try:
                                data = mic_queue.get_nowait()
                                await session.send_realtime_input(audio={"data": data, "mime_type": "audio/pcm"})
                            except queue.Empty:
                                pass
                        else:
                            try:
                                mic_queue.get_nowait()
                            except queue.Empty:
                                pass
                        await asyncio.sleep(0.008)
                    except Exception as e:
                        if is_running:
                            print(f"⚠️ Mic send error: {e}")
                        break

            async def receiver():
                nonlocal mic_enabled, prebuffered, playing, speaker
                async for msg in session.receive():
                    if not is_running: break

                    if msg.server_content:
                        if msg.server_content.interrupted:
                            print("👂 Listening (barge-in)")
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

                            print("⏱️ HW playback monitoring…")
                            checks = 0
                            while speaker_is_playing(speaker_card, speaker_dev):
                                await asyncio.sleep(0.05)
                                checks += 1
                                if checks > 200: break

                            await asyncio.sleep(0.12)
                            playing = False
                            prebuffered = False
                            playback_queue.clear()
                            mic_enabled = True
                            print("\n🔊 Mic enabled\n")

            feeder_t = asyncio.create_task(feeder())
            mic_t = asyncio.create_task(mic_sender())
            recv_t = asyncio.create_task(receiver())

            try:
                await asyncio.gather(feeder_t, mic_t, recv_t)
            finally:
                is_running = False

    except KeyboardInterrupt:
        print("\n👋 Goodbye")
    finally:
        try: mic.close()
        except: pass
        try: speaker.close()
        except: pass

if __name__ == "__main__":
    asyncio.run(main())
