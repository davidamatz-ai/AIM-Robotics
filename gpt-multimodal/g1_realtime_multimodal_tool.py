#!/usr/bin/env python3
"""
G1 Realtime Multimodal with Autonomous Arm Control (Google Gemini Live)
"""

import os, asyncio, json, base64, time, subprocess, re, glob, sys
import queue
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from google import genai
from google.genai import types

# ---- Unitree SDK ----
sys.path.insert(0, '/home/unitree/unitree_sdk2_python')
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient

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
MIC_CHUNK_FRAMES = 1600
SPEAKER_CHUNK_FRAMES = 1200
PREBUFFER_MS = config.PREBUFFER_MS
PREBUFFER_BYTES = int(AUDIO_OUT_RATE * S16LE_BYTES * PREBUFFER_MS / 1000)

# Vision
SEND_IMAGES = config.SEND_IMAGES
IMAGE_INTERVAL_SEC = 1.0
JPEG_QUALITY = config.JPEG_QUALITY
RS_WIDTH, RS_HEIGHT, RS_FPS = config.REALSENSE_WIDTH, config.REALSENSE_HEIGHT, config.REALSENSE_FPS
WARMUP_FRAMES = config.WARMUP_FRAMES

MIC_NAME_PATTERNS = config.MIC_NAME_PATTERNS
SPEAKER_NAME_PATTERNS = config.SPEAKER_NAME_PATTERNS

# System prompt
SYSTEM_PROMPT = prompts.get_prompt("G1_AUTONOMOUS_ARM")

# ================== Arm Control ==================
ARM_ACTIONS = {
    "wave": 26, "high wave": 26, "high five": 18, "heart": 20, "right heart": 21,
    "clap": 17, "hug": 19, "hands up": 15, "shake": 27, "shake hand": 27,
    "face wave": 25, "reject": 22, "no": 22, "kiss": 11, "two-hand kiss": 11,
    "left kiss": 12, "right kiss": 13, "x-ray": 24, "xray": 24, "release": 99,
}

g1_arm_client = None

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
                if "state: RUNNING" in s or "state: DRAINING" in s: return True
        except Exception: pass
    return False

def control_g1_arm_sync(gesture: str, action_id: int):
    global g1_arm_client
    try:
        result = g1_arm_client.ExecuteAction(action_id)
        if result == 0:
            print(f"✅ Arm gesture '{gesture}' executed")
            if action_id != 99:
                time.sleep(0.5)
                g1_arm_client.ExecuteAction(99)
        else: print(f"❌ Arm control failed: {result}")
    except Exception as e: print(f"❌ Arm control exception: {e}")

def control_g1_arm(gesture: str) -> dict:
    global g1_arm_client
    gesture_lower = gesture.lower()
    if gesture_lower not in ARM_ACTIONS:
        return {"success": False, "error": f"Unknown gesture: {gesture}"}
    if g1_arm_client is None:
        return {"success": False, "error": "Arm client not initialized"}
    action_id = ARM_ACTIONS[gesture_lower]
    print(f"\n🦾 Starting arm gesture: {gesture} (ID: {action_id})")
    import threading
    threading.Thread(target=control_g1_arm_sync, args=(gesture, action_id), daemon=True).start()
    return {"success": True, "gesture": gesture, "message": f"Performing {gesture}"}

def encode_bgr_to_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok: return None
    return buf.tobytes()

# ================== RealSense ==================
def init_realsense():
    if not HAS_RS: return None
    try:
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
        pipe.start(cfg)
        for _ in range(WARMUP_FRAMES): pipe.wait_for_frames()
        return pipe
    except Exception as e:
        print(f"❌ RealSense init failed: {e}")
        return None

# ================== Main ==================
async def main():
    global g1_arm_client
    assert GEMINI_API_KEY, "❌ Set GEMINI_API_KEY"

    try:
        ChannelFactoryInitialize(0, 'eth0')
        g1_arm_client = G1ArmActionClient()
        g1_arm_client.SetTimeout(10.0)
        g1_arm_client.Init()
    except Exception as e:
        print(f"⚠️  Arm client init failed: {e}")
        g1_arm_client = None

    mic_device, mic_card, mic_dev = find_usb_audio_device(MIC_NAME_PATTERNS, "input")
    spk_device, spk_card, spk_dev = find_usb_audio_device(SPEAKER_NAME_PATTERNS, "output")
    if not mic_device or not spk_device: return

    mic = alsaaudio.PCM(alsaaudio.PCM_CAPTURE, alsaaudio.PCM_NORMAL, device=mic_device, channels=AUDIO_CHANNELS, rate=AUDIO_IN_RATE, format=alsaaudio.PCM_FORMAT_S16_LE, periodsize=MIC_CHUNK_FRAMES)
    def open_speaker(): return alsaaudio.PCM(alsaaudio.PCM_PLAYBACK, alsaaudio.PCM_NONBLOCK, device=spk_device, channels=AUDIO_CHANNELS, rate=AUDIO_OUT_RATE, format=alsaaudio.PCM_FORMAT_S16_LE, periodsize=SPEAKER_CHUNK_FRAMES)
    speaker = open_speaker()

    rs_pipeline = init_realsense() if SEND_IMAGES else None
    client = genai.Client(api_key=GEMINI_API_KEY, http_options={'api_version': 'v1alpha'})

    tools = [types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="control_g1_arm",
            description="Perform a gesture with the robot arm. Combine with voice response.",
            parameters=types.Schema(
                type="OBJECT",
                properties={"gesture": types.Schema(type="STRING", enum=list(ARM_ACTIONS.keys()), description="The gesture to perform")},
                required=["gesture"]
            )
        )
    ])]

    config_session = {
        "system_instruction": SYSTEM_PROMPT,
        "response_modalities": ["AUDIO"],
        "tools": tools,
    }

    try:
        async with client.aio.live.connect(model=MODEL, config=config_session) as session:
            print("✅ Gemini Live connected")
            buffer_audio = bytearray()
            mic_enabled, prebuffered, playing, is_running = True, False, False, True
            retry_chunk, last_image_ts, latest_image = None, 0.0, None
            mic_q = queue.Queue(maxsize=200)
            executor = ThreadPoolExecutor(max_workers=2)

            def mic_reader():
                while is_running:
                    try:
                        nframes, data = mic.read()
                        if nframes > 0:
                            try: mic_q.put(data, timeout=0.1)
                            except queue.Full: pass
                    except: break
            executor.submit(mic_reader)

            def cam_reader():
                nonlocal latest_image
                if not rs_pipeline: return
                while is_running:
                    try:
                        frames = rs_pipeline.wait_for_frames()
                        c = frames.get_color_frame()
                        if c: latest_image = np.asanyarray(c.get_data())
                    except: time.sleep(0.05)
            if rs_pipeline: executor.submit(cam_reader)

            async def feeder():
                nonlocal playing, prebuffered, retry_chunk, speaker
                bytes_per_chunk = SPEAKER_CHUNK_FRAMES * S16LE_BYTES
                while is_running:
                    await asyncio.sleep(0)
                    if not prebuffered and not playing:
                        if len(buffer_audio) >= PREBUFFER_BYTES: prebuffered = True
                        else: await asyncio.sleep(0.005); continue
                    if retry_chunk: chunk, retry_chunk = retry_chunk, None
                    elif len(buffer_audio) >= bytes_per_chunk: chunk = bytes(buffer_audio[:bytes_per_chunk]); del buffer_audio[:bytes_per_chunk]
                    else: await asyncio.sleep(0.004); continue
                    try:
                        written = speaker.write(chunk)
                        if written <= 0: retry_chunk = chunk; await asyncio.sleep(0.01); continue
                        if written * S16LE_BYTES < len(chunk): buffer_audio[:0] = chunk[written*S16LE_BYTES:]; await asyncio.sleep(0.005)
                        else: playing = True; await asyncio.sleep(0.045)
                    except: retry_chunk = chunk; await asyncio.sleep(0.01)

            async def mic_sender():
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
                    except: break

            async def image_injector():
                nonlocal last_image_ts
                while is_running:
                    now = time.time()
                    if (now - last_image_ts) >= IMAGE_INTERVAL_SEC and latest_image is not None:
                        jpeg = encode_bgr_to_jpeg(latest_image)
                        if jpeg:
                            await session.send_realtime_input(media=types.Blob(data=jpeg, mime_type="image/jpeg"))
                            last_image_ts = now
                    await asyncio.sleep(0.1)

            async def receiver():
                nonlocal mic_enabled, prebuffered, playing, speaker
                async for msg in session.receive():
                    if msg.server_content:
                        if msg.server_content.interrupted:
                            try: speaker.close()
                            except: pass
                            speaker = open_speaker()
                            buffer_audio.clear()
                            prebuffered, playing, mic_enabled = False, False, True
                            continue
                        if msg.server_content.model_turn:
                            for part in msg.server_content.model_turn.parts:
                                if part.inline_data:
                                    if mic_enabled: mic_enabled = False
                                    buffer_audio.extend(part.inline_data.data)
                                if part.text: print(part.text, end="", flush=True)
                        if msg.tool_call:
                            for call in msg.tool_call.function_calls:
                                if call.name == "control_g1_arm":
                                    res = control_g1_arm(**call.args)
                                    await session.send_tool_response(function_responses=[types.FunctionResponse(name=call.name, id=call.id, response=res)])
                        if msg.server_content.turn_complete:
                            while len(buffer_audio) > 0: await asyncio.sleep(0.01)
                            while speaker_is_playing(spk_card, spk_dev): await asyncio.sleep(0.05)
                            await asyncio.sleep(0.12)
                            playing, prebuffered, mic_enabled = False, False, True
                            print("\n🔊 Mic enabled")

            await asyncio.gather(feeder(), mic_sender(), image_injector(), receiver())
    except KeyboardInterrupt: pass
    finally:
        is_running = False
        try: mic.close()
        except: pass
        try: speaker.close()
        except: pass
        if rs_pipeline: rs_pipeline.stop()

if __name__ == "__main__":
    asyncio.run(main())
