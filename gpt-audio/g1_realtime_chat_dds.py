#!/usr/bin/env python3
"""
Unitree G1 Realtime Audio Chat with Google Gemini Live
Smooth speaker output + microphone input with precise playback tracking
"""

import os, asyncio, json, base64, time, subprocess, re
import audioop
import queue
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
import prompts

from google import genai
from google.genai import types

# Unitree DDS
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

# ALSA microphone
try:
    import alsaaudio
except ImportError:
    print("❌ Error: pyalsaaudio not installed")
    print("   Install: pip install pyalsaaudio")
    exit(1)

load_dotenv()

# ============================================================
# Configuration
# ============================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")
APP_NAME = "realtime_chat"

# System prompt selection
SYSTEM_PROMPT_NAME = "G1_ROBOT"

# Microphone settings (16kHz for Gemini)
MIC_RATE = 16000
MIC_CHANNELS = 1
MIC_CHUNK = 1600  # 100ms chunks
MIC_NAME_PATTERNS = ["N550", "ABKO", "USB"]

# Speaker settings (16kHz for G1)
CHUNK_MS = 50
BYTES_PER_SEC_16K = 16000 * 2
CHUNK_BYTES_16K = BYTES_PER_SEC_16K * CHUNK_MS // 1000
PREBUFFER_MS = 120

# Gemini returns 24kHz, G1 speaker uses 16kHz
class RateConverter24kTo16k:
    def __init__(self):
        self.state = None
    def push(self, pcm16_24k_bytes: bytes) -> bytes:
        out, self.state = audioop.ratecv(pcm16_24k_bytes, 2, 1, 24000, 16000, self.state)
        return out

# ============================================================
# Helpers
# ============================================================
def load_system_prompt():
    prompt = prompts.get_prompt(SYSTEM_PROMPT_NAME)
    print(f"✅ System prompt: {SYSTEM_PROMPT_NAME}")
    return prompt

def find_microphone_device():
    print("🔍 Searching for USB microphone...")
    try:
        output = subprocess.check_output(['arecord', '-l'], universal_newlines=True)
        for line in output.split('\n'):
            match = re.search(r'card (\d+):\s+(\S+)\s+\[([^\]]+)\].*device (\d+)', line)
            if match:
                card_id = match.group(2)
                card_name = match.group(3)
                device_num = match.group(4)
                for pattern in MIC_NAME_PATTERNS:
                    if pattern in card_name or pattern in card_id:
                        device_string = f"plughw:CARD={card_id},DEV={device_num}"
                        print(f"✅ Found: {card_name}")
                        print(f"   Device: {device_string}")
                        return device_string
        print("❌ No USB microphone found")
        return None
    except Exception as e:
        print(f"❌ Error finding microphone: {e}")
        return None

def autodetect_iface():
    try:
        import netifaces
        for iface in netifaces.interfaces():
            addrs = netifaces.ifaddresses(iface).get(netifaces.AF_INET, [])
            for a in addrs:
                ip = a.get('addr')
                if ip and ip.startswith("192.168.123."):
                    return iface
    except Exception:
        pass
    return None

# ============================================================
# Main
# ============================================================
async def main():
    assert GEMINI_API_KEY, "❌ GEMINI_API_KEY not set in .env"

    mic_device = find_microphone_device()
    if not mic_device:
        print("💡 Please connect USB microphone")
        return

    nic = os.getenv("UT_NET_IFACE") or autodetect_iface() or "eth0"
    print(f"[DDS] Initializing on {nic}")
    ChannelFactoryInitialize(0, nic)

    ac = AudioClient()
    ac.Init()
    print("✅ G1 Audio Client initialized")

    try:
        mic = alsaaudio.PCM(
            alsaaudio.PCM_CAPTURE,
            alsaaudio.PCM_NORMAL,
            device=mic_device,
            channels=MIC_CHANNELS,
            rate=MIC_RATE,
            format=alsaaudio.PCM_FORMAT_S16_LE,
            periodsize=MIC_CHUNK
        )
        print("✅ Microphone ready")
    except Exception as e:
        print(f"❌ Microphone failed: {e}")
        return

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
            print("🎙️  G1 GEMINI LIVE CHAT")
            print("="*60)
            print("💡 Speak into your USB microphone")
            print("   AI responds through G1 speaker")
            print("   Press Ctrl+C to exit")
            print("="*60 + "\n")

            resampler = RateConverter24kTo16k()
            buffer16k = bytearray()
            stream_id = str(int(time.time()*1000))
            playing = False
            prebuffered = False
            mic_enabled = True
            is_running = True
            
            playback_queue = deque()
            mic_queue = queue.Queue(maxsize=100)
            executor = ThreadPoolExecutor(max_workers=1)

            def mic_reader_thread():
                while is_running:
                    try:
                        length, data = mic.read()
                        if length > 0:
                            try:
                                mic_queue.put(data, timeout=0.1)
                            except queue.Full:
                                pass
                    except Exception as e:
                        if is_running:
                            print(f"\n⚠️  Mic read error: {e}")
                        break

            executor.submit(mic_reader_thread)

            async def feeder():
                nonlocal playing, prebuffered
                PREBUFFER_BYTES = BYTES_PER_SEC_16K * PREBUFFER_MS // 1000
                while is_running:
                    await asyncio.sleep(0)
                    if not prebuffered and not playing:
                        if len(buffer16k) >= PREBUFFER_BYTES:
                            prebuffered = True
                        else:
                            await asyncio.sleep(0.005)
                            continue
                    if len(buffer16k) >= CHUNK_BYTES_16K:
                        chunk = bytes(buffer16k[:CHUNK_BYTES_16K])
                        del buffer16k[:CHUNK_BYTES_16K]
                        try:
                            ac.PlayStream(APP_NAME, stream_id, chunk)
                        except TypeError:
                            ac.PlayStream(APP_NAME, stream_id, list(chunk))
                        send_time = time.time()
                        chunk_duration = CHUNK_MS / 1000.0
                        playback_queue.append((send_time, chunk_duration))
                        playing = True
                        await asyncio.sleep(CHUNK_MS/1000.0 * 0.9)
                    else:
                        await asyncio.sleep(0.005)

            async def mic_sender():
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
                        await asyncio.sleep(0.01)
                    except Exception as e:
                        if is_running:
                            print(f"\n⚠️  Mic send error: {e}")
                        break

            async def receiver():
                nonlocal playing, stream_id, prebuffered, mic_enabled
                async for msg in session.receive():
                    if not is_running: break

                    if msg.server_content:
                        if msg.server_content.interrupted:
                            print("👂 Interrupted, listening...")
                            ac.PlayStop(APP_NAME)
                            playing = False
                            buffer16k.clear()
                            playback_queue.clear()
                            prebuffered = False
                            mic_enabled = True
                            continue

                        if msg.server_content.model_turn:
                            parts = msg.server_content.model_turn.parts
                            for part in parts:
                                if part.inline_data:
                                    if mic_enabled:
                                        mic_enabled = False
                                        print("🔇 Mic muted (AI speaking)")

                                    pcm24k = part.inline_data.data
                                    pcm16k = resampler.push(pcm24k)
                                    buffer16k.extend(pcm16k)

                                if part.text:
                                    print(part.text, end="", flush=True)

                        if msg.server_content.turn_complete:
                            # Wait for playback to finish
                            while len(buffer16k) > 0:
                                await asyncio.sleep(0.01)
                            
                            current_time = time.time()
                            recent_chunks = list(playback_queue)[-10:] if len(playback_queue) >= 10 else list(playback_queue)
                            total_remaining_time = 0
                            for send_time, chunk_duration in recent_chunks:
                                elapsed = current_time - send_time
                                remaining = chunk_duration - elapsed
                                if remaining < 0: remaining = 0.05
                                total_remaining_time += remaining
                            
                            wait_time = total_remaining_time + 0.5
                            await asyncio.sleep(wait_time)
                            
                            ac.PlayStop(APP_NAME)
                            playing = False
                            prebuffered = False
                            stream_id = str(int(time.time()*1000))
                            playback_queue.clear()
                            mic_enabled = True
                            print("\n🔊 Mic enabled")

            feeder_task = asyncio.create_task(feeder())
            mic_task = asyncio.create_task(mic_sender())
            recv_task = asyncio.create_task(receiver())

            try:
                await asyncio.gather(feeder_task, mic_task, recv_task)
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
            finally:
                is_running = False
                feeder_task.cancel()
                mic_task.cancel()
                recv_task.cancel()
                executor.shutdown(wait=False)

    except Exception as e:
        print(f"\n❌ Connection error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mic.close()
        ac.PlayStop(APP_NAME)
        print("🧹 Cleanup complete")

if __name__ == "__main__":
    asyncio.run(main())
