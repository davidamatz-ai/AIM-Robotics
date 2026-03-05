#!/usr/bin/env python3
"""
GPT Vision + G1 Arm Control Integration (Migrated to Google Gemini)
Real-time scene analysis using Google Gemini to control the Unitree G1 Arm.
"""

import asyncio
import pyrealsense2 as rs
import numpy as np
import cv2
import base64
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Unitree SDK 임포트
sys.path.insert(0, '/home/unitree/unitree_sdk2_python')
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient

import config
import prompts

# Load environment variables
load_dotenv()

# ============================================================
# Arm 액션 정의
# ============================================================
ARM_ACTIONS = {
    "two-hand kiss": 11, "two hand kiss": 11, "kiss": 11, "left kiss": 12, "right kiss": 13,
    "hands up": 15, "clap": 17, "high five": 18, "hug": 19,
    "heart": 20, "right heart": 21,
    "reject": 22, "no": 22,
    "x-ray": 24, "xray": 24, "face wave": 25, "high wave": 26, "wave": 26, "shake hand": 27, "shake": 27,
    "release": 99, "release arm": 99, "no_action": -1
}

# ============================================================
# Gemini Vision Analyzer
# ============================================================

class GeminiRealsenseAnalyzer:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = genai.Client(api_key=api_key)
        self.pipeline = None
        self.pipeline_started = False
        self.arm_client = None
        self.arm_is_busy = False 
        self.is_running = False
        self.frame_count = 0
        self.analysis_count = 0
        self.start_time = None
        self.last_analysis_time = 0
        self.log_dir = Path(config.LOG_DIR)
        if config.SAVE_IMAGES or config.SAVE_RESPONSES:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def init_arm_client(self):
        """Initialize Unitree G1 Arm Client"""
        print("🦾 Initializing G1 Arm Client (DDS)...")
        try:
            ChannelFactoryInitialize(0, 'eth0')
            self.arm_client = G1ArmActionClient()
            self.arm_client.SetTimeout(10.0)
            self.arm_client.Init()
            print("  ✓ ArmClient ready")
            return True
        except Exception as e:
            print(f"❌ G1 Arm Client initialization failed: {e}")
            return False

    def init_realsense(self):
        """Initialize RealSense D435i camera"""
        print("🎥 Initializing RealSense D435i...")
        try:
            self.pipeline = rs.pipeline()
            rs_config = rs.config()
            rs_config.enable_stream(rs.stream.depth, config.REALSENSE_WIDTH, config.REALSENSE_HEIGHT, rs.format.z16, config.REALSENSE_FPS)
            rs_config.enable_stream(rs.stream.color, config.REALSENSE_WIDTH, config.REALSENSE_HEIGHT, rs.format.bgr8, config.REALSENSE_FPS)
            profile = self.pipeline.start(rs_config)
            self.pipeline_started = True
            time.sleep(0.3)
            for i in range(config.WARMUP_FRAMES): self.pipeline.wait_for_frames()
            print("  ✓ Camera ready")
            return True
        except Exception as e:
            print(f"❌ RealSense initialization failed: {e}"); return False

    def encode_image(self, bgr_image):
        """Encode BGR image to JPEG bytes"""
        _, buffer = cv2.imencode('.jpg', bgr_image, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
        return buffer.tobytes()

    def get_center_depth(self, depth_frame):
        """Get depth measurement at center of frame"""
        cx, cy = config.REALSENSE_WIDTH // 2, config.REALSENSE_HEIGHT // 2
        depth_m = depth_frame.get_distance(cx, cy)
        return depth_m if depth_m > 0 else None

    async def analyze_frame(self, bgr_image, depth_m, prompt_template):
        """Send frame to Gemini for analysis"""
        prompt_text = prompts.build_prompt(prompt_template, depth_m=depth_m, include_depth_image=False)
        jpeg_bytes = self.encode_image(bgr_image)

        try:
            response = await asyncio.to_thread(
                self.client.models.generate_content,
                model=config.GEMINI_MODEL,
                contents=[prompt_text, types.Part.from_bytes(data=jpeg_bytes, mime_type='image/jpeg')]
            )
            analysis = response.text
            return {"success": True, "analysis": analysis, "prompt": prompt_text, "depth_m": depth_m}
        except Exception as e:
            return {"success": False, "error": str(e), "prompt": prompt_text, "depth_m": depth_m}

    async def execute_robot_action(self, action_command: str):
        """Execute robot arm action"""
        cmd = action_command.strip().lower()
        if self.arm_is_busy: return
        if cmd in ARM_ACTIONS and cmd != "no_action":
            action_id = ARM_ACTIONS[cmd]
            print(f"🤖 VLM Decision: '{cmd}' (ID: {action_id}). Executing...")
            self.arm_is_busy = True
            try:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(None, self.arm_client.ExecuteAction, action_id)
                if result == 0:
                    print(f"✓ Arm action '{cmd}' success!")
                    await asyncio.sleep(0.5)
                    if action_id != 99:
                        await loop.run_in_executor(None, self.arm_client.ExecuteAction, 99)
                else: print(f"✗ Arm action error code: {result}")
            except Exception as e: print(f"Error during arm execution: {e}")
            finally: self.arm_is_busy = False

    def save_result(self, bgr_image, result, timestamp):
        if config.SAVE_IMAGES and bgr_image is not None:
            cv2.imwrite(str(self.log_dir / f"frame_{timestamp}.jpg"), bgr_image)
        if config.SAVE_RESPONSES:
            with open(self.log_dir / f"analysis_{timestamp}.json", 'w') as f:
                json.dump({"timestamp": timestamp, "analysis_count": self.analysis_count, **result}, f, indent=2)

    def print_analysis(self, result, analysis_time_ms):
        if not config.LOG_CONSOLE: return
        print("\n" + "=" * 60 + f"\nAnalysis #{self.analysis_count} | {analysis_time_ms:.1f}ms\n" + "=" * 60)
        if result["success"]:
            print(f"\n📍 Depth: {result['depth_m']:.2f}m\n🤖 Gemini Analysis:\n{result['analysis']}")
        else: print(f"\n❌ Error: {result['error']}")
        print("=" * 60)

    async def run(self):
        if not self.init_realsense(): return
        print("\n" + "=" * 60 + "\n🦾 GEMINI VISION + G1 ARM CONTROLLER\n" + "=" * 60)
        self.is_running, self.start_time = True, time.time()
        try:
            while self.is_running:
                frames = self.pipeline.wait_for_frames()
                df, cf = frames.get_depth_frame(), frames.get_color_frame()
                if not df or not cf: continue
                self.frame_count += 1
                color_image = np.asanyarray(cf.get_data())
                depth_m = self.get_center_depth(df)
                analysis_start = time.time()
                result = await self.analyze_frame(color_image, depth_m, prompt_template=prompts.ARM_ACTION_DECISION_KR)
                analysis_time_ms = (time.time() - analysis_start) * 1000
                self.analysis_count += 1
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                self.save_result(color_image, result, timestamp)
                self.print_analysis(result, analysis_time_ms)
                if result["success"]:
                    await self.execute_robot_action(result["analysis"])
                await asyncio.sleep(0.01)
        except KeyboardInterrupt: pass
        finally: await self.cleanup()

    async def cleanup(self):
        self.is_running = False
        if self.pipeline_started: self.pipeline.stop()
        print("✓ Analyzer stopped")

async def main():
    api_key = config.GEMINI_API_KEY
    if not api_key: return
    analyzer = GeminiRealsenseAnalyzer(api_key)
    if not analyzer.init_arm_client(): return
    try:
        input("Press Enter when robot is ready, or Ctrl+C to abort...")
        await analyzer.run()
    except KeyboardInterrupt: pass

if __name__ == "__main__":
    asyncio.run(main())
