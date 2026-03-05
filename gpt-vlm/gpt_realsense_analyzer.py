#!/usr/bin/env python3
"""
GPT Vision + RealSense D435i Integration (Migrated to Google Gemini)
Real-time scene analysis using Google Gemini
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

import config
import prompts

# Load environment variables
load_dotenv()

# ============================================================
# Gemini Vision Analyzer
# ============================================================

class GeminiRealsenseAnalyzer:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = genai.Client(api_key=api_key)

        # RealSense pipeline
        self.pipeline = None
        self.pipeline_started = False

        # Analysis state
        self.is_running = False
        self.frame_count = 0
        self.analysis_count = 0

        # Timing
        self.start_time = None
        self.last_analysis_time = 0

        # Logging
        self.log_dir = Path(config.LOG_DIR)
        if config.SAVE_IMAGES or config.SAVE_RESPONSES:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def init_realsense(self):
        """Initialize RealSense D435i camera"""
        print("🎥 Initializing RealSense D435i...")

        try:
            self.pipeline = rs.pipeline()
            rs_config = rs.config()

            rs_config.enable_stream(
                rs.stream.depth,
                config.REALSENSE_WIDTH,
                config.REALSENSE_HEIGHT,
                rs.format.z16,
                config.REALSENSE_FPS
            )
            rs_config.enable_stream(
                rs.stream.color,
                config.REALSENSE_WIDTH,
                config.REALSENSE_HEIGHT,
                rs.format.bgr8,
                config.REALSENSE_FPS
            )

            # Start pipeline
            profile = self.pipeline.start(rs_config)
            self.pipeline_started = True
            time.sleep(0.3)

            # Warm-up
            print(f"  - Warming up camera ({config.WARMUP_FRAMES} frames)...")
            for i in range(config.WARMUP_FRAMES):
                self.pipeline.wait_for_frames()
            print("  ✓ Camera ready")

            return True

        except Exception as e:
            print(f"❌ RealSense initialization failed: {e}")
            if self.pipeline_started:
                self.pipeline.stop()
            return False

    def encode_image(self, bgr_image):
        """Encode BGR image to JPEG bytes"""
        _, buffer = cv2.imencode(
            '.jpg',
            bgr_image,
            [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY]
        )
        return buffer.tobytes()

    def get_center_depth(self, depth_frame):
        """Get depth measurement at center of frame"""
        cx = config.REALSENSE_WIDTH // 2
        cy = config.REALSENSE_HEIGHT // 2

        depth_m = depth_frame.get_distance(cx, cy)
        return depth_m if depth_m > 0 else None

    async def analyze_frame(self, bgr_image, depth_m, prompt_template=prompts.SCENE_UNDERSTANDING_KR):
        """Send frame to Gemini for analysis"""

        # Build prompt with depth
        prompt_text = prompts.build_prompt(
            prompt_template,
            depth_m=depth_m,
            include_depth_image=False # depth image not supported in this simplified migration
        )

        # Encode RGB image
        jpeg_bytes = self.encode_image(bgr_image)

        try:
            # API call
            response = await asyncio.to_thread(
                self.client.models.generate_content,
                model=config.GEMINI_MODEL,
                contents=[
                    prompt_text,
                    types.Part.from_bytes(data=jpeg_bytes, mime_type='image/jpeg')
                ]
            )

            # Extract response
            analysis = response.text

            return {
                "success": True,
                "analysis": analysis,
                "prompt": prompt_text,
                "depth_m": depth_m
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "prompt": prompt_text,
                "depth_m": depth_m
            }

    def save_result(self, bgr_image, result, timestamp):
        """Save analysis result and image to disk"""
        if config.SAVE_IMAGES and bgr_image is not None:
            image_path = self.log_dir / f"frame_{timestamp}.jpg"
            cv2.imwrite(str(image_path), bgr_image)

        if config.SAVE_RESPONSES:
            result_path = self.log_dir / f"analysis_{timestamp}.json"
            with open(result_path, 'w') as f:
                json.dump({
                    "timestamp": timestamp,
                    "analysis_count": self.analysis_count,
                    **result
                }, f, indent=2)

    def print_analysis(self, result, analysis_time_ms):
        """Print analysis result to console"""
        if not config.LOG_CONSOLE:
            return

        print("\n" + "=" * 60)
        print(f"Analysis #{self.analysis_count} | {analysis_time_ms:.1f}ms")
        print("=" * 60)

        if result["success"]:
            print(f"\n📍 Depth: {result['depth_m']:.2f}m" if result['depth_m'] else "\n📍 Depth: N/A")
            print(f"\n🤖 Gemini Analysis:\n")
            print(result["analysis"])
        else:
            print(f"\n❌ Error: {result['error']}")

        print("=" * 60)

    async def run(self):
        """Main run loop"""
        if not self.init_realsense():
            print("❌ Failed to initialize camera")
            return

        print("\n" + "=" * 60)
        print("🎥 GEMINI VISION + REALSENSE ANALYZER")
        print("=" * 60)
        print(f"\nConfiguration:")
        print(f"  Model:         {config.GEMINI_MODEL}")
        print(f"  JPEG Quality:  {config.JPEG_QUALITY}%")
        print(f"  Resolution:    {config.REALSENSE_WIDTH}x{config.REALSENSE_HEIGHT}")
        print("\n" + "=" * 60)
        print("Press Ctrl+C to stop")
        print("=" * 60)

        self.is_running = True
        self.start_time = time.time()

        try:
            while self.is_running:
                frames = self.pipeline.wait_for_frames()
                depth_frame = frames.get_depth_frame()
                color_frame = frames.get_color_frame()

                if not depth_frame or not color_frame:
                    continue

                self.frame_count += 1
                color_image = np.asanyarray(color_frame.get_data())
                depth_m = self.get_center_depth(depth_frame)

                analysis_start = time.time()
                result = await self.analyze_frame(color_image, depth_m)
                analysis_end = time.time()
                analysis_time_ms = (analysis_end - analysis_start) * 1000

                self.analysis_count += 1
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                self.save_result(color_image, result, timestamp)
                self.print_analysis(result, analysis_time_ms)

                await asyncio.sleep(1.0 / config.ANALYSIS_FPS)

        except KeyboardInterrupt:
            print("\n\n👋 Stopping analyzer...")
        except Exception as e:
            print(f"\n❌ Runtime error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            await self.cleanup()

    async def cleanup(self):
        """Clean up resources"""
        self.is_running = False
        if self.pipeline_started:
            try:
                self.pipeline.stop()
                print("  ✓ Pipeline stopped")
            except Exception as e:
                print(f"  Warning: Pipeline stop error: {e}")
        print("✓ Analyzer stopped")


# ============================================================
# Main Entry Point
# ============================================================

async def main():
    api_key = config.GEMINI_API_KEY
    if not api_key:
        print("❌ Error: GEMINI_API_KEY not found")
        return

    analyzer = GeminiRealsenseAnalyzer(api_key)
    await analyzer.run()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n👋 Exiting...")
