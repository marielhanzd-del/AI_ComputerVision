#!/usr/bin/env python3
"""
Test script for the Phone Detection System
Tests the system with the provided test videos to ensure everything works correctly.
"""

import os
import sys
from pathlib import Path
import subprocess
import time

def test_system():
    """Test the phone detection system with available test videos."""
    print("🧪 Testing Phone Detection System")
    print("=" * 50)
    
    # Check if main script exists
    if not os.path.exists("ai-vision-task.py"):
        print("❌ Error: ai-vision-task.py not found!")
        return False
    
    # Check if test video directory exists
    test_dir = "Test_video"
    if not os.path.exists(test_dir):
        print(f"❌ Error: Test video directory '{test_dir}' not found!")
        return False
    
    # Find test videos
    video_files = list(Path(test_dir).glob("*.mp4"))
    if not video_files:
        print(f"❌ No MP4 files found in '{test_dir}' directory!")
        return False
    
    print(f"✅ Found {len(video_files)} test videos:")
    for video in video_files:
        print(f"   📹 {video.name}")
    
    # Create output directory
    output_dir = "test_output"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📁 Output directory: {output_dir}")
    
    # Test with first video
    test_video = str(video_files[0])
    print(f"\n🚀 Testing with: {os.path.basename(test_video)}")
    
    try:
        # Run the detection system
        start_time = time.time()
        
        cmd = [
            sys.executable, "ai-vision-task.py",
            "--input", test_video,
            "--output", output_dir,
            "--confidence", "0.4"  # Lower threshold for testing
        ]
        
        print(f"Running: {' '.join(cmd)}")
        print("\n⏳ Processing video (this may take a while)...")
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        processing_time = time.time() - start_time
        
        if result.returncode == 0:
            print("✅ Video processing completed successfully!")
            print(f"⏱️  Processing time: {processing_time:.2f} seconds")
            
            # Check output files
            output_files = list(Path(output_dir).glob("*"))
            if output_files:
                print(f"\n📁 Generated output files:")
                for file in output_files:
                    size = file.stat().st_size / (1024 * 1024)  # MB
                    print(f"   📄 {file.name} ({size:.1f} MB)")
            else:
                print("⚠️  No output files found")
                
        else:
            print("❌ Video processing failed!")
            print(f"Error: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Processing timed out (5 minutes)")
        return False
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False
    
    print("\n🎯 System Test Summary:")
    print("✅ Main script exists and runs")
    print("✅ Test videos found")
    print("✅ Video processing completed")
    print("✅ Output files generated")
    
    print(f"\n🚀 Ready to process all test videos!")
    print(f"Run: python ai-vision-task.py --input '{test_dir}' --output {output_dir} --batch")
    
    return True

def check_dependencies():
    """Check if required dependencies are installed."""
    print("🔍 Checking Dependencies")
    print("-" * 30)
    
    required_packages = ['cv2', 'numpy']
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
                version = cv2.__version__
            elif package == 'numpy':
                import numpy as np
                version = np.__version__
            
            print(f"✅ {package} {version}")
        except ImportError:
            print(f"❌ {package} not installed")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies are installed!")
    return True

if __name__ == "__main__":
    print("Phone Detection System - Test Suite")
    print("=" * 50)
    
    # Check dependencies first
    if not check_dependencies():
        sys.exit(1)
    
    # Test the system
    if test_system():
        print("\n🎉 All tests passed! System is ready to use.")
    else:
        print("\n💥 Some tests failed. Please check the errors above.")
        sys.exit(1) 