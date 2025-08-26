#!/usr/bin/env python3
"""
Quick Start Script for Phone Detection System
Provides an interactive menu for easy video processing.
"""

import os
import sys
from pathlib import Path
import subprocess

def list_test_videos():
    """List available test videos."""
    test_dir = "Test_video"
    if not os.path.exists(test_dir):
        print("❌ Test video directory not found!")
        return []
    
    video_files = list(Path(test_dir).glob("*.mp4"))
    if not video_files:
        print("❌ No MP4 files found in test directory!")
        return []
    
    print(f"\n📹 Found {len(video_files)} test videos:")
    for i, video in enumerate(video_files, 1):
        print(f"   {i}. {video.name}")
    
    return video_files

def process_single_video(video_path, output_dir):
    """Process a single video file."""
    print(f"\n🚀 Processing: {os.path.basename(video_path)}")
    print("⏳ This may take several minutes...")
    
    try:
        cmd = [
            sys.executable, "ai-vision-task.py",
            "--input", str(video_path),
            "--output", output_dir
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Video processing completed successfully!")
            return True
        else:
            print("❌ Video processing failed!")
            print(f"Error: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def process_all_videos(video_files, output_dir):
    """Process all available test videos."""
    print(f"\n🚀 Processing all {len(video_files)} videos...")
    print("⏳ This may take a while...")
    
    success_count = 0
    for i, video in enumerate(video_files, 1):
        print(f"\n📹 Processing {i}/{len(video_files)}: {os.path.basename(video)}")
        
        if process_single_video(video, output_dir):
            success_count += 1
        else:
            print(f"⚠️  Failed to process: {os.path.basename(video)}")
    
    print(f"\n🎯 Processing complete: {success_count}/{len(video_files)} videos successful")
    return success_count

def show_menu():
    """Display the main menu."""
    print("\n" + "="*50)
    print("📱 Phone Detection System - Quick Start")
    print("="*50)
    print("1. Process a single test video")
    print("2. Process all test videos")
    print("3. Test system functionality")
    print("4. Show available test videos")
    print("5. Exit")
    print("-"*50)

def main():
    """Main interactive menu."""
    print("Welcome to the Phone Detection System!")
    
    # Check if main script exists
    if not os.path.exists("ai-vision-task.py"):
        print("❌ Error: ai-vision-task.py not found!")
        print("Please ensure you're in the correct directory.")
        return
    
    # Create output directory
    output_dir = "processed_videos"
    os.makedirs(output_dir, exist_ok=True)
    
    while True:
        show_menu()
        
        try:
            choice = input("Enter your choice (1-5): ").strip()
            
            if choice == "1":
                # Process single video
                video_files = list_test_videos()
                if video_files:
                    try:
                        video_num = int(input(f"Enter video number (1-{len(video_files)}): "))
                        if 1 <= video_num <= len(video_files):
                            selected_video = video_files[video_num - 1]
                            process_single_video(selected_video, output_dir)
                        else:
                            print("❌ Invalid video number!")
                    except ValueError:
                        print("❌ Please enter a valid number!")
                else:
                    print("❌ No test videos available!")
                    
            elif choice == "2":
                # Process all videos
                video_files = list_test_videos()
                if video_files:
                    confirm = input("Process all videos? This may take a while (y/n): ").lower()
                    if confirm in ['y', 'yes']:
                        process_all_videos(video_files, output_dir)
                else:
                    print("❌ No test videos available!")
                    
            elif choice == "3":
                # Test system
                print("\n🧪 Testing system functionality...")
                try:
                    result = subprocess.run([sys.executable, "test_system.py"], 
                                         capture_output=True, text=True)
                    if result.returncode == 0:
                        print("✅ System test completed successfully!")
                    else:
                        print("❌ System test failed!")
                        print(result.stderr)
                except Exception as e:
                    print(f"❌ Error running system test: {e}")
                    
            elif choice == "4":
                # Show available videos
                list_test_videos()
                
            elif choice == "5":
                print("\n👋 Goodbye! Happy phone detecting!")
                break
                
            else:
                print("❌ Invalid choice! Please enter 1-5.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Happy phone detecting!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main() 