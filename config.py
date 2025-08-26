#!/usr/bin/env python3
"""
Configuration file for Phone Detection System
Easy customization of detection parameters and settings.
"""

# Detection Parameters
DETECTION_CONFIG = {
    # Confidence threshold for detections (0.0 - 1.0)
    'confidence_threshold': 0.5,
    
    # Minimum and maximum phone size in pixels
    'min_phone_size': 50,
    'max_phone_size': 300,
    
    # Phone-related classes to detect
    'phone_classes': ['cell phone', 'remote', 'tv', 'laptop'],
    
    # Brightness threshold for active phone detection
    'min_brightness': 100,
    
    # Processing settings
    'process_every_n_frames': 1,  # Process every frame (1) or skip frames (2, 3, etc.)
    'enable_temporal_filtering': True,  # Use temporal analysis for better accuracy
    'enable_size_filtering': True,  # Filter detections by size
    'enable_brightness_filtering': True,  # Filter by screen brightness
}

# Video Processing Settings
VIDEO_CONFIG = {
    # Output video format
    'output_format': 'mp4v',
    
    # Quality settings
    'maintain_original_quality': True,
    'compression_quality': 95,  # 0-100
    
    # Audio settings
    'preserve_audio': True,
    'audio_codec': 'aac',
}

# Model Configuration
MODEL_CONFIG = {
    # Preferred model order
    'model_priority': [
        'yolov4-tiny.weights',
        'yolov4-tiny-custom.weights', 
        'yolov5s.pt',
        'MobileNetSSD_deploy.caffemodel'
    ],
    
    # Model input size
    'input_size': (416, 416),
    
    # Enable GPU acceleration if available
    'enable_gpu': True,
    
    # Fallback to basic detection if no model available
    'enable_fallback': True,
}

# Logging Configuration
LOGGING_CONFIG = {
    'log_level': 'INFO',  # DEBUG, INFO, WARNING, ERROR
    'log_to_file': True,
    'log_file': 'phone_detection.log',
    'log_format': '%(asctime)s - %(levelname)s - %(message)s',
}

# Performance Settings
PERFORMANCE_CONFIG = {
    # Enable progress logging
    'show_progress': True,
    'progress_interval': 100,  # Log progress every N frames
    
    # Memory optimization
    'batch_size': 1,  # Process frames in batches
    'enable_memory_optimization': True,
    
    # Timeout settings
    'processing_timeout': 300,  # 5 minutes timeout for processing
}

# Output Configuration
OUTPUT_CONFIG = {
    # Generate summary reports
    'generate_reports': True,
    'report_format': 'txt',  # txt, json, csv
    
    # Include timestamps in output
    'include_timestamps': True,
    'timestamp_format': 'seconds',  # seconds, frames, both
    
    # Save detection metadata
    'save_metadata': True,
    'metadata_format': 'json',
}

# Phone Usage Analysis
ANALYSIS_CONFIG = {
    # Analyze phone usage patterns
    'analyze_usage_patterns': True,
    
    # Detect usage sessions
    'detect_sessions': True,
    'session_timeout': 5.0,  # seconds between sessions
    
    # Generate usage statistics
    'generate_statistics': True,
    
    # Export analysis results
    'export_analysis': True,
    'export_format': 'json',
}

def get_config():
    """Get the complete configuration dictionary."""
    return {
        'detection': DETECTION_CONFIG,
        'video': VIDEO_CONFIG,
        'model': MODEL_CONFIG,
        'logging': LOGGING_CONFIG,
        'performance': PERFORMANCE_CONFIG,
        'output': OUTPUT_CONFIG,
        'analysis': ANALYSIS_CONFIG,
    }

def update_config(section, key, value):
    """Update a specific configuration value."""
    if section in globals():
        section_config = globals()[section]
        if key in section_config:
            section_config[key] = value
            return True
    return False

def print_config():
    """Print the current configuration."""
    print("Phone Detection System Configuration")
    print("=" * 50)
    
    config = get_config()
    for section_name, section_config in config.items():
        print(f"\n{section_name.upper()}:")
        for key, value in section_config.items():
            print(f"  {key}: {value}")

if __name__ == "__main__":
    print_config() 