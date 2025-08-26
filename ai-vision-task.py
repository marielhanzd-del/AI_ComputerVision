#!/usr/bin/env python3
"""
Phone Detection in Videos
Detects handheld phones in video files and outputs annotated videos with bounding boxes.
"""

import cv2
import numpy as np
import argparse
import os
import json
import sys
from datetime import datetime
from pathlib import Path
import logging
from typing import List, Tuple, Dict, Optional
import time
import shutil
import subprocess

try:
    from ultralytics import YOLO
    _ULTRALYTICS_AVAILABLE = True
except Exception:
    _ULTRALYTICS_AVAILABLE = False

try:
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
except Exception:
    # Fallback logger
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO)
    logger = _logging.getLogger(__name__)

class PhoneDetector:
    """Phone detection using YOLO and custom filtering for handheld phones."""
    
    def __init__(self, model_path: str = None, confidence_threshold: float = 0.5, disable_fallback: bool = False, ultra_model_name: str = 'yolov8n.pt', imgsz: int = 640):
        """
        Initialize the phone detector.
        
        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Minimum confidence for detections
            disable_fallback: If True, do not use heuristic fallback when model is unavailable
            ultra_model_name: Ultralytics model name to use when available
            imgsz: Inference image size for Ultralytics
        """
        self.confidence_threshold = confidence_threshold
        self.phone_detections = []
        self.frame_count = 0
        self.disable_fallback = disable_fallback
        self.ultra_model_name = ultra_model_name
        self.imgsz = imgsz
        self.draw_raw = False
        
        # Initialize YOLO model
        if model_path and os.path.exists(model_path):
            if _ULTRALYTICS_AVAILABLE and model_path.lower().endswith('.pt'):
                # Load Ultralytics model
                self.ultra_model = YOLO(model_path)
                self.model = 'ultralytics'
            else:
                self.model = cv2.dnn.readNetFromDarknet(model_path)
        else:
            # Use default YOLO model for phone detection
            self.model = self._load_default_model()
        
        # Classes to keep (default to 'cell phone')
        self.allowed_classes = {'cell phone'}
        self.disable_size_filter = False
        self.class_names = self._load_class_names()
        
        # Phone detection parameters
        self.min_phone_size = 20  # Minimum size for phone detection
        self.max_phone_size = 2000  # Maximum size for phone detection (looser for high-res)

        # Temporal/motion filters
        self.previous_gray_frame: Optional[np.ndarray] = None
        self.active_tracks: Dict[int, Dict] = {}
        self.next_track_id: int = 1
        self.min_persist_frames: int = 3
        self.roi_motion_threshold: float = 8.0  # mean absolute diff threshold

        # Face detector (optional proximity check)
        self.enable_face_proximity: bool = True
        try:
            face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
            if self.face_cascade.empty():
                self.enable_face_proximity = False
        except Exception:
            self.enable_face_proximity = False

        # Gating options
        self.require_person: bool = False
        self.min_iou_person: float = 0.1
        self.enforce_face: bool = False
        self.last_person_boxes: List[List[int]] = []
    
    def _load_default_model(self):
        """Load default YOLO model for object detection."""
        try:
            # Prefer an Ultralytics small model if available
            if _ULTRALYTICS_AVAILABLE:
                # Auto-download requested model if internet is available; otherwise will raise later
                self.ultra_model = YOLO(self.ultra_model_name)
                return 'ultralytics'
            
            # Fallback: try classic model files
            model_paths = ['yolov4-tiny.weights', 'yolov4-tiny-custom.weights']
            for path in model_paths:
                if os.path.exists(path):
                    return cv2.dnn.readNetFromDarknet(path)
            
            # If no model found, use OpenCV's DNN with a pre-trained model
            logger.warning("No YOLO model found, using OpenCV DNN with MobileNet")
            return self._load_opencv_model()
            
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            return self._load_opencv_model()
    
    def _load_opencv_model(self):
        """Load OpenCV DNN model as fallback."""
        try:
            # Use OpenCV's DNN with MobileNet SSD
            model_path = "MobileNetSSD_deploy.caffemodel"
            config_path = "MobileNetSSD_deploy.prototxt"
            
            if os.path.exists(model_path) and os.path.exists(config_path):
                net = cv2.dnn.readNetFromCaffe(config_path, model_path)
                return net
            else:
                logger.warning("OpenCV model files not found, using basic detection")
                return None
        except Exception as e:
            logger.error(f"Error loading OpenCV model: {e}")
            return None
    
    def _load_class_names(self):
        """Load class names for the model."""
        try:
            # COCO class names
            class_names = [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
                'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
                'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
                'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
                'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
                'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
                'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
                'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
                'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
            ]
            return class_names
        except Exception as e:
            logger.error(f"Error loading class names: {e}")
            return []
    
    def detect_phones(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect phones in a single frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of detection dictionaries with bounding boxes and confidence
        """
        # Ultralytics path
        if self.model == 'ultralytics' and hasattr(self, 'ultra_model'):
            try:
                results = self.ultra_model.predict(source=frame, imgsz=self.imgsz, conf=self.confidence_threshold, verbose=False)
                detections: List[Dict] = []
                person_boxes: List[List[int]] = []
                if results:
                    res = results[0]
                    names = res.names
                    h, w = frame.shape[:2]
                    for box in res.boxes:
                        cls_id = int(box.cls.item())
                        cls_name = names.get(cls_id, str(cls_id)).lower()
                        conf = float(box.conf.item())
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
                        bw, bh = x2 - x1, y2 - y1
                        # Track persons for gating
                        if cls_name == 'person':
                            person_boxes.append([x1, y1, x2, y2])
                        # Keep only allowed classes for output detections
                        if (not self.allowed_classes or cls_name in self.allowed_classes) and conf >= self.confidence_threshold:
                            # Apply size filter if enabled
                            if self.disable_size_filter or (self.min_phone_size < bw < self.max_phone_size and self.min_phone_size < bh < self.max_phone_size):
                                detections.append({'bbox': [int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))], 'confidence': conf, 'class': cls_name, 'class_id': cls_id})
                # Save person boxes for gating in filter step
                self.last_person_boxes = person_boxes
                return detections
            except Exception as e:
                logger.warning(f"Ultralytics inference failed, falling back. Reason: {e}")
                # Continue to fallback paths
        
        if self.model is None:
            if self.disable_fallback:
                return []
            return self._basic_phone_detection(frame)
        
        try:
            # Prepare frame for model input
            blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
            self.model.setInput(blob)
            
            # Get detections
            if hasattr(self.model, 'forward'):
                outputs = self.model.forward()
            else:
                # For OpenCV DNN
                outputs = self.model.forward()
            
            # Process detections
            detections = self._process_detections(frame, outputs)
            return detections
            
        except Exception as e:
            logger.error(f"Error in phone detection: {e}")
            return self._basic_phone_detection(frame)
    
    def _basic_phone_detection(self, frame: np.ndarray) -> List[Dict]:
        """Basic phone detection using color and shape analysis as fallback."""
        detections = []
        
        try:
            # Convert to different color spaces for better detection
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Look for rectangular objects with phone-like characteristics
            # This is a simplified approach - in production, use a trained model
            
            # Edge detection
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Filter by area
                area = cv2.contourArea(contour)
                if area < 1500 or area > 50000:  # Stricter min area
                    continue
                
                # Approximate contour to polygon
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                # Look for rectangular shapes (4 corners)
                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Check aspect ratio (phones are typically rectangular)
                    aspect_ratio = w / h
                    # Prefer portrait phone shapes; allow a narrow range
                    if 0.4 < aspect_ratio < 0.85 and h > w:
                        # Basic confidence based on shape similarity
                        confidence = 0.35  # Slightly higher for stricter shapes
                        
                        detections.append({
                            'bbox': [x, y, x + w, y + h],
                            'confidence': confidence,
                            'class': 'cell phone',
                            'class_id': 77  # COCO class ID for cell phone
                        })
            
        except Exception as e:
            logger.error(f"Error in basic phone detection: {e}")
        
        return detections
    
    def _process_detections(self, frame: np.ndarray, outputs) -> List[Dict]:
        """Process model outputs to extract phone detections."""
        detections = []
        
        try:
            height, width = frame.shape[:2]
            
            # Process YOLO outputs
            for detection in outputs:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.confidence_threshold:
                    # Check if it's an allowed class
                    if class_id < len(self.class_names):
                        class_name = self.class_names[class_id]
                        class_name_l = class_name.lower()
                        if (not self.allowed_classes or class_name_l in self.allowed_classes):
                            # Get bounding box coordinates
                            center_x = int(detection[0] * width)
                            center_y = int(detection[1] * height)
                            w = int(detection[2] * width)
                            h = int(detection[3] * height)
                            
                            # Convert to [x1, y1, x2, y2] format
                            x1 = max(0, center_x - w // 2)
                            y1 = max(0, center_y - h // 2)
                            x2 = min(width, center_x + w // 2)
                            y2 = min(height, center_y + h // 2)
                            
                            # Filter by size
                            if self.disable_size_filter or (self.min_phone_size < w < self.max_phone_size and self.min_phone_size < h < self.max_phone_size):
                                detections.append({
                                    'bbox': [x1, y1, x2, y2],
                                    'confidence': float(confidence),
                                    'class': class_name,
                                    'class_id': int(class_id)
                                })
            
        except Exception as e:
            logger.error(f"Error processing detections: {e}")
        
        return detections
    
    def filter_phone_usage(self, detections: List[Dict], frame: np.ndarray) -> List[Dict]:
        """
        Filter detections to only include active phone usage.
        
        Args:
            detections: Raw detections from the model
            frame: Current frame for additional analysis
            
        Returns:
            Filtered detections for active phone usage
        """
        filtered_detections: List[Dict] = []
        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Optional face detection (for proximity)
        faces = []
        if self.enable_face_proximity:
            try:
                faces = self.face_cascade.detectMultiScale(current_gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            except Exception:
                faces = []

        # Evaluate detections
        for detection in detections:
            x1, y1, x2, y2 = map(int, detection['bbox'])
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # Person-overlap gating (if enabled and person boxes available)
            if self.require_person and len(self.last_person_boxes) > 0:
                def iou(boxA, boxB):
                    ax1, ay1, ax2, ay2 = boxA
                    bx1, by1, bx2, by2 = boxB
                    inter_x1 = max(ax1, bx1)
                    inter_y1 = max(ay1, by1)
                    inter_x2 = min(ax2, bx2)
                    inter_y2 = min(ay2, by2)
                    inter_w = max(0, inter_x2 - inter_x1)
                    inter_h = max(0, inter_y2 - inter_y1)
                    inter_area = inter_w * inter_h
                    areaA = max(0, (ax2 - ax1)) * max(0, (ay2 - ay1))
                    areaB = max(0, (bx2 - bx1)) * max(0, (by2 - by1))
                    union = areaA + areaB - inter_area
                    return (inter_area / union) if union > 0 else 0.0
                overlaps_person = any(iou([x1, y1, x2, y2], pb) >= self.min_iou_person for pb in self.last_person_boxes)
                if not overlaps_person:
                    continue

            # Motion check vs previous frame
            motion_ok = True
            if self.previous_gray_frame is not None:
                prev_roi = self.previous_gray_frame[y1:y2, x1:x2]
                if prev_roi.size == roi.shape[0] * roi.shape[1]:
                    gray_roi = current_gray[y1:y2, x1:x2]
                    diff = cv2.absdiff(gray_roi, prev_roi)
                    mean_diff = float(np.mean(diff))
                    motion_ok = mean_diff >= self.roi_motion_threshold

            # Active usage heuristic (confidence or brightness) and motion
            roi_active = self._is_active_phone_usage(roi, detection)
            if not (roi_active and motion_ok):
                continue

            # Face proximity (optional): accept if near any detected face
            if self.enable_face_proximity and len(faces) > 0:
                near_face = False
                for (fx, fy, fw, fh) in faces:
                    # Compute center distance between phone bbox and face bbox
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    fcx = fx + fw // 2
                    fcy = fy + fh // 2
                    dist = np.hypot(cx - fcx, cy - fcy)
                    # Threshold relative to face size
                    if dist < max(fw, fh) * 1.5:
                        near_face = True
                        break
                if self.enforce_face and not near_face:
                    # Require face proximity strictly
                    continue
                elif not near_face:
                    # If not near a face, still allow if detection confidence is strong
                    if detection.get('confidence', 0.0) < max(0.35, self.confidence_threshold):
                        continue

            filtered_detections.append(detection)

        # Update previous frame for motion next iteration
        self.previous_gray_frame = current_gray

        # Temporal persistence: keep detections that persist across frames
        persisted: List[Dict] = self._apply_temporal_persistence(filtered_detections)
        return persisted

    def _apply_temporal_persistence(self, detections: List[Dict]) -> List[Dict]:
        """Keep detections that persist for at least min_persist_frames using simple IoU matching."""
        def iou(boxA, boxB) -> float:
            ax1, ay1, ax2, ay2 = boxA
            bx1, by1, bx2, by2 = boxB
            inter_x1 = max(ax1, bx1)
            inter_y1 = max(ay1, by1)
            inter_x2 = min(ax2, bx2)
            inter_y2 = min(ay2, by2)
            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            areaA = max(0, (ax2 - ax1)) * max(0, (ay2 - ay1))
            areaB = max(0, (bx2 - bx1)) * max(0, (by2 - by1))
            union = areaA + areaB - inter_area
            return (inter_area / union) if union > 0 else 0.0

        updated_tracks: Dict[int, Dict] = {}
        accepted: List[Dict] = []
        iou_threshold = 0.3

        # Match detections to existing tracks
        for det in detections:
            best_track_id = None
            best_iou = 0.0
            for track_id, track in self.active_tracks.items():
                score = iou(det['bbox'], track['bbox'])
                if score > best_iou:
                    best_iou = score
                    best_track_id = track_id
            if best_iou >= iou_threshold and best_track_id is not None:
                track = self.active_tracks[best_track_id]
                track['bbox'] = det['bbox']
                track['age'] += 1
                track['hits'] += 1
                updated_tracks[best_track_id] = track
                if track['hits'] >= self.min_persist_frames:
                    accepted.append(det)
            else:
                # New track
                tid = self.next_track_id
                self.next_track_id += 1
                updated_tracks[tid] = {'bbox': det['bbox'], 'age': 1, 'hits': 1}
                # Do not accept immediately; wait for persistence

        # Keep only recent tracks (age cap)
        self.active_tracks = {tid: tr for tid, tr in updated_tracks.items() if tr['age'] <= (self.min_persist_frames + 5)}
        return accepted
    
    def _is_active_phone_usage(self, roi: np.ndarray, detection: Dict) -> bool:
        """
        Determine if the detected object represents active phone usage.
        
        Args:
            roi: Region of interest (phone area)
            detection: Detection information
            
        Returns:
            True if active phone usage is detected
        """
        try:
            # Convert ROI to grayscale
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Check for screen brightness (active phones have bright screens)
            mean_brightness = np.mean(gray_roi)
            
            # Check for motion/activity in the region
            # This is a simplified approach - in production, use temporal analysis
            
            # Basic heuristics for active phone usage:
            # - Accept if model confidence meets the threshold
            if detection.get('confidence', 0.0) >= max(0.3, self.confidence_threshold):
                return True
            # - Or accept if brightness suggests an active screen (more permissive)
            if mean_brightness > 95:
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error in active phone usage detection: {e}")
            return True  # Default to accepting detection if analysis fails
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame.
        
        Args:
            frame: Input frame
            detections: List of detections to draw
            
        Returns:
            Frame with drawn detections
        """
        annotated_frame = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class']
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Draw bounding box
            color = (0, 255, 0)  # Green for phones
            thickness = 2
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label background
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated_frame
    
    def process_video(self, input_path: str, output_path: str) -> Dict:
        """
        Process a video file for phone detection.
        
        Args:
            input_path: Path to input video file
            output_path: Path to output video file
            
        Returns:
            Dictionary with processing results and statistics
        """
        logger.info(f"Processing video: {input_path}")
        
        # Open input video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise RuntimeError(f"Failed to open video writer for output path: {output_path}")
        
        # Processing statistics
        stats = {
            'total_frames': total_frames,
            'processed_frames': 0,
            'frames_with_phones': 0,
            'total_detections': 0,
            'phone_usage_timestamps': [],
            'start_time': time.time()
        }
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                stats['processed_frames'] += 1
                
                # Process every frame (can be optimized for performance)
                detections = self.detect_phones(frame)
                
                # Filter for active phone usage
                filtered_detections = self.filter_phone_usage(detections, frame)
                
                # Update statistics
                if filtered_detections:
                    stats['frames_with_phones'] += 1
                    stats['total_detections'] += len(filtered_detections)
                    
                    # Log timestamp of phone usage
                    timestamp = frame_count / fps
                    stats['phone_usage_timestamps'].append({
                        'frame': frame_count,
                        'timestamp': timestamp,
                        'detections': len(filtered_detections)
                    })
                
                # Draw detections on frame
                if self.draw_raw:
                    annotated_frame = self.draw_detections(frame, detections)
                else:
                    annotated_frame = self.draw_detections(frame, filtered_detections)
                
                # Write frame to output video
                out.write(annotated_frame)
                
                # Progress logging
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
        
        finally:
            cap.release()
            out.release()
        
        # Calculate processing time
        stats['processing_time'] = time.time() - stats['start_time']
        stats['fps_processed'] = stats['processed_frames'] / stats['processing_time']
        
        logger.info(f"Video processing completed in {stats['processing_time']:.2f} seconds")
        logger.info(f"Average processing speed: {stats['fps_processed']:.2f} FPS")
        
        return stats

def generate_summary_report(stats: Dict, output_path: str):
    """Generate a summary report of phone detection results."""
    report_path = output_path.replace('.mp4', '_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("Phone Detection Summary Report\n")
        f.write("=" * 40 + "\n\n")
        
        f.write(f"Processing Statistics:\n")
        f.write(f"- Total frames processed: {stats['total_frames']}\n")
        f.write(f"- Frames with phone usage: {stats['frames_with_phones']}\n")
        f.write(f"- Total phone detections: {stats['total_detections']}\n")
        f.write(f"- Phone usage percentage: {(stats['frames_with_phones']/stats['total_frames']*100):.2f}%\n\n")
        
        f.write(f"Performance Metrics:\n")
        f.write(f"- Processing time: {stats['processing_time']:.2f} seconds\n")
        f.write(f"- Processing speed: {stats['fps_processed']:.2f} FPS\n")
        f.write(f"- Real-time factor: {stats['fps_processed']/30:.2f}x\n\n")
        
        f.write(f"Phone Usage Timeline:\n")
        for entry in stats['phone_usage_timestamps']:
            f.write(f"- Frame {entry['frame']}: {entry['timestamp']:.2f}s ({entry['detections']} detections)\n")
    
    logger.info(f"Summary report saved to: {report_path}")

def mux_audio_from_source_to_output(source_video_path: str, annotated_video_path: str) -> Optional[str]:
    """If ffmpeg is available, mux original audio into the annotated video as a new file, return new path."""
    try:
        if shutil.which('ffmpeg') is None:
            logger.warning('ffmpeg not found; skipping audio preservation')
            return None
        output_with_audio = annotated_video_path.replace('.mp4', '_audio.mp4')
        cmd = [
            'ffmpeg', '-y',
            '-i', annotated_video_path,
            '-i', source_video_path,
            '-map', '0:v:0', '-map', '1:a:0?',
            '-c:v', 'copy', '-c:a', 'aac',
            output_with_audio
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # Replace original annotated file with audio-preserved version
        os.replace(output_with_audio, annotated_video_path)
        logger.info('Audio track preserved via ffmpeg')
        return annotated_video_path
    except Exception as e:
        logger.warning(f'Audio preservation failed: {e}')
        return None

def main():
    """Main function to run phone detection on videos."""
    parser = argparse.ArgumentParser(description='Phone Detection in Videos')
    parser.add_argument('--input', '-i', required=True, help='Input video file or directory')
    parser.add_argument('--output', '-o', required=True, help='Output directory for processed videos')
    parser.add_argument('--model', '-m', help='Path to custom YOLO model weights')
    parser.add_argument('--confidence', '-c', type=float, default=0.6, help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--batch', '-b', action='store_true', help='Process all videos in input directory')
    parser.add_argument('--min-size', type=int, default=20, help='Minimum phone bbox size in pixels')
    parser.add_argument('--max-size', type=int, default=2000, help='Maximum phone bbox size in pixels')
    parser.add_argument('--disable-fallback', action='store_true', help='Disable heuristic fallback when no model is available')
    parser.add_argument('--classes', type=str, default='cell phone', help="Comma-separated class names to keep (e.g., 'cell phone'); use 'any' to keep all")
    parser.add_argument('--disable-size-filter', action='store_true', help='Do not filter by bounding box size')
    parser.add_argument('--ultra-model', type=str, default='yolov8n.pt', help='Ultralytics model variant, e.g., yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8x.pt')
    parser.add_argument('--imgsz', type=int, default=960, help='Ultralytics inference image size')
    parser.add_argument('--draw-raw', action='store_true', help='Draw raw model detections instead of filtered active-usage ones')
    parser.add_argument('--require-person', action='store_true', help='Require phone bbox overlap with a detected person')
    parser.add_argument('--min-iou-person', type=float, default=0.1, help='Minimum IoU with person bbox to accept a phone detection')
    parser.add_argument('--enforce-face', action='store_true', help='Require phone to be near a detected face')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Initialize phone detector
    detector = PhoneDetector(model_path=args.model, confidence_threshold=args.confidence, disable_fallback=args.disable_fallback, ultra_model_name=args.ultra_model, imgsz=args.imgsz)
    detector.min_phone_size = max(0, args.min_size)
    detector.max_phone_size = max(detector.min_phone_size + 1, args.max_size)
    detector.disable_size_filter = bool(args.disable_size_filter)
    detector.draw_raw = bool(args.draw_raw)
    detector.require_person = bool(args.require_person)
    detector.min_iou_person = float(args.min_iou_person)
    detector.enforce_face = bool(args.enforce_face)
    if args.classes.strip().lower() == 'any':
        detector.allowed_classes = set()
    else:
        detector.allowed_classes = {c.strip().lower() for c in args.classes.split(',') if c.strip()}
    
    if args.batch and os.path.isdir(args.input):
        # Process all videos in directory
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(Path(args.input).glob(f'*{ext}'))
        
        logger.info(f"Found {len(video_files)} video files to process")
        
        for video_file in video_files:
            try:
                output_file = os.path.join(args.output, f"processed_{video_file.name}")
                logger.info(f"Processing: {video_file.name}")
                
                stats = detector.process_video(str(video_file), output_file)
                # Try to preserve audio
                mux_audio_from_source_to_output(str(video_file), output_file)
                generate_summary_report(stats, output_file)
                
                logger.info(f"Completed: {video_file.name}")
                
            except Exception as e:
                logger.error(f"Error processing {video_file.name}: {e}")
    
    else:
        # Process single video file
        if not os.path.isfile(args.input):
            logger.error(f"Input file not found: {args.input}")
            return
        
        try:
            # If output is a directory (which we created above), write the processed file into it
            input_name = Path(args.input).name
            output_file = os.path.join(args.output, f"processed_{input_name}")
            stats = detector.process_video(args.input, output_file)
            # Try to preserve audio
            mux_audio_from_source_to_output(args.input, output_file)
            generate_summary_report(stats, output_file)
            
        except Exception as e:
            logger.error(f"Error processing video: {e}")

if __name__ == "__main__":
    # If CLI args are provided, run the main entry; otherwise show info banner
    if len(sys.argv) > 1:
        main()
    else:
        print("Phone Detection System for Videos")
        print("=" * 40)
        
        test_video_dir = "Test_video"
        if os.path.exists(test_video_dir):
            print(f"Found test video directory: {test_video_dir}")
            video_files = list(Path(test_video_dir).glob("*.mp4"))
            if video_files:
                print(f"Available test videos: {len(video_files)}")
                for video in video_files:
                    print(f"  - {video.name}")
                
                print("\nTo process a test video, run:")
                print(f"python ai-vision-task.py --input '{test_video_dir}/20250715_142638_e37e7821.mp4' --output output/")
                print("\nTo process all test videos:")
                print(f"python ai-vision-task.py --input '{test_video_dir}' --output output/ --batch")
            else:
                print("No MP4 files found in test video directory")
        else:
            print("Test video directory not found. Please ensure videos are in 'Test_video' folder.")
        
        print("\nFor custom usage:")
        print("python ai-vision-task.py --input <video_file> --output <output_dir>")
        print("python ai-vision-task.py --input <video_dir> --output <output_dir> --batch")
