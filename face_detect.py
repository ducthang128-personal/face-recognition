#!/usr/bin/env python3
# Hikvision Camera Face Recognition with DLIB, Qdrant, SQLite and WebSocket Streaming
import base64
import json
import logging
import os
import sqlite3
import time
from datetime import datetime
from queue import Queue
from threading import Thread, Lock
from urllib.parse import quote

import cv2
import dlib
import socketio

from face_recognition_manager import FaceRecognitionManager

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Socket.IO client for streaming to webapp
sio = socketio.Client()
SOCKETIO_SERVER = "http://localhost:5000"


class FaceDetectionLogger:
    """SQLite database logger for face detection events"""

    def __init__(self, db_path="face_detection_logs.db"):
        self.db_path = db_path
        self.conn = None
        self.lock = Lock()
        self._init_database()

    def _init_database(self):
        """Khởi tạo database và tạo bảng"""
        try:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            cursor = self.conn.cursor()

            # Bảng detection_logs - Nhật ký ghi nhận khuôn mặt
            cursor.execute('''
                           CREATE TABLE IF NOT EXISTS detection_logs
                           (
                               id
                               INTEGER
                               PRIMARY
                               KEY
                               AUTOINCREMENT,
                               person_id
                               TEXT
                               NOT
                               NULL,
                               person_name
                               TEXT
                               NOT
                               NULL,
                               is_new
                               BOOLEAN
                               NOT
                               NULL,
                               similarity
                               REAL,
                               encounter_count
                               INTEGER,
                               camera_id
                               INTEGER,
                               camera_ip
                               TEXT,
                               detection_timestamp
                               DATETIME
                               DEFAULT
                               CURRENT_TIMESTAMP,
                               confidence
                               REAL,
                               face_bbox
                               TEXT,
                               image_path
                               TEXT,
                               full_frame_path
                               TEXT,
                               processed_frame_path
                               TEXT,
                               metadata
                               TEXT,
                               created_at
                               DATETIME
                               DEFAULT
                               CURRENT_TIMESTAMP
                           )
                           ''')

            # Bảng person_summary - Tổng hợp theo person
            cursor.execute('''
                           CREATE TABLE IF NOT EXISTS person_summary
                           (
                               person_id
                               TEXT
                               PRIMARY
                               KEY,
                               person_name
                               TEXT
                               NOT
                               NULL,
                               id_number
                               TEXT,
                               group_name
                               TEXT,
                               first_seen
                               DATETIME,
                               last_seen
                               DATETIME,
                               total_detections
                               INTEGER
                               DEFAULT
                               0,
                               cameras_detected
                               TEXT,
                               last_camera_id
                               INTEGER,
                               last_camera_ip
                               TEXT,
                               updated_at
                               DATETIME
                               DEFAULT
                               CURRENT_TIMESTAMP
                           )
                           ''')

            # Tạo index để tìm kiếm nhanh
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_person_id ON detection_logs(person_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON detection_logs(detection_timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_camera ON detection_logs(camera_id, camera_ip)')

            self.conn.commit()
            logger.info(f"✅ SQLite database initialized: {self.db_path}")

        except Exception as e:
            logger.error(f"❌ Error initializing database: {e}")
            raise

    def log_detection(self, recognition_result, camera_id, camera_ip,
                      face_bbox, image_path, full_frame_path, processed_frame_path,
                      confidence=1.0, metadata=None):
        """
        Ghi nhật ký phát hiện khuôn mặt

        Args:
            recognition_result: Kết quả từ face_manager.process_face()
            camera_id: ID camera
            camera_ip: IP camera
            face_bbox: (x, y, w, h) bounding box
            image_path: Đường dẫn ảnh đã lưu
            full_frame_path: Đường dẫn ảnh gốc 8MP
            processed_frame_path: Đường dẫn ảnh đã xử lý (có face box)
            confidence: Độ tin cậy detection
            metadata: Dict metadata bổ sung
        """
        with self.lock:
            try:
                cursor = self.conn.cursor()

                # Chuẩn bị dữ liệu
                person_id = recognition_result['person_id']
                person_name = recognition_result['person_name']
                is_new = recognition_result['is_new']
                similarity = recognition_result['similarity']
                encounter_count = recognition_result['encounter_count']

                bbox_json = json.dumps({
                    'x': face_bbox[0],
                    'y': face_bbox[1],
                    'w': face_bbox[2],
                    'h': face_bbox[3]
                })

                metadata_json = json.dumps(metadata) if metadata else None

                # Insert detection log
                cursor.execute('''
                               INSERT INTO detection_logs (person_id, person_name, is_new, similarity,
                                                           encounter_count, camera_id, camera_ip,
                                                           confidence, face_bbox, image_path, full_frame_path,
                                                           processed_frame_path, metadata)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                               ''', (
                                   person_id, person_name, is_new, similarity,
                                   encounter_count, camera_id, camera_ip,
                                   confidence, bbox_json, image_path, full_frame_path,
                                   processed_frame_path, metadata_json
                               ))

                detection_id = cursor.lastrowid

                # Update person summary
                self._update_person_summary(
                    person_id, person_name, camera_id, camera_ip
                )

                self.conn.commit()
                logger.info(f"📝 Logged detection: {person_name} ({person_id})")

                return detection_id

            except Exception as e:
                logger.error(f"❌ Error logging detection: {e}")
                self.conn.rollback()
                return None

    def _update_person_summary(self, person_id, person_name, camera_id, camera_ip):
        """Cập nhật tổng hợp thông tin person"""
        try:
            cursor = self.conn.cursor()

            cursor.execute('''
                           SELECT person_id, cameras_detected, total_detections
                           FROM person_summary
                           WHERE person_id = ?
                           ''', (person_id,))

            row = cursor.fetchone()
            current_time = datetime.now().isoformat()

            if row:
                # Update existing person
                cameras = json.loads(row[1]) if row[1] else []
                camera_info = f"{camera_id}:{camera_ip}"
                if camera_info not in cameras:
                    cameras.append(camera_info)

                cursor.execute('''
                               UPDATE person_summary
                               SET person_name      = ?,
                                   last_seen        = ?,
                                   total_detections = total_detections + 1,
                                   cameras_detected = ?,
                                   last_camera_id   = ?,
                                   last_camera_ip   = ?,
                                   updated_at       = ?
                               WHERE person_id = ?
                               ''', (
                                   person_name, current_time, json.dumps(cameras),
                                   camera_id, camera_ip, current_time, person_id
                               ))
            else:
                # Insert new person
                cameras = [f"{camera_id}:{camera_ip}"]
                cursor.execute('''
                               INSERT INTO person_summary (person_id, person_name, first_seen, last_seen,
                                                           total_detections, cameras_detected,
                                                           last_camera_id, last_camera_ip, updated_at)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                               ''', (
                                   person_id, person_name, current_time, current_time,
                                   1, json.dumps(cameras), camera_id, camera_ip, current_time
                               ))

        except Exception as e:
            logger.error(f"❌ Error updating person summary: {e}")

    def get_recent_detections(self, limit=10):
        """Lấy các detection gần nhất"""
        try:
            cursor = self.conn.cursor()
            cursor.execute('''
                           SELECT *
                           FROM detection_logs
                           ORDER BY detection_timestamp DESC LIMIT ?
                           ''', (limit,))

            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()

            return [dict(zip(columns, row)) for row in rows]

        except Exception as e:
            logger.error(f"❌ Error getting recent detections: {e}")
            return []

    def get_statistics(self):
        """Lấy thống kê tổng quan"""
        try:
            cursor = self.conn.cursor()

            stats = {}

            # Total detections
            cursor.execute('SELECT COUNT(*) FROM detection_logs')
            stats['total_detections'] = cursor.fetchone()[0]

            # New persons detected
            cursor.execute('SELECT COUNT(*) FROM detection_logs WHERE is_new = 1')
            stats['new_persons'] = cursor.fetchone()[0]

            # Known persons detected
            cursor.execute('SELECT COUNT(*) FROM detection_logs WHERE is_new = 0')
            stats['known_persons'] = cursor.fetchone()[0]

            # Total unique persons
            cursor.execute('SELECT COUNT(*) FROM person_summary')
            stats['unique_persons'] = cursor.fetchone()[0]

            # Today's detections
            cursor.execute('''
                           SELECT COUNT(*)
                           FROM detection_logs
                           WHERE DATE (detection_timestamp) = DATE ('now')
                           ''')
            stats['today_detections'] = cursor.fetchone()[0]

            return stats

        except:
            return {}

    def close(self):
        """Đóng kết nối database"""
        if self.conn:
            self.conn.close()
            logger.info("✅ Database connection closed")


class HikvisionFaceDetector:
    def __init__(self, ip_address, username, password, channel_id="1", camera_id=1):
        self.scale_y = 1.0
        self.scale_x = 1.0
        self.max_buffer_frame = 128
        self.ip_address = ip_address
        self.username = username
        self.password = password
        self.channel_id = channel_id
        self.camera_id = camera_id
        self.db_static = None

        # WebSocket streaming
        self.socketio_connected = False
        self.stream_enabled = True
        self.stream_fps = 5  # Stream 5 fps to webapp
        self.last_stream_time = 0

        # Khởi tạo SQLite Logger
        logger.info("📊 Initializing SQLite Logger...")
        self.detection_logger = FaceDetectionLogger()

        # Khởi tạo Face Recognition Manager
        logger.info("🚀 Initializing Face Recognition Manager...")
        self.face_manager = FaceRecognitionManager(
            predictor_path="models/shape_predictor_68_face_landmarks.dat",
            face_rec_model_path="models/dlib_face_recognition_resnet_model_v1.dat",
            similarity_threshold=0.95
        )

        # Khởi tạo dlib face detector
        self.detector = dlib.get_frontal_face_detector()

        # Queues
        self.frame_8mp_queue = Queue(maxsize=self.max_buffer_frame)
        self.frame_720p_queue = Queue(maxsize=self.max_buffer_frame)
        self.save_frame_queue = Queue(maxsize=self.max_buffer_frame)

        # Lock
        self.lock = Lock()
        self.running = False

        # Kích thước target
        self.target_width = 1280
        self.target_height = 720

        # Frame counter
        self.frame_counter = 0
        self.process_every_n_frames = 3

        # Active persons tracking
        self.active_persons = {}
        self.person_display_duration = 3

        # FPS tracking
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0.0
        self.fps_update_interval = 1.0

        # Connect to WebSocket
        self.connect_websocket()

    def connect_websocket(self):
        """Kết nối tới WebSocket server"""
        try:
            @sio.event
            def connect():
                self.socketio_connected = True
                logger.info("✅ Connected to WebSocket server")
                # Emit test event
                sio.emit('camera_connected', {'camera_id': self.camera_id})

            @sio.event
            def disconnect():
                self.socketio_connected = False
                logger.warning("⚠️ Disconnected from WebSocket server")

            @sio.event
            def connect_error(data):
                logger.error(f"❌ Connection error: {data}")
                self.socketio_connected = False

            logger.info(f"🔌 Connecting to WebSocket server: {SOCKETIO_SERVER}")
            sio.connect(SOCKETIO_SERVER, wait_timeout=10)
            logger.info("⏳ Waiting for connection confirmation...")
            time.sleep(2)  # Wait for connection to establish

        except Exception as e:
            logger.error(f"❌ Could not connect to WebSocket: {e}")
            logger.error("⚠️ Make sure webapp is running first!")
            self.socketio_connected = False

    def stream_frame_to_webapp(self, frame):
        """Stream frame đã xử lý tới webapp qua WebSocket"""
        if not self.socketio_connected or not self.stream_enabled:
            return

        current_time = time.time()
        if current_time - self.last_stream_time < (1.0 / self.stream_fps):
            return

        try:
            # Resize frame để giảm bandwidth
            stream_frame = cv2.resize(frame, (640, 360))

            # Encode to JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 70]
            result, buffer = cv2.imencode('.jpg', stream_frame, encode_param)

            if not result:
                logger.error("❌ Failed to encode frame")
                return

            # Convert to base64
            frame_base64 = base64.b64encode(buffer).decode('utf-8')

            # Emit to webapp
            sio.emit('video_frame', {
                'frame': frame_base64,
                'camera_id': self.camera_id,
                'timestamp': datetime.now().isoformat()
            })

            self.last_stream_time = current_time
            logger.debug(f"📡 Streamed frame: {len(frame_base64)} bytes")

        except Exception as e:
            logger.error(f"❌ Error streaming frame: {e}")

    def create_hikvision_uri(self, stream="main"):
        """Tạo URI RTSP hợp lệ cho camera HIKvision"""
        encoded_user = quote(self.username)
        encoded_pass = quote(self.password)
        port = 554
        stream_type = "01" if stream == "main" else "02"
        uri = f"rtsp://{encoded_user}:{encoded_pass}@{self.ip_address}:{port}/Streaming/Channels/{self.channel_id}{stream_type}"
        return uri

    def capture_stream(self):
        """Thread để capture video stream từ camera"""
        uri = self.create_hikvision_uri(stream="main")
        cap = cv2.VideoCapture(uri)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            logger.error(f"❌ Không thể kết nối tới camera: {uri}")
            return

        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        logger.info(f"📹 Camera info: {original_width}x{original_height} @ {fps}fps")

        self.scale_x = original_width / self.target_width
        self.scale_y = original_height / self.target_height

        consecutive_failures = 0
        max_failures = 30

        while self.running:
            ret, frame_8mp = cap.read()
            if not ret:
                consecutive_failures += 1
                logger.warning(f"⚠️ Mất frame từ camera (lần {consecutive_failures}/{max_failures})")

                if consecutive_failures >= max_failures:
                    logger.error("❌ Quá nhiều lỗi, đang thử kết nối lại...")
                    cap.release()
                    time.sleep(2)
                    cap = cv2.VideoCapture(uri)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    consecutive_failures = 0
                continue

            consecutive_failures = 0

            frame_720p = cv2.resize(frame_8mp, (self.target_width, self.target_height))

            if self.frame_8mp_queue.full():
                try:
                    self.frame_8mp_queue.get_nowait()
                except:
                    pass
            self.frame_8mp_queue.put(frame_8mp.copy())

            if self.frame_720p_queue.full():
                try:
                    self.frame_720p_queue.get_nowait()
                except:
                    pass
            self.frame_720p_queue.put(frame_720p)

        cap.release()
        logger.info("✅ Camera stream stopped")

    def detect_faces_720p(self, frame_720p):
        """Detect khuôn mặt trên ảnh 720p"""
        gray = cv2.cvtColor(frame_720p, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 1)
        return faces

    def scale_face_coords(self, face_rect_720p):
        """Scale tọa độ từ 720p lên 8MP"""
        x = int(face_rect_720p.left() * self.scale_x)
        y = int(face_rect_720p.top() * self.scale_y)
        w = int(face_rect_720p.width() * self.scale_x)
        h = int(face_rect_720p.height() * self.scale_y)
        return x, y, w, h

    def draw_face_info(self, frame, face_rect, recognition_info):
        """Vẽ thông tin nhận dạng lên frame"""
        if recognition_info['is_new']:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(frame,
                      (face_rect.left(), face_rect.top()),
                      (face_rect.right(), face_rect.bottom()),
                      color, 2)

        person_name = recognition_info['person_name']
        similarity = recognition_info['similarity'] * 100
        encounter_count = recognition_info['encounter_count']
        status = "NEW" if recognition_info['is_new'] else "KNOWN"

        text_lines = [
            f"{person_name}",
            f"{status} | {similarity:.1f}%",
            f"Seen: {encounter_count}x"
        ]

        y_offset = face_rect.top() - 10
        for line in text_lines:
            (text_width, text_height), baseline = cv2.getTextSize(
                line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )

            cv2.rectangle(frame,
                          (face_rect.left(), y_offset - text_height - 5),
                          (face_rect.left() + text_width + 10, y_offset + 5),
                          color, -1)

            cv2.putText(frame, line,
                        (face_rect.left() + 5, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            y_offset -= (text_height + 10)

    def update_fps(self):
        """Cập nhật FPS hiện tại"""
        self.fps_frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - self.fps_start_time

        if elapsed_time >= self.fps_update_interval:
            self.current_fps = self.fps_frame_count / elapsed_time
            self.fps_frame_count = 0
            self.fps_start_time = current_time

        return self.current_fps

    def draw_fps_info(self, frame):
        """Vẽ thông tin FPS và stats lên frame"""
        offset_top = 20
        fps_text = f"FPS: {self.current_fps:.1f}, Buffer: {self.frame_720p_queue.qsize()}"
        fps_color = (0, 255, 0) if self.current_fps > 15 else (0, 165, 255) if self.current_fps > 10 else (0, 0, 255)

        (text_width, text_height), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (10, offset_top + 5), (text_width + 20, offset_top + text_height + 15), (0, 0, 0), -1)
        cv2.putText(frame, fps_text, (15, offset_top + text_height + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)

        stats_text = f"Total Persons: {self.db_static.get('total_faces', 0)} | Camera: {self.camera_id}"
        y_pos = offset_top + text_height + 35
        (stats_width, stats_height), _ = cv2.getTextSize(stats_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (10, y_pos - stats_height - 5), (stats_width + 20, y_pos + 5), (0, 0, 0), -1)
        cv2.putText(frame, stats_text, (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    def cleanup_active_persons(self):
        """Xóa người không còn xuất hiện khỏi active_persons"""
        current_time = time.time()
        to_remove = []

        for person_id, info in self.active_persons.items():
            if current_time - info['last_update'] > self.person_display_duration:
                to_remove.append(person_id)

        for person_id in to_remove:
            del self.active_persons[person_id]

    def save_full_frame_worker(self):
        """Thread worker để lưu ảnh gốc 8MP"""
        logger.info("💾 Starting full frame saver thread...")

        while self.running:
            try:
                task = self.save_frame_queue.get(timeout=1.0)

                if task is None:
                    self.save_frame_queue.task_done()
                    break

                frame_8mp = task['frame']
                timestamp = task['timestamp']
                camera_id = task['camera_id']

                capture_dir = os.path.join(os.getcwd(), f"faces/captured/{datetime.now().strftime('%Y/%m/%d')}")
                os.makedirs(capture_dir, exist_ok=True)

                filename = os.path.join(capture_dir, f"{timestamp}_cam{camera_id}.jpg")
                success = cv2.imwrite(filename, frame_8mp)

                if success:
                    logger.debug(f"📸 Saved full frame: {filename}")
                else:
                    logger.error(f"❌ Failed to save full frame: {filename}")

                self.save_frame_queue.task_done()

            except Exception as e:
                time.sleep(0.1)

        logger.info("✅ Full frame saver thread stopped")

    def queue_full_frame_save(self, frame_8mp, timestamp):
        """Thêm task lưu ảnh vào queue"""
        try:
            capture_dir = os.path.join(os.getcwd(), f"faces/captured/{datetime.now().strftime('%Y/%m/%d')}")
            os.makedirs(capture_dir, exist_ok=True)
            filename = os.path.join(capture_dir, f"{timestamp}_cam{self.camera_id}.jpg")

            if not self.save_frame_queue.full():
                task = {
                    'frame': frame_8mp.copy(),
                    'timestamp': timestamp,
                    'camera_id': self.camera_id
                }
                self.save_frame_queue.put_nowait(task)
                logger.debug(f"📋 Queued full frame save: {filename}")
            else:
                logger.warning(f"⚠️ Save queue full, skipping frame save")

            return filename

        except Exception as e:
            logger.error(f"❌ Error queueing full frame save: {e}")
            return None

    def save_processed_frame(self, frame, timestamp, person_id):
        """Lưu frame đã xử lý (có face box)"""
        try:
            processed_dir = os.path.join(os.getcwd(), f"faces/processed/{datetime.now().strftime('%Y/%m/%d')}")
            os.makedirs(processed_dir, exist_ok=True)

            filename = os.path.join(processed_dir, f"{timestamp}_{person_id}_processed.jpg")
            cv2.imwrite(filename, frame)

            logger.debug(f"📸 Saved processed frame: {filename}")
            return filename

        except Exception as e:
            logger.error(f"❌ Error saving processed frame: {e}")
            return None

    def process_frames(self):
        """Thread để xử lý face detection và recognition với adaptive frame processing"""
        logger.info("🎬 Starting frame processing...")

        # Biến cho adaptive frame processing
        default_process_every_n_frames = 5  # Giá trị mặc định khi không có khuôn mặt
        active_process_every_n_frames = 1  # Giá trị khi có khuôn mặt
        consecutive_empty_frames = 0  # Đếm số frame liên tiếp không có khuôn mặt
        empty_frames_threshold = 3  # Số frame trống trước khi quay về skip mode

        while self.running:
            try:
                self.update_fps()

                if self.frame_720p_queue.empty() or self.frame_8mp_queue.empty():
                    time.sleep(0.01)
                    continue

                frame_720p = self.frame_720p_queue.get()
                frame_8mp = self.frame_8mp_queue.get()

                # Tăng frame counter
                self.frame_counter += 1

                # Skip frame dựa trên process_every_n_frames hiện tại
                should_process = (self.frame_counter % self.process_every_n_frames == 0)

                if not should_process:
                    # Chỉ hiển thị với active persons hiện có
                    display_frame = frame_720p.copy()

                    for person_id, info in self.active_persons.items():
                        if 'face_rect' in info:
                            self.draw_face_info(display_frame, info['face_rect'], info['display_info'])

                    self.draw_fps_info(display_frame)

                    # Stream to webapp
                    self.stream_frame_to_webapp(display_frame)

                    cv2.imshow("Face Recognition", display_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.running = False
                    continue

                # Reset frame counter khi xử lý
                self.frame_counter = 0

                # Detect faces
                faces = self.detect_faces_720p(frame_720p)
                display_frame = frame_720p.copy()

                # 🎯 ADAPTIVE FRAME PROCESSING LOGIC
                if len(faces) > 0:
                    # ✅ CÓ KHUÔN MẶT - Chuyển sang xử lý mọi frame
                    if self.process_every_n_frames != active_process_every_n_frames:
                        logger.info(f"🔄 Adaptive mode: ACTIVE (processing every frame)")
                        self.process_every_n_frames = active_process_every_n_frames

                    # Reset counter
                    consecutive_empty_frames = 0

                    logger.info(f"👤 Phát hiện {len(faces)} khuôn mặt")

                    current_time = time.time()
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

                    full_frame_filename = self.queue_full_frame_save(frame_8mp, timestamp)

                    for i, face in enumerate(faces):
                        x, y, w, h = self.scale_face_coords(face)

                        # Boundary check
                        x = max(0, x)
                        y = max(0, y)
                        w = min(w, frame_8mp.shape[1] - x)
                        h = min(h, frame_8mp.shape[0] - y)

                        try:
                            logger.info(f"🔍 Processing face {i + 1}/{len(faces)}...")

                            recognition_result = self.face_manager.process_face(
                                frame=frame_8mp,
                                bbox=(x, y, w, h),
                                camera_id=self.camera_id,
                                camera_ip=self.ip_address,
                                confidence=0.95
                            )

                            if recognition_result:
                                person_id = recognition_result['person_id']
                                face_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                                face_crop = frame_8mp[y:y + h, x:x + w]

                                if recognition_result['is_new']:
                                    logger.info(f"🆕 NEW PERSON detected!")
                                    logger.info(f"   ID: {person_id}")
                                    logger.info(f"   Name: {recognition_result['person_name']}")
                                    directory_name = f"faces/new/{person_id}"
                                else:
                                    logger.info(f"✅ RECOGNIZED person!")
                                    logger.info(f"   ID: {person_id}")
                                    logger.info(f"   Name: {recognition_result['person_name']}")
                                    logger.info(f"   Similarity: {recognition_result['similarity'] * 100:.2f}%")
                                    logger.info(f"   Encounters: {recognition_result['encounter_count']}")
                                    directory_name = f"faces/recognized/{person_id}"

                                directory_name = os.path.join(os.getcwd(), directory_name)
                                os.makedirs(directory_name, exist_ok=True)
                                face_filename = os.path.join(directory_name, f"{face_timestamp}_face{i + 1}.jpg")
                                cv2.imwrite(face_filename, face_crop)
                                logger.info(f"💾 Saved face crop: {face_filename}")

                                # Vẽ face info lên display frame
                                self.draw_face_info(display_frame, face, recognition_result)

                                # Lưu processed frame
                                processed_frame_path = self.save_processed_frame(
                                    display_frame.copy(),
                                    face_timestamp,
                                    person_id
                                )

                                # Ghi nhật ký vào SQLite
                                detection_id = self.detection_logger.log_detection(
                                    recognition_result=recognition_result,
                                    camera_id=self.camera_id,
                                    camera_ip=self.ip_address,
                                    face_bbox=(x, y, w, h),
                                    image_path=face_filename,
                                    full_frame_path=full_frame_filename,
                                    processed_frame_path=processed_frame_path,
                                    confidence=0.95,
                                    metadata={
                                        'frame_size': f"{frame_8mp.shape[1]}x{frame_8mp.shape[0]}",
                                        'detection_time': datetime.now().isoformat(),
                                        'face_index': i + 1,
                                        'total_faces_in_frame': len(faces),
                                        'processing_mode': 'active'
                                    }
                                )

                                # Emit detection event to webapp
                                if self.socketio_connected and detection_id:
                                    try:
                                        detection_data = {
                                            'detection_id': detection_id,
                                            'person_id': person_id,
                                            'person_name': recognition_result['person_name'],
                                            'is_new': recognition_result['is_new'],
                                            'similarity': float(recognition_result['similarity']),
                                            'encounter_count': recognition_result['encounter_count'],
                                            'timestamp': datetime.now().isoformat(),
                                            'camera_id': self.camera_id,
                                            'processed_frame_path': processed_frame_path
                                        }
                                        sio.emit('new_detection', detection_data)
                                    except Exception as e:
                                        logger.error(f"❌ Error emitting detection: {e}")

                                # Update active persons
                                self.active_persons[person_id] = {
                                    'last_update': current_time,
                                    'face_rect': face,
                                    'display_info': recognition_result
                                }
                                self.db_static = self.face_manager.get_statistics()

                        except Exception as e:
                            logger.error(f"❌ Error processing face: {e}")
                            cv2.rectangle(display_frame,
                                          (face.left(), face.top()),
                                          (face.right(), face.bottom()),
                                          (0, 0, 255), 2)

                else:
                    # ❌ KHÔNG CÓ KHUÔN MẶT
                    consecutive_empty_frames += 1

                    # Chuyển về skip mode sau một số frame trống liên tiếp
                    if consecutive_empty_frames >= empty_frames_threshold:
                        if self.process_every_n_frames != default_process_every_n_frames:
                            logger.info(f"🔄 Adaptive mode: IDLE (processing every {default_process_every_n_frames} frames)")
                            self.process_every_n_frames = default_process_every_n_frames
                            consecutive_empty_frames = 0  # Reset counter

                    # Vẫn hiển thị active persons (nếu có)
                    for person_id, info in self.active_persons.items():
                        if 'face_rect' in info:
                            self.draw_face_info(display_frame, info['face_rect'], info['display_info'])

                # Cleanup active persons
                self.cleanup_active_persons()

                # Draw FPS và status info
                self.draw_fps_info(display_frame)

                # Thêm indicator cho processing mode
                mode_text = f"Mode: {'ACTIVE' if self.process_every_n_frames == 1 else f'IDLE (1/{self.process_every_n_frames})'}"
                mode_color = (0, 255, 0) if self.process_every_n_frames == 1 else (100, 100, 100)
                cv2.putText(display_frame, mode_text, (15, display_frame.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)

                # Stream to webapp
                self.stream_frame_to_webapp(display_frame)

                cv2.imshow("Face Recognition", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                elif key == ord('s'):
                    self.db_static = self.face_manager.get_statistics()
                    logger.info(f"📊 Database Statistics: {self.db_static}")
                elif key == ord('l'):
                    log_stats = self.detection_logger.get_statistics()
                    logger.info(f"📝 Log Statistics: {log_stats}")
                elif key == ord('m'):
                    # Toggle manual mode
                    if self.process_every_n_frames == 1:
                        self.process_every_n_frames = default_process_every_n_frames
                        logger.info(f"⚙️  Manual mode: IDLE (1/{default_process_every_n_frames})")
                    else:
                        self.process_every_n_frames = active_process_every_n_frames
                        logger.info(f"⚙️  Manual mode: ACTIVE (every frame)")

            except Exception as e:
                logger.error(f"❌ Error in processing loop: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(0.1)

    def start(self):
        """Bắt đầu ứng dụng"""
        logger.info("🚀 Starting Hikvision Face Recognition System...")
        self.running = True

        os.makedirs("faces", exist_ok=True)
        os.makedirs("faces/processed", exist_ok=True)

        capture_thread = Thread(target=self.capture_stream, daemon=True)
        capture_thread.start()

        save_frame_thread = Thread(target=self.save_full_frame_worker, daemon=True)
        save_frame_thread.start()

        logger.info("⏳ Waiting for camera stream...")
        time.sleep(3)

        self.db_static = self.face_manager.get_statistics()
        logger.info(f"📊 Initial Database: {self.db_static.get('total_faces', 0)} persons")

        try:
            self.process_frames()
        except KeyboardInterrupt:
            logger.info("\n⚠️ Keyboard interrupt received")
        finally:
            self.stop()

    def stop(self):
        """Dừng ứng dụng"""
        logger.info("🛑 Stopping system...")
        self.running = False
        cv2.destroyAllWindows()

        # Disconnect WebSocket
        if self.socketio_connected:
            try:
                sio.emit('camera_disconnected', {'camera_id': self.camera_id})
                time.sleep(0.5)  # Give time for message to send
                sio.disconnect()
                logger.info("✅ WebSocket disconnected")
            except Exception as e:
                logger.error(f"❌ Error disconnecting WebSocket: {e}")

        self.db_static = self.face_manager.get_statistics()
        logger.info(f"📊 Final Statistics: {self.db_static}")
        logger.info(f"⚡ Final FPS: {self.current_fps:.1f}")

        self.save_frame_queue.put_nowait(None)
        timeout = 5
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self.save_frame_queue.qsize() == 0:
                logger.info("✅ All frames saved successfully")
                self.detection_logger.close()
                break
            time.sleep(0.5)

        logger.info("✅ System stopped successfully")


if __name__ == "__main__":
    CAMERA_CONFIG = {
        "ip_address": "192.168.1.104",
        "username": "admin",
        "password": "X0p!W8oQ",
        "channel_id": "1",
        "camera_id": 1
    }

    logger.info("=" * 60)
    logger.info("🎥 HIKVISION FACE RECOGNITION SYSTEM")
    logger.info("=" * 60)
    logger.info(f"📹 Camera: {CAMERA_CONFIG['ip_address']}")
    logger.info(f"🔒 Similarity Threshold: 95%")
    logger.info(f"📊 SQLite Logging: Enabled")
    logger.info(f"🌐 WebSocket Streaming: Enabled")
    logger.info("=" * 60)
    logger.info("⌨️  Controls:")
    logger.info("   - Press 'q' to quit")
    logger.info("   - Press 's' to show statistics")
    logger.info("   - Press 'l' to show log statistics")
    logger.info("=" * 60)

    detector = HikvisionFaceDetector(**CAMERA_CONFIG)

    try:
        detector.start()
    except KeyboardInterrupt:
        logger.info("\n⚠️ Interrupted by user")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
    finally:
        detector.stop()
