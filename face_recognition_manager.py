#!/usr/bin/env python3
# /home/tlg/PycharmProjects/TWC_PC/face_recognition_manager.py

import logging
from datetime import datetime

import cv2
import dlib
import numpy as np

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceRecognitionManager:
    def __init__(self, predictor_path, face_rec_model_path,
                 qdrant_host="localhost", qdrant_port=6333,
                 collection_name="face_embeddings", similarity_threshold=0.6):
        """
        Khởi tạo Face Recognition Manager với Qdrant

        Args:
            predictor_path: Đường dẫn tới shape predictor model
            face_rec_model_path: Đường dẫn tới face recognition model
            qdrant_host: Qdrant server host
            qdrant_port: Qdrant server port
            collection_name: Tên collection trong Qdrant
            similarity_threshold: Ngưỡng similarity để coi là cùng người (0.6 = 60%)
        """
        from qdrant_client import QdrantClient

        logger.info("🔧 Initializing Face Recognition Manager...")

        # Load dlib models
        self.predictor = dlib.shape_predictor(predictor_path)
        self.face_rec_model = dlib.face_recognition_model_v1(face_rec_model_path)

        # Qdrant setup
        self.qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
        self.collection_name = collection_name
        self.similarity_threshold = similarity_threshold

        # Tạo collection nếu chưa có
        self._setup_collection()

        logger.info("✅ Face Recognition Manager initialized")

    def _setup_collection(self):
        """Tạo Qdrant collection nếu chưa tồn tại"""
        try:
            from qdrant_client.models import Distance, VectorParams

            collections = self.qdrant_client.get_collections().collections
            collection_names = [col.name for col in collections]

            if self.collection_name not in collection_names:
                logger.info(f"📦 Creating collection: {self.collection_name}")
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=128,  # dlib face embedding size
                        distance=Distance.COSINE
                    )
                )
                logger.info("✅ Collection created successfully")
            else:
                logger.info(f"✅ Collection already exists: {self.collection_name}")

        except Exception as e:
            logger.error(f"❌ Error setting up collection: {e}")
            raise

    def search_similar_face(self, embedding, top_k=1):
        """
        Tìm kiếm khuôn mặt tương tự trong Qdrant database

        Args:
            embedding: Face embedding vector (numpy array hoặc list)
            top_k: Số lượng kết quả trả về

        Returns:
            list: Danh sách các match với score và metadata
        """
        try:
            # Ensure embedding is a list
            if isinstance(embedding, np.ndarray):
                query_vector = embedding.tolist()
            else:
                query_vector = embedding

            # Sử dụng query_points thay vì search (deprecated)
            search_result = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,  # Lấy cả metadata
                with_vectors=False  # Không cần trả về vectors
            )

            # Parse kết quả
            results = []
            for point in search_result.points:
                result = {
                    'id': point.id,
                    'score': point.score,
                    'payload': point.payload
                }
                results.append(result)

            logger.info(f"🔍 Found {len(results)} similar faces")
            if results:
                logger.info(f"   Best match: {results[0]['payload'].get('person_name', 'Unknown')} "
                            f"(score: {results[0]['score']:.4f})")

            return results

        except Exception as e:
            logger.error(f"❌ Error searching in Qdrant: {e}")
            return []

    def add_face_to_database(self, embedding, person_id, person_name,
                             camera_id=None, camera_ip=None,
                             timestamp=None, metadata=None):
        """
        Thêm face embedding vào Qdrant database

        Args:
            embedding: Face embedding vector
            person_id: ID của người
            person_name: Tên người
            camera_id: ID camera phát hiện
            camera_ip: IP camera
            timestamp: Thời gian phát hiện
            metadata: Metadata bổ sung

        Returns:
            str: Point ID trong Qdrant
        """
        try:
            from qdrant_client.models import PointStruct
            import uuid

            if timestamp is None:
                timestamp = datetime.now().isoformat()

            # Ensure embedding is a list
            if isinstance(embedding, np.ndarray):
                vector = embedding.tolist()
            else:
                vector = embedding

            # Tạo payload
            payload = {
                'person_id': person_id,
                'person_name': person_name,
                'camera_id': camera_id,
                'camera_ip': camera_ip,
                'timestamp': timestamp,
                'encounter_count': 1
            }

            if metadata:
                payload.update(metadata)

            # Tạo point ID unique
            point_id = str(uuid.uuid4())

            # Thêm vào Qdrant
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=payload
                    )
                ]
            )

            logger.info(f"💾 Added face to database: {person_name} (ID: {point_id})")
            return point_id

        except Exception as e:
            logger.error(f"❌ Error adding face to database: {e}")
            return None

    def _generate_person_id(self):
        """Generate unique person ID"""
        import uuid
        return str(uuid.uuid4())

    def align_face(self, face_image):
        """
        Align face để cải thiện chất lượng embedding
        Sử dụng dlib.get_face_chip() để align face dựa trên 68 landmarks

        Args:
            face_image: Ảnh khuôn mặt (numpy array)

        Returns:
            tuple: (aligned_face, shape) hoặc (None, None) nếu lỗi
        """
        try:
            # Convert to RGB
            if len(face_image.shape) == 2:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)
            elif face_image.shape[2] == 4:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGRA2RGB)
            else:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

            # Detect landmarks
            dlib_rect = dlib.rectangle(0, 0, face_image.shape[1], face_image.shape[0])
            shape = self.predictor(face_rgb, dlib_rect)

            # ✅ THỰC SỰ ALIGN FACE sử dụng dlib.get_face_chip()
            # Đây là phương pháp chuẩn của dlib để align face dựa trên landmarks
            aligned_face = dlib.get_face_chip(face_rgb, shape, size=150)

            logger.debug(f"✓ Face aligned successfully: {aligned_face.shape}")
            return aligned_face, shape

        except Exception as e:
            logger.warning(f"⚠️ Error aligning face: {e}")
            return None, None

    def estimate_head_pose(self, shape):
        """
        Ước tính góc xoay của đầu (yaw angle) từ landmarks

        Args:
            shape: dlib.full_object_detection (68 landmarks)

        Returns:
            dict: {
                'yaw': float (-90 to 90 degrees, 0 = frontal),
                'pitch': float (up/down tilt),
                'roll': float (head tilt),
                'pose_type': str ('frontal', 'semi_profile', 'profile')
            }
        """
        try:
            landmarks = np.array([[p.x, p.y] for p in shape.parts()])

            # Key landmarks for pose estimation
            left_eye_left = landmarks[36]  # Góc ngoài mắt trái
            left_eye_right = landmarks[39]  # Góc trong mắt trái
            right_eye_left = landmarks[42]  # Góc trong mắt phải
            right_eye_right = landmarks[45]  # Góc ngoài mắt phải
            nose_tip = landmarks[30]  # Đầu mũi
            nose_base_left = landmarks[31]  # Chân mũi trái
            nose_base_right = landmarks[35]  # Chân mũi phải
            left_mouth = landmarks[48]  # Góc trái miệng
            right_mouth = landmarks[54]  # Góc phải miệng

            # 1. Calculate YAW (góc xoay trái/phải)
            # Phương pháp 1: Dựa trên eye aspect ratio
            left_eye_width = np.linalg.norm(left_eye_right - left_eye_left)
            right_eye_width = np.linalg.norm(right_eye_right - right_eye_left)

            # Khi nhìn thẳng: left_eye_width ≈ right_eye_width
            # Khi xoay phải: right_eye_width > left_eye_width
            # Khi xoay trái: left_eye_width > right_eye_width

            if left_eye_width + right_eye_width > 0:
                eye_ratio = (right_eye_width - left_eye_width) / (left_eye_width + right_eye_width)
            else:
                eye_ratio = 0

            # Phương pháp 2: Dựa trên vị trí mũi so với trung điểm 2 mắt
            eye_center = (left_eye_right + right_eye_left) / 2  # Trung điểm giữa 2 mắt
            eye_distance = np.linalg.norm(right_eye_left - left_eye_right)

            if eye_distance > 0:
                nose_offset_x = (nose_tip[0] - eye_center[0]) / eye_distance
            else:
                nose_offset_x = 0

            # Phương pháp 3: Dựa trên nose base asymmetry
            nose_base_left_to_tip = np.linalg.norm(nose_tip - nose_base_left)
            nose_base_right_to_tip = np.linalg.norm(nose_tip - nose_base_right)

            if nose_base_left_to_tip + nose_base_right_to_tip > 0:
                nose_ratio = (nose_base_right_to_tip - nose_base_left_to_tip) / \
                             (nose_base_left_to_tip + nose_base_right_to_tip)
            else:
                nose_ratio = 0

            # Combine methods với trọng số
            yaw_estimate = (eye_ratio * 0.4 + nose_offset_x * 0.3 + nose_ratio * 0.3) * 90
            # Clamp to reasonable range
            yaw_estimate = np.clip(yaw_estimate, -90, 90)

            # 2. Calculate PITCH (góc ngẩng/cúi)
            # Dựa trên vị trí mũi so với mắt theo chiều dọc
            nose_to_eye_y = nose_tip[1] - eye_center[1]
            face_height = np.linalg.norm(landmarks[8] - eye_center)  # Chin to eyes

            if face_height > 0:
                pitch_ratio = nose_to_eye_y / face_height
            else:
                pitch_ratio = 0

            pitch_estimate = pitch_ratio * 45  # Rough estimate
            pitch_estimate = np.clip(pitch_estimate, -45, 45)

            # 3. Calculate ROLL (góc nghiêng)
            # Dựa trên độ nghiêng của đường nối 2 mắt
            eye_angle = np.arctan2(
                right_eye_left[1] - left_eye_right[1],
                right_eye_left[0] - left_eye_right[0]
            )
            roll_estimate = np.degrees(eye_angle)
            roll_estimate = np.clip(roll_estimate, -45, 45)

            # 4. Classify pose type
            abs_yaw = abs(yaw_estimate)
            if abs_yaw < 15:
                pose_type = 'frontal'
            elif abs_yaw < 45:
                pose_type = 'semi_profile'  # 15-45 degrees
            else:
                pose_type = 'profile'  # > 45 degrees

            return {
                'yaw': float(yaw_estimate),
                'pitch': float(pitch_estimate),
                'roll': float(roll_estimate),
                'pose_type': pose_type,
                'abs_yaw': float(abs_yaw)
            }

        except Exception as e:
            logger.warning(f"⚠️ Error estimating head pose: {e}")
            return {
                'yaw': 0.0,
                'pitch': 0.0,
                'roll': 0.0,
                'pose_type': 'unknow',
                'abs_yaw': 0.0
            }

    def validate_face_landmarks(self, shape, face_image_shape, strict=False, allow_profile=True, max_yaw_angle=30):
        """
        Xác minh khuôn mặt hợp lệ với hỗ trợ profile faces (góc lệch tới 30°)

        Args:
            shape: dlib.full_object_detection (68 landmarks)
            face_image_shape: tuple (height, width) của face image
            strict: bool - Validation nghiêm ngặt hơn
            allow_profile: bool - Cho phép khuôn mặt lệch góc
            max_yaw_angle: float - Góc xoay tối đa cho phép (degrees)

        Returns:
            tuple: (is_valid, confidence, reason, pose_info)
        """
        try:
            # 1. Basic checks
            if shape is None:
                return False, 0.0, "No landmarks detected", None

            num_parts = shape.num_parts
            if num_parts < 48:
                return False, 0.0, f"Invalid landmark count: {num_parts}", None

            height, width = face_image_shape[:2]
            landmarks = np.array([[p.x, p.y] for p in shape.parts()])

            # 2. Estimate head pose
            pose_info = self.estimate_head_pose(shape)
            abs_yaw = pose_info['abs_yaw']
            pose_type = pose_info['pose_type']

            logger.debug(f"Pose: yaw={pose_info['yaw']:.1f}°, type={pose_type}")

            # 3. Check if pose is within acceptable range
            if not allow_profile and abs_yaw > 15:
                return False, 0.1, f"Profile face not allowed (yaw: {abs_yaw:.1f}°)", pose_info

            if abs_yaw > max_yaw_angle:
                return False, 0.2, f"Yaw angle too large: {abs_yaw:.1f}° (max: {max_yaw_angle}°)", pose_info

            # 4. Boundary check
            # if np.any(landmarks[:, 0] < 0) or np.any(landmarks[:, 0] >= width):
            #     return False, 0.0, "Landmarks outside horizontal boundaries", pose_info
            #
            # if np.any(landmarks[:, 1] < 0) or np.any(landmarks[:, 1] >= height):
            #     return False, 0.0, "Landmarks outside vertical boundaries", pose_info

            # 5. Extract key features
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            nose_tip = landmarks[30]
            nose_bridge = landmarks[27]
            mouth_left = landmarks[48]
            mouth_right = landmarks[54]
            mouth_top = landmarks[51]
            jaw_left = landmarks[0]
            jaw_right = landmarks[16]

            left_eye_center = np.mean(left_eye, axis=0)
            right_eye_center = np.mean(right_eye, axis=0)
            mouth_center = np.mean([mouth_left, mouth_right], axis=0)

            # 6. Validate vertical positions (relaxed for profiles)
            # Với profile, một số landmarks có thể bị che nên check linh hoạt hơn
            if pose_type == 'frontal':
                # Strict anatomy check cho frontal
                if left_eye_center[1] >= nose_tip[1] or right_eye_center[1] >= nose_tip[1]:
                    return False, 0.2, "Eyes below nose (invalid anatomy)", pose_info

                if nose_tip[1] >= mouth_top[1]:
                    return False, 0.2, "Nose below mouth (invalid anatomy)", pose_info
            else:
                # Relaxed check cho profile
                eye_y = min(left_eye_center[1], right_eye_center[1])
                if eye_y >= nose_tip[1] + 5:  # Allow 5px tolerance
                    return False, 0.2, "Eyes significantly below nose", pose_info

            # 7. Calculate distances
            eye_distance = np.linalg.norm(left_eye_center - right_eye_center)
            eye_to_nose_left = np.linalg.norm(left_eye_center - nose_tip)
            eye_to_nose_right = np.linalg.norm(right_eye_center - nose_tip)
            avg_eye_to_nose = (eye_to_nose_left + eye_to_nose_right) / 2
            nose_to_mouth = np.linalg.norm(nose_tip - mouth_center)
            mouth_width = np.linalg.norm(mouth_left - mouth_right)
            face_width = np.linalg.norm(jaw_left - jaw_right)

            # 8. Validate proportions (ADJUSTED FOR PROFILES)
            validation_score = 1.0
            issues = []

            # 8.1 Eye-to-face ratio (MORE LENIENT for profiles)
            if eye_distance > 0 and face_width > 0:
                eye_to_face_ratio = eye_distance / face_width

                # Adjust thresholds based on pose
                if pose_type == 'frontal':
                    min_ratio, max_ratio = 0.25, 0.55
                    penalty = 0.3
                elif pose_type == 'semi_profile':
                    min_ratio, max_ratio = 0.20, 0.60  # ← MORE LENIENT
                    penalty = 0.2  # ← LESS PENALTY
                else:  # profile
                    min_ratio, max_ratio = 0.15, 0.65  # ← VERY LENIENT
                    penalty = 0.15

                if eye_to_face_ratio < min_ratio or eye_to_face_ratio > max_ratio:
                    validation_score -= penalty
                    issues.append(f"Eye-face ratio: {eye_to_face_ratio:.2f}")

            # 8.2 Eye-nose-mouth ratio (ADJUSTED)
            if avg_eye_to_nose > 0 and nose_to_mouth > 0:
                eye_nose_ratio = avg_eye_to_nose / nose_to_mouth

                # More lenient for profiles
                if pose_type == 'frontal':
                    min_ratio, max_ratio = 0.5, 3.0
                    penalty = 0.2
                else:
                    min_ratio, max_ratio = 0.3, 4.0  # ← MORE LENIENT
                    penalty = 0.15

                if eye_nose_ratio < min_ratio or eye_nose_ratio > max_ratio:
                    validation_score -= penalty
                    issues.append(f"Eye-nose-mouth: {eye_nose_ratio:.2f}")

            # 8.3 Mouth-to-eye ratio (ADJUSTED)
            if eye_distance > 0 and mouth_width > 0:
                mouth_to_eye_ratio = mouth_width / eye_distance

                if pose_type == 'frontal':
                    min_ratio, max_ratio = 0.4, 1.2
                    penalty = 0.2
                else:
                    min_ratio, max_ratio = 0.3, 1.5  # ← MORE LENIENT
                    penalty = 0.15

                if mouth_to_eye_ratio < min_ratio or mouth_to_eye_ratio > max_ratio:
                    validation_score -= penalty
                    issues.append(f"Mouth-eye: {mouth_to_eye_ratio:.2f}")

            # 8.4 Minimum face size (ADJUSTED)
            min_face_size = 40 if strict else 30

            # Reduce minimum for profiles (perspective makes face appear smaller)
            if pose_type == 'semi_profile':
                min_face_size = int(min_face_size * 0.8)  # 20% smaller OK
            elif pose_type == 'profile':
                min_face_size = int(min_face_size * 0.7)  # 30% smaller OK

            if eye_distance < min_face_size:
                validation_score -= 0.3
                issues.append(f"Small face: {eye_distance:.1f}px")

            # 8.5 Symmetry (SIGNIFICANTLY RELAXED for profiles)
            eye_height_diff = abs(left_eye_center[1] - right_eye_center[1])

            if eye_distance > 0:
                eye_asymmetry = eye_height_diff / eye_distance

                # Asymmetry is EXPECTED for profiles
                if pose_type == 'frontal':
                    max_asymmetry = 0.3
                    penalty = 0.15
                elif pose_type == 'semi_profile':
                    max_asymmetry = 0.5  # ← MUCH MORE LENIENT
                    penalty = 0.1
                else:  # profile
                    max_asymmetry = 0.7  # ← VERY LENIENT
                    penalty = 0.05

                if eye_asymmetry > max_asymmetry:
                    validation_score -= penalty
                    issues.append(f"Eye asymmetry: {eye_asymmetry:.2f}")

            # 8.6 Mouth asymmetry (RELAXED)
            mouth_height_diff = abs(mouth_left[1] - mouth_right[1])

            if mouth_width > 0:
                mouth_asymmetry = mouth_height_diff / mouth_width

                if pose_type == 'frontal':
                    max_asymmetry = 0.3
                    penalty = 0.15
                else:
                    max_asymmetry = 0.5  # ← MORE LENIENT
                    penalty = 0.1

                if mouth_asymmetry > max_asymmetry:
                    validation_score -= penalty
                    issues.append(f"Mouth asymmetry: {mouth_asymmetry:.2f}")

            # 9. Bonus for good pose
            if pose_type == 'frontal':
                validation_score += 0.1  # Bonus for frontal faces

            # 10. Determine validity (ADJUSTED THRESHOLDS)
            # Profile faces generally have lower scores, so adjust threshold
            if pose_type == 'frontal':
                threshold = 0.5 if strict else 0.3
            elif pose_type == 'semi_profile':
                threshold = 0.4 if strict else 0.2  # ← LOWER THRESHOLD
            else:  # profile
                threshold = 0.3 if strict else 0.15  # ← MUCH LOWER

            is_valid = validation_score >= threshold

            # 11. Prepare reason
            if is_valid:
                reason = f"Valid {pose_type} face (yaw: {abs_yaw:.1f}°)"
                if issues:
                    reason += f" with warnings: {', '.join(issues)}"
            else:
                reason = f"Invalid {pose_type} (score: {validation_score:.2f}, yaw: {abs_yaw:.1f}°)"
                if issues:
                    reason += f": {', '.join(issues)}"

            logger.debug(f"Validation: score={validation_score:.2f}, valid={is_valid}, pose={pose_type}")

            return is_valid, validation_score, reason, pose_info

        except Exception as e:
            logger.error(f"❌ Error validating landmarks: {e}")
            import traceback
            traceback.print_exc()
            return False, 0.0, f"Validation error: {str(e)}", None

    def get_face_embedding(self, face_image, validate=True, strict_validation=False, allow_profile=True, max_yaw_angle=30):
        """
        Generate face embedding với pose-aware validation

        Args:
            face_image: Ảnh khuôn mặt (numpy array)
            validate: bool - Validate face trước khi tạo embedding
            strict_validation: bool - Áp dụng validation nghiêm ngặt
            allow_profile: bool - Cho phép khuôn mặt lệch góc
            max_yaw_angle: float - Góc xoay tối đa (degrees)

        Returns:
            dict với keys: embedding, is_valid, confidence, reason, pose_info
        """
        try:
            # Convert to RGB
            if len(face_image.shape) == 2:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)
            elif face_image.shape[2] == 4:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGRA2RGB)
            elif face_image.shape[2] == 3:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            else:
                face_rgb = face_image

            # Detect landmarks
            dlib_rect = dlib.rectangle(0, 0, face_image.shape[1], face_image.shape[0])
            shape = self.predictor(face_rgb, dlib_rect)

            # Validate face nếu được yêu cầu
            if validate:
                is_valid, confidence, reason, pose_info = self.validate_face_landmarks(
                    shape,
                    face_image.shape,
                    strict=strict_validation,
                    allow_profile=allow_profile,
                    max_yaw_angle=max_yaw_angle
                )

                if not is_valid:
                    logger.warning(f"⚠️ Invalid face: {reason}")
                    return {
                        'embedding': None,
                        'is_valid': False,
                        'confidence': confidence,
                        'reason': reason,
                        'pose_info': pose_info
                    }

                logger.debug(f"✓ Validated: {reason}")
            else:
                pose_info = {
                    'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0, 'abs_yaw': 0.0,
                    'pose_type': 'unknown'
                }
                confidence = 1.0
                reason = "No validation performed"

            # Generate embedding
            face_descriptor = self.face_rec_model.compute_face_descriptor(face_rgb, shape)
            embedding = np.array(face_descriptor)

            logger.debug(f"✓ Embedding generated for {pose_info['pose_type'] if pose_info else 'unknown'} pose")

            return {
                'embedding': embedding,
                'is_valid': True,
                'confidence': confidence,
                'reason': reason,
                'pose_info': pose_info
            }

        except Exception as e:
            logger.error(f"❌ Error generating embedding: {e}")
            return {
                'embedding': None,
                'is_valid': False,
                'confidence': 0.0,
                'reason': f"Error: {str(e)}",
                'pose_info': None
            }

    def process_face(self, frame, bbox, camera_id=None, camera_ip=None, confidence=1.0, validate_face=True, strict_validation=False):
        """
        Xử lý pipeline đầy đủ: Crop -> Validate -> Embed -> Search/Add

        Args:
            frame: Frame ảnh gốc (numpy array)
            bbox: Bounding box (x, y, w, h)
            camera_id: ID camera
            camera_ip: IP camera
            confidence: Độ tin cậy của detection
            validate_face: bool - Validate face trước khi xử lý
            strict_validation: bool - Áp dụng validation nghiêm ngặt

        Returns:
            dict: Thông tin nhận dạng hoặc None nếu invalid
        """
        try:
            x, y, w, h = bbox

            # 1. Crop face từ frame
            face_image = frame[y:y + h, x:x + w]

            # Kiểm tra kích thước tối thiểu
            min_size = 64
            if w < min_size or h < min_size:
                logger.warning(f"⚠️ Face too small: {w}x{h} (min: {min_size}x{min_size})")
                return None

            # 2. Generate embedding với validation
            result = self.get_face_embedding(
                face_image,
                validate=validate_face,
                strict_validation=strict_validation
            )

            # 3. Kiểm tra kết quả validation
            if not result['is_valid']:
                logger.warning(f"⚠️ Face validation failed: {result['reason']}")
                return None

            embedding = result['embedding']
            if embedding is None:
                logger.error("❌ Failed to generate embedding")
                return None

            validation_confidence = result['confidence']

            # 4. Search trong database
            search_results = self.search_similar_face(embedding, top_k=1)

            timestamp = datetime.now().isoformat()

            # 5. Kiểm tra kết quả
            if search_results and len(search_results) > 0:
                best_match = search_results[0]
                similarity = best_match['score']

                if similarity >= self.similarity_threshold:
                    # ✅ RECOGNIZED
                    person_id = best_match['payload']['person_id']
                    person_name = best_match['payload']['person_name']
                    encounter_count = best_match['payload'].get('encounter_count', 1) + 1

                    # Cập nhật encounter count
                    try:
                        self.qdrant_client.set_payload(
                            collection_name=self.collection_name,
                            payload={
                                'encounter_count': encounter_count,
                                'last_seen': timestamp,
                                'last_camera_id': camera_id,
                                'last_camera_ip': camera_ip,
                                'validation_confidence': validation_confidence
                            },
                            points=[best_match['id']]
                        )
                    except Exception as e:
                        logger.warning(f"⚠️ Failed to update encounter count: {e}")

                    return {
                        'person_id': person_id,
                        'person_name': person_name,
                        'is_new': False,
                        'similarity': similarity,
                        'encounter_count': encounter_count,
                        'embedding': embedding,
                        'point_id': best_match['id'],
                        'validation_confidence': validation_confidence
                    }
                else:
                    # 🆕 NEW PERSON - Similarity thấp
                    logger.info(f"📊 Best match similarity ({similarity:.4f}) below threshold ({self.similarity_threshold})")
                    person_id = self._generate_person_id()
                    person_name = f"Person_{person_id[:8]}"

                    point_id = self.add_face_to_database(
                        embedding=embedding,
                        person_id=person_id,
                        person_name=person_name,
                        camera_id=camera_id,
                        camera_ip=camera_ip,
                        timestamp=timestamp,
                        metadata={
                            'confidence': confidence,
                            'validation_confidence': validation_confidence,
                            'validation_reason': result['reason']
                        }
                    )

                    return {
                        'person_id': person_id,
                        'person_name': person_name,
                        'is_new': True,
                        'similarity': 1.0,
                        'encounter_count': 1,
                        'embedding': embedding,
                        'point_id': point_id,
                        'validation_confidence': validation_confidence
                    }
            else:
                # 🆕 NEW PERSON - Database trống
                logger.info("📊 No matches found in database")
                person_id = self._generate_person_id()
                person_name = f"Person_{person_id[:8]}"

                point_id = self.add_face_to_database(
                    embedding=embedding,
                    person_id=person_id,
                    person_name=person_name,
                    camera_id=camera_id,
                    camera_ip=camera_ip,
                    timestamp=timestamp,
                    metadata={
                        'confidence': confidence,
                        'validation_confidence': validation_confidence,
                        'validation_reason': result['reason']
                    }
                )

                return {
                    'person_id': person_id,
                    'person_name': person_name,
                    'is_new': True,
                    'similarity': 1.0,
                    'encounter_count': 1,
                    'embedding': embedding,
                    'point_id': point_id,
                    'validation_confidence': validation_confidence
                }

        except Exception as e:
            logger.error(f"❌ Error in process_face: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_statistics(self):
        """Lấy thống kê về database"""
        try:
            collection_info = self.qdrant_client.get_collection(self.collection_name)

            stats = {
                'total_faces': collection_info.points_count,
                'collection_name': self.collection_name,
                'vector_size': collection_info.config.params.vectors.size,
                'distance': collection_info.config.params.vectors.distance
            }

            return stats

        except Exception as e:
            logger.error(f"❌ Error getting statistics: {e}")
            return {}


# Ví dụ sử dụng
if __name__ == "__main__":
    # Test với ảnh mẫu
    manager = FaceRecognitionManager(
        predictor_path="models/shape_predictor_68_face_landmarks.dat",
        face_rec_model_path="models/dlib_face_recognition_resnet_model_v1.dat",
        similarity_threshold=0.95
    )

    # Test với ảnh
    test_image = cv2.imread("test_face.jpg")
    if test_image is not None:
        result = manager.process_face(
            frame=test_image,
            bbox=(100, 100, 200, 200),
            camera_id=100,
            confidence=0.95
        )

        if result:
            print(f"✅ Recognition result: {result}")
        else:
            print("❌ No face processed")

    # Lấy thống kê
    stats = manager.get_statistics()
    print(f"📊 Database stats: {stats}")
