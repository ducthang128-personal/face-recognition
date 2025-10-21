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

    def process_face(self, frame, bbox, camera_id=None, camera_ip=None, confidence=1.0):
        """
        Xử lý pipeline đầy đủ: Crop -> Align -> Embed -> Search/Add

        Args:
            frame: Frame ảnh gốc (numpy array)
            bbox: Bounding box (x, y, w, h)
            camera_id: ID camera
            camera_ip: IP camera
            confidence: Độ tin cậy của detection

        Returns:
            dict: Thông tin nhận dạng
        """
        try:
            x, y, w, h = bbox

            # 1. Crop face từ frame
            face_image = frame[y:y + h, x:x + w]

            # 2. Align face
            aligned_face = self.align_face(face_image)
            if aligned_face is None:
                logger.warning("⚠️ Cannot align face, using original crop")
                aligned_face = face_image

            # 3. Generate embedding
            embedding = self.get_face_embedding(aligned_face)
            if embedding is None:
                logger.error("❌ Failed to generate embedding")
                return None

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
                                'last_camera_ip': camera_ip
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
                        'point_id': best_match['id']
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
                        metadata={'confidence': confidence}
                    )

                    return {
                        'person_id': person_id,
                        'person_name': person_name,
                        'is_new': True,
                        'similarity': 1.0,
                        'encounter_count': 1,
                        'embedding': embedding,
                        'point_id': point_id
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
                    metadata={'confidence': confidence}
                )

                return {
                    'person_id': person_id,
                    'person_name': person_name,
                    'is_new': True,
                    'similarity': 1.0,
                    'encounter_count': 1,
                    'embedding': embedding,
                    'point_id': point_id
                }

        except Exception as e:
            logger.error(f"❌ Error in process_face: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _generate_person_id(self):
        """Generate unique person ID"""
        import uuid
        return str(uuid.uuid4())

    def align_face(self, face_image):
        """Align face để cải thiện chất lượng embedding"""
        try:
            if len(face_image.shape) == 2:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)
            elif face_image.shape[2] == 4:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGRA2RGB)
            else:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

            dlib_rect = dlib.rectangle(0, 0, face_image.shape[1], face_image.shape[0])
            shape = self.predictor(face_rgb, dlib_rect)

            return face_rgb

        except Exception as e:
            logger.warning(f"⚠️ Error aligning face: {e}")
            return None

    def get_face_embedding(self, face_image):
        """Generate face embedding vector"""
        try:
            if len(face_image.shape) == 2:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)
            elif face_image.shape[2] == 4:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGRA2RGB)
            elif face_image.shape[2] == 3:
                face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            else:
                face_rgb = face_image

            dlib_rect = dlib.rectangle(0, 0, face_image.shape[1], face_image.shape[0])
            shape = self.predictor(face_rgb, dlib_rect)
            face_descriptor = self.face_rec_model.compute_face_descriptor(face_rgb, shape)
            embedding = np.array(face_descriptor)

            return embedding

        except Exception as e:
            logger.error(f"❌ Error generating embedding: {e}")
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
