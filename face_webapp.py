#!/usr/bin/env python3
# face_webapp.py => run me first!!!
# Flask Web Application for Face Identity Management with Real-time Streaming

import json
import logging
import os
import sqlite3

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_socketio import SocketIO, emit
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['FACES_FOLDER'] = os.path.join(os.getcwd(), 'faces')

# Initialize SocketIO
socketio = SocketIO(app, cors_allowed_origins="*")

# Qdrant configuration
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "face_embeddings"


class FaceIdentityManager:
    def __init__(self):
        self.qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self.collection_name = COLLECTION_NAME
        self.sqlite_db_path = "face_detection_logs.db"

    def get_all_persons(self):
        """Lấy danh sách tất cả các person_id và person_name"""
        try:
            offset = None
            persons = {}

            while True:
                records, offset = self.qdrant_client.scroll(
                    collection_name=self.collection_name,
                    limit=1000,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )

                if not records:
                    break

                for record in records:
                    payload = record.payload
                    person_id = payload.get('person_id')
                    person_name = payload.get('person_name', 'Unknown')

                    if person_id not in persons:
                        persons[person_id] = {
                            'person_id': person_id,
                            'person_name': person_name,
                            'id_number': payload.get('id_number', ''),
                            'group_name': payload.get('group_name', ''),
                            'face_count': 1,
                            'last_seen': payload.get('last_seen', payload.get('timestamp', ''))
                        }
                    else:
                        persons[person_id]['face_count'] += 1
                        current_last_seen = persons[person_id]['last_seen']
                        new_last_seen = payload.get('last_seen', payload.get('timestamp', ''))
                        if new_last_seen > current_last_seen:
                            persons[person_id]['last_seen'] = new_last_seen

                if offset is None:
                    break

            persons_list = list(persons.values())
            persons_list.sort(key=lambda x: x['last_seen'], reverse=True)

            return persons_list

        except Exception as e:
            logger.error(f"Error getting persons: {e}")
            return []

    def get_person_details(self, person_id):
        """Lấy thông tin chi tiết của một person"""
        try:
            offset = None
            person_data = {
                'person_id': person_id,
                'person_name': '',
                'id_number': '',
                'group_name': '',
                'last_seen': '',
                'encounter_count': 0,
                'faces': []
            }

            while True:
                records, offset = self.qdrant_client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="person_id",
                                match=MatchValue(value=person_id)
                            )
                        ]
                    ),
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )

                if not records:
                    break

                for record in records:
                    payload = record.payload

                    if not person_data['person_name']:
                        person_data['person_name'] = payload.get('person_name', 'Unknown')
                        person_data['id_number'] = payload.get('id_number', '')
                        person_data['group_name'] = payload.get('group_name', '')
                        person_data['last_seen'] = payload.get('last_seen', payload.get('timestamp', ''))

                    record_last_seen = payload.get('last_seen', payload.get('timestamp', ''))
                    if record_last_seen > person_data['last_seen']:
                        person_data['last_seen'] = record_last_seen

                    person_data['faces'].append({
                        'point_id': record.id,
                        'timestamp': payload.get('timestamp', ''),
                        'camera_id': payload.get('camera_id', 'N/A'),
                        'camera_ip': payload.get('camera_ip', 'N/A')
                    })

                if offset is None:
                    break

            person_data['encounter_count'] = len(person_data['faces'])
            person_data['thumbnails'] = self._get_face_thumbnails(person_id)

            return person_data

        except Exception as e:
            logger.error(f"Error getting person details: {e}")
            return None

    def get_detection_details(self, detection_id):
        """Lấy thông tin chi tiết của một detection"""
        try:
            conn = sqlite3.connect(self.sqlite_db_path)
            cursor = conn.cursor()

            cursor.execute('''
                           SELECT *
                           FROM detection_logs
                           WHERE id = ?
                           ''', (detection_id,))

            columns = [desc[0] for desc in cursor.description]
            row = cursor.fetchone()
            conn.close()

            if row:
                detection = dict(zip(columns, row))
                # Parse face_bbox JSON
                if detection.get('face_bbox'):
                    detection['face_bbox'] = json.loads(detection['face_bbox'])
                return detection

            return None

        except Exception as e:
            logger.error(f"Error getting detection details: {e}")
            return None

    def _get_face_thumbnails(self, person_id):
        """Lấy danh sách ảnh thumbnail của person"""
        thumbnails = []

        for folder in ['new', 'recognized']:
            person_folder = os.path.join(app.config['FACES_FOLDER'], folder, person_id)
            if os.path.exists(person_folder):
                for filename in sorted(os.listdir(person_folder), reverse=True):
                    if filename.endswith(('.jpg', '.jpeg', '.png')):
                        thumbnails.append({
                            'path': f'/faces/{folder}/{person_id}/{filename}',
                            'filename': filename
                        })

        return thumbnails

    def get_recent_detections(self, limit=10):
        """Lấy các detections gần nhất từ SQLite"""
        try:
            conn = sqlite3.connect(self.sqlite_db_path)
            cursor = conn.cursor()

            cursor.execute('''
                           SELECT *
                           FROM detection_logs
                           ORDER BY detection_timestamp DESC LIMIT ?
                           ''', (limit,))

            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            conn.close()

            detections = []
            for row in rows:
                detection = dict(zip(columns, row))
                # Parse JSON fields
                if detection.get('face_bbox'):
                    detection['face_bbox'] = json.loads(detection['face_bbox'])
                if detection.get('metadata'):
                    detection['metadata'] = json.loads(detection['metadata'])
                detections.append(detection)

            return detections

        except Exception as e:
            logger.error(f"Error getting recent detections: {e}")
            return []

    def update_person(self, person_id, person_name, id_number, group_name):
        """Cập nhật thông tin person"""
        try:
            offset = None
            point_ids = []

            while True:
                records, offset = self.qdrant_client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="person_id",
                                match=MatchValue(value=person_id)
                            )
                        ]
                    ),
                    limit=100,
                    offset=offset,
                    with_payload=False,
                    with_vectors=False
                )

                if not records:
                    break

                point_ids.extend([record.id for record in records])

                if offset is None:
                    break

            if point_ids:
                self.qdrant_client.set_payload(
                    collection_name=self.collection_name,
                    payload={
                        'person_name': person_name,
                        'id_number': id_number,
                        'group_name': group_name
                    },
                    points=point_ids
                )

                # Update SQLite
                self._update_sqlite_person(person_id, person_name, id_number, group_name)

                logger.info(f"Updated {len(point_ids)} points for person {person_id}")
                return True

            return False

        except Exception as e:
            logger.error(f"Error updating person: {e}")
            return False

    def _update_sqlite_person(self, person_id, person_name, id_number, group_name):
        """Cập nhật thông tin person trong SQLite"""
        try:
            conn = sqlite3.connect(self.sqlite_db_path)
            cursor = conn.cursor()

            # Update detection_logs
            cursor.execute('''
                           UPDATE detection_logs
                           SET person_name = ?
                           WHERE person_id = ?
                           ''', (person_name, person_id))

            # Update person_summary
            cursor.execute('''
                           UPDATE person_summary
                           SET person_name = ?,
                               id_number   = ?,
                               group_name  = ?
                           WHERE person_id = ?
                           ''', (person_name, id_number, group_name, person_id))

            conn.commit()
            conn.close()

        except Exception as e:
            logger.error(f"Error updating SQLite person: {e}")

    def merge_persons(self, source_person_id, target_person_id):
        """Gộp source_person vào target_person"""
        try:
            target_info = self.get_person_details(target_person_id)
            if not target_info:
                logger.error(f"Target person {target_person_id} not found")
                return False

            offset = None
            source_point_ids = []

            while True:
                records, offset = self.qdrant_client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="person_id",
                                match=MatchValue(value=source_person_id)
                            )
                        ]
                    ),
                    limit=100,
                    offset=offset,
                    with_payload=False,
                    with_vectors=False
                )

                if not records:
                    break

                source_point_ids.extend([record.id for record in records])

                if offset is None:
                    break

            if source_point_ids:
                self.qdrant_client.set_payload(
                    collection_name=self.collection_name,
                    payload={
                        'person_id': target_person_id,
                        'person_name': target_info['person_name'],
                        'id_number': target_info['id_number'],
                        'group_name': target_info['group_name']
                    },
                    points=source_point_ids
                )

                logger.info(f"Merged {len(source_point_ids)} points from {source_person_id} to {target_person_id}")

                self._move_face_images(source_person_id, target_person_id)
                self._merge_sqlite_logs(source_person_id, target_person_id, target_info)

                return True

            return False

        except Exception as e:
            logger.error(f"Error merging persons: {e}")
            return False

    def _move_face_images(self, source_person_id, target_person_id):
        """Di chuyển ảnh từ source sang target person"""
        try:
            for folder in ['new', 'recognized']:
                source_folder = os.path.join(app.config['FACES_FOLDER'], folder, source_person_id)
                target_folder = os.path.join(app.config['FACES_FOLDER'], folder, target_person_id)

                if os.path.exists(source_folder):
                    os.makedirs(target_folder, exist_ok=True)

                    for filename in os.listdir(source_folder):
                        source_file = os.path.join(source_folder, filename)
                        target_file = os.path.join(target_folder, filename)

                        counter = 1
                        base_name, ext = os.path.splitext(filename)
                        while os.path.exists(target_file):
                            target_file = os.path.join(target_folder, f"{base_name}_{counter}{ext}")
                            counter += 1

                        os.rename(source_file, target_file)

                    try:
                        os.rmdir(source_folder)
                    except:
                        pass
        except Exception as e:
            logger.error(f"Error moving face images: {e}")

    def _merge_sqlite_logs(self, source_person_id, target_person_id, target_info):
        """Merge SQLite logs từ source sang target person"""
        try:
            import sqlite3

            if not os.path.exists(self.sqlite_db_path):
                logger.warning(f"SQLite database not found: {self.sqlite_db_path}")
                return

            conn = sqlite3.connect(self.sqlite_db_path)
            cursor = conn.cursor()

            # Update detection_logs
            cursor.execute('''
                           UPDATE detection_logs
                           SET person_id   = ?,
                               person_name = ?
                           WHERE person_id = ?
                           ''', (target_person_id, target_info['person_name'], source_person_id))

            updated_logs = cursor.rowcount
            logger.info(f"Updated {updated_logs} detection logs from {source_person_id} to {target_person_id}")

            # Merge person_summary
            cursor.execute('''
                           SELECT first_seen, total_detections, cameras_detected
                           FROM person_summary
                           WHERE person_id = ?
                           ''', (source_person_id,))

            source_row = cursor.fetchone()

            if source_row:
                source_first_seen = source_row[0]
                source_total_detections = source_row[1]
                source_cameras = source_row[2]

                cursor.execute('''
                               SELECT first_seen, total_detections, cameras_detected
                               FROM person_summary
                               WHERE person_id = ?
                               ''', (target_person_id,))

                target_row = cursor.fetchone()

                if target_row:
                    target_cameras = json.loads(target_row[2]) if target_row[2] else []
                    source_cameras_list = json.loads(source_cameras) if source_cameras else []

                    merged_cameras = list(set(target_cameras + source_cameras_list))
                    earliest_first_seen = min(source_first_seen, target_row[0])
                    total_detections = target_row[1] + source_total_detections

                    cursor.execute('''
                                   UPDATE person_summary
                                   SET first_seen       = ?,
                                       total_detections = ?,
                                       cameras_detected = ?,
                                       updated_at       = CURRENT_TIMESTAMP
                                   WHERE person_id = ?
                                   ''', (earliest_first_seen, total_detections,
                                         json.dumps(merged_cameras), target_person_id))

                    logger.info(f"Merged person_summary: {source_person_id} -> {target_person_id}")

                cursor.execute('DELETE FROM person_summary WHERE person_id = ?', (source_person_id,))
                logger.info(f"Deleted source person_summary: {source_person_id}")

            conn.commit()
            conn.close()

            logger.info(f"✅ Successfully merged SQLite logs from {source_person_id} to {target_person_id}")

        except Exception as e:
            logger.error(f"❌ Error merging SQLite logs: {e}")
            if conn:
                conn.rollback()
                conn.close()

    def delete_person(self, person_id):
        """Xóa person và tất cả dữ liệu liên quan"""
        try:
            offset = None
            point_ids = []

            while True:
                records, offset = self.qdrant_client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="person_id",
                                match=MatchValue(value=person_id)
                            )
                        ]
                    ),
                    limit=100,
                    offset=offset,
                    with_payload=False,
                    with_vectors=False
                )

                if not records:
                    break

                point_ids.extend([record.id for record in records])

                if offset is None:
                    break

            if point_ids:
                self.qdrant_client.delete(
                    collection_name=self.collection_name,
                    points_selector=point_ids
                )

                logger.info(f"Deleted {len(point_ids)} points for person {person_id}")

            self._delete_face_images(person_id)
            self._delete_sqlite_logs(person_id)

            return True

        except Exception as e:
            logger.error(f"Error deleting person: {e}")
            return False

    def _delete_face_images(self, person_id):
        """Xóa tất cả ảnh của person"""
        try:
            import shutil

            for folder in ['new', 'recognized']:
                person_folder = os.path.join(app.config['FACES_FOLDER'], folder, person_id)

                if os.path.exists(person_folder):
                    shutil.rmtree(person_folder)
                    logger.info(f"Deleted folder: {person_folder}")

        except Exception as e:
            logger.error(f"Error deleting face images: {e}")

    def _delete_sqlite_logs(self, person_id):
        """Xóa tất cả logs của person trong SQLite"""
        try:
            import sqlite3

            if not os.path.exists(self.sqlite_db_path):
                logger.warning(f"SQLite database not found: {self.sqlite_db_path}")
                return

            conn = sqlite3.connect(self.sqlite_db_path)
            cursor = conn.cursor()

            cursor.execute('DELETE FROM detection_logs WHERE person_id = ?', (person_id,))
            deleted_logs = cursor.rowcount
            logger.info(f"Deleted {deleted_logs} detection logs for person {person_id}")

            cursor.execute('DELETE FROM person_summary WHERE person_id = ?', (person_id,))
            deleted_summary = cursor.rowcount
            logger.info(f"Deleted {deleted_summary} person summary for person {person_id}")

            conn.commit()
            conn.close()

            logger.info(f"✅ Successfully deleted SQLite logs for person {person_id}")

        except Exception as e:
            logger.error(f"❌ Error deleting SQLite logs: {e}")
            if conn:
                conn.rollback()
                conn.close()


# Initialize manager
face_manager = FaceIdentityManager()


# Flask routes
@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/api/persons')
def get_persons():
    """API: Get all persons"""
    persons = face_manager.get_all_persons()
    return jsonify(persons)


@app.route('/api/person/<person_id>')
def get_person(person_id):
    """API: Get person details"""
    person = face_manager.get_person_details(person_id)
    if person:
        return jsonify(person)
    return jsonify({'error': 'Person not found'}), 404


@app.route('/api/detection/<int:detection_id>')
def get_detection(detection_id):
    """API: Get detection details"""
    detection = face_manager.get_detection_details(detection_id)
    if detection:
        return jsonify(detection)
    return jsonify({'error': 'Detection not found'}), 404


@app.route('/api/recent_detections')
def get_recent_detections():
    """API: Get recent detections"""
    limit = request.args.get('limit', 10, type=int)
    detections = face_manager.get_recent_detections(limit)
    return jsonify(detections)


@app.route('/api/person/<person_id>', methods=['PUT'])
def update_person(person_id):
    """API: Update person info"""
    data = request.json
    person_name = data.get('person_name', '')
    id_number = data.get('id_number', '')
    group_name = data.get('group_name', '')

    success = face_manager.update_person(person_id, person_name, id_number, group_name)

    if success:
        # Emit update to all connected clients
        socketio.emit('person_updated', {
            'person_id': person_id,
            'person_name': person_name,
            'id_number': id_number,
            'group_name': group_name
        }, namespace='/')
        return jsonify({'success': True, 'message': 'Person updated successfully'})
    return jsonify({'success': False, 'message': 'Failed to update person'}), 500


@app.route('/api/merge', methods=['POST'])
def merge_persons():
    """API: Merge two persons"""
    data = request.json
    source_id = data.get('source_person_id')
    target_id = data.get('target_person_id')

    if not source_id or not target_id:
        return jsonify({'success': False, 'message': 'Missing person IDs'}), 400

    if source_id == target_id:
        return jsonify({'success': False, 'message': 'Cannot merge person with itself'}), 400

    success = face_manager.merge_persons(source_id, target_id)

    if success:
        socketio.emit('person_merged', {
            'source_person_id': source_id,
            'target_person_id': target_id
        }, namespace='/')
        return jsonify({'success': True, 'message': f'Successfully merged into {target_id}'})
    return jsonify({'success': False, 'message': 'Failed to merge persons'}), 500


@app.route('/api/person/<person_id>', methods=['DELETE'])
def delete_person(person_id):
    """API: Delete person and all related data"""
    success = face_manager.delete_person(person_id)

    if success:
        socketio.emit('person_deleted', {'person_id': person_id}, namespace='/')
        return jsonify({'success': True, 'message': 'Person deleted successfully'})
    return jsonify({'success': False, 'message': 'Failed to delete person'}), 500


@app.route('/faces/<path:filepath>')
def serve_face_image(filepath):
    """Serve face image files"""
    return send_from_directory(app.config['FACES_FOLDER'], filepath)


# WebSocket events
@socketio.on('connect')
def handle_connect():
    logger.info(f'Client connected: {request.sid}')
    emit('connected', {'status': 'Connected to server'})


@socketio.on('disconnect')
def handle_disconnect():
    logger.info(f'Client disconnected: {request.sid}')


@socketio.on('camera_connected')
def handle_camera_connected(data):
    """Handle camera connection event"""
    camera_id = data.get('camera_id')
    logger.info(f'📹 Camera {camera_id} connected')
    # Broadcast to all web clients (exclude sender)
    emit('camera_status', {
        'camera_id': camera_id,
        'status': 'connected'
    }, broadcast=True, include_self=False)


@socketio.on('video_frame')
def handle_video_frame(data):
    """Receive video frame from face_detect.py and broadcast to all web clients"""
    logger.debug(f"📡 Received frame from camera, broadcasting to clients...")
    # Broadcast to all connected web clients (exclude the camera sender)
    emit('video_frame', data, broadcast=True, include_self=False)


@socketio.on('new_detection')
def handle_new_detection(data):
    """Receive new detection from face_detect.py and broadcast"""
    logger.info(f'🆕 New detection: {data.get("person_name")}')
    # Broadcast to all web clients
    emit('new_detection', data, broadcast=True, include_self=False)


@socketio.on('request_recent_detections')
def handle_request_recent_detections(data):
    """Handle request for recent detections"""
    limit = data.get('limit', 10)
    detections = face_manager.get_recent_detections(limit)
    emit('recent_detections', {'detections': detections})


if __name__ == '__main__':
    # Create templates directory
    os.makedirs('templates', exist_ok=True)

    # HTML template will be created separately
    logger.info("=" * 60)
    logger.info("🌐 FACE IDENTITY MANAGEMENT WEB APP")
    logger.info("=" * 60)
    logger.info(f"📂 Faces folder: {app.config['FACES_FOLDER']}")
    logger.info(f"📌 Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")
    logger.info(f"📦 Collection: {COLLECTION_NAME}")
    logger.info(f"🔌 WebSocket: Enabled")
    logger.info("=" * 60)
    logger.info("🚀 Starting Flask server with SocketIO...")
    logger.info("🌐 Access at: http://localhost:5000")
    logger.info("⚠️  Start this BEFORE running face_detect.py")
    logger.info("=" * 60)

    # Run with eventlet for better WebSocket performance
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
