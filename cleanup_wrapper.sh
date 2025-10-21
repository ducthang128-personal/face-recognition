#!/bin/bash
# Auto-generated wrapper for cleanup_faces.sh

cd "/home/tlg/PycharmProjects/face_recognition"
"/home/tlg/PycharmProjects/face_recognition/cleanup_faces.sh" --min-space 10 --keep-days 7 >> "/home/tlg/.face_recognition_logs/cleanup.log" 2>&1

# Rotate log if too large (> 10MB)
if [ -f "/home/tlg/.face_recognition_logs/cleanup.log" ] && [ $(stat -f%z "/home/tlg/.face_recognition_logs/cleanup.log" 2>/dev/null || stat -c%s "/home/tlg/.face_recognition_logs/cleanup.log" 2>/dev/null) -gt 10485760 ]; then
    mv "/home/tlg/.face_recognition_logs/cleanup.log" "/home/tlg/.face_recognition_logs/cleanup.log.old"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Log rotated" > "/home/tlg/.face_recognition_logs/cleanup.log"
fi
