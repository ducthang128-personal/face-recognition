#!/bin/bash
# Check cleanup status and logs

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Cleanup Status${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Show disk space
df -h "/home/tlg/PycharmProjects/face_recognition/faces" 2>/dev/null || df -h .
echo ""

# Show cron job
echo -e "${YELLOW}Scheduled cleanup:${NC}"
crontab -l | grep cleanup || echo "No cleanup job found"
echo ""

# Show recent logs
if [ -f "/home/tlg/.face_recognition_logs/cleanup.log" ]; then
    echo -e "${YELLOW}Recent cleanup logs (last 20 lines):${NC}"
    tail -n 20 "/home/tlg/.face_recognition_logs/cleanup.log"
else
    echo -e "${YELLOW}No logs found yet${NC}"
fi
