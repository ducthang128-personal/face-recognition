#!/bin/bash

# Install Automatic Cleanup for Face Recognition System
# Cài đặt cleanup tự động chạy định kỳ

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEANUP_SCRIPT="$SCRIPT_DIR/cleanup_faces.sh"
LOG_DIR="$HOME/.face_recognition_logs"
LOG_FILE="$LOG_DIR/cleanup.log"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Auto Cleanup Installation${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Check if cleanup script exists
if [ ! -f "$CLEANUP_SCRIPT" ]; then
    echo -e "${RED}❌ Error: cleanup_faces.sh not found!${NC}"
    echo "Please make sure cleanup_faces.sh is in the same directory"
    exit 1
fi

# Make cleanup script executable
chmod +x "$CLEANUP_SCRIPT"
echo -e "${GREEN}✓${NC} Cleanup script made executable"

# Create log directory
mkdir -p "$LOG_DIR"
echo -e "${GREEN}✓${NC} Log directory created: $LOG_DIR"
echo ""

# Ask for configuration
echo -e "${YELLOW}Configuration:${NC}"
echo ""

read -p "Minimum free space threshold (GB) [default: 10]: " MIN_SPACE
MIN_SPACE=${MIN_SPACE:-10}

read -p "Keep files from last N days [default: 7]: " KEEP_DAYS
KEEP_DAYS=${KEEP_DAYS:-7}

read -p "Schedule (cron format) [default: 0 2 * * *] (2 AM daily): " SCHEDULE
SCHEDULE=${SCHEDULE:-"0 2 * * *"}

echo ""
echo -e "${BLUE}Summary:${NC}"
echo "   Min free space: ${MIN_SPACE}GB"
echo "   Keep recent: ${KEEP_DAYS} days"
echo "   Schedule: $SCHEDULE"
echo "   Log file: $LOG_FILE"
echo ""

read -p "Install with these settings? (y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Installation cancelled"
    exit 0
fi

# Create wrapper script
WRAPPER_SCRIPT="$SCRIPT_DIR/cleanup_wrapper.sh"
cat > "$WRAPPER_SCRIPT" << EOF
#!/bin/bash
# Auto-generated wrapper for cleanup_faces.sh

cd "$SCRIPT_DIR"
"$CLEANUP_SCRIPT" --min-space $MIN_SPACE --keep-days $KEEP_DAYS >> "$LOG_FILE" 2>&1

# Rotate log if too large (> 10MB)
if [ -f "$LOG_FILE" ] && [ \$(stat -f%z "$LOG_FILE" 2>/dev/null || stat -c%s "$LOG_FILE" 2>/dev/null) -gt 10485760 ]; then
    mv "$LOG_FILE" "$LOG_FILE.old"
    echo "[\$(date '+%Y-%m-%d %H:%M:%S')] Log rotated" > "$LOG_FILE"
fi
EOF

chmod +x "$WRAPPER_SCRIPT"
echo -e "${GREEN}✓${NC} Wrapper script created"

# Install cron job
CRON_ENTRY="$SCHEDULE $WRAPPER_SCRIPT"

# Remove old entries first
(crontab -l 2>/dev/null | grep -v "cleanup_faces.sh" | grep -v "cleanup_wrapper.sh"; echo "$CRON_ENTRY") | crontab -

echo -e "${GREEN}✓${NC} Cron job installed"
echo ""

# Create manual run script
cat > "$SCRIPT_DIR/run_cleanup_now.sh" << 'EOF'
#!/bin/bash
# Run cleanup manually

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$SCRIPT_DIR/cleanup_faces.sh" "$@"
EOF
chmod +x "$SCRIPT_DIR/run_cleanup_now.sh"

# Create check status script
cat > "$SCRIPT_DIR/check_cleanup_status.sh" << STATUSEOF
#!/bin/bash
# Check cleanup status and logs

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "\${BLUE}========================================\${NC}"
echo -e "\${BLUE}  Cleanup Status\${NC}"
echo -e "\${BLUE}========================================\${NC}"
echo ""

# Show disk space
df -h "$SCRIPT_DIR/faces" 2>/dev/null || df -h .
echo ""

# Show cron job
echo -e "\${YELLOW}Scheduled cleanup:\${NC}"
crontab -l | grep cleanup || echo "No cleanup job found"
echo ""

# Show recent logs
if [ -f "$LOG_FILE" ]; then
    echo -e "\${YELLOW}Recent cleanup logs (last 20 lines):\${NC}"
    tail -n 20 "$LOG_FILE"
else
    echo -e "\${YELLOW}No logs found yet\${NC}"
fi
STATUSEOF
chmod +x "$SCRIPT_DIR/check_cleanup_status.sh"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Installation Complete! 🎉${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${BLUE}Useful commands:${NC}"
echo ""
echo -e "1. Run cleanup manually:"
echo -e "   ${GREEN}./run_cleanup_now.sh${NC}"
echo ""
echo -e "2. Test without deleting (dry-run):"
echo -e "   ${GREEN}./run_cleanup_now.sh --dry-run${NC}"
echo ""
echo -e "3. Check status and logs:"
echo -e "   ${GREEN}./check_cleanup_status.sh${NC}"
echo ""
echo -e "4. View full logs:"
echo -e "   ${GREEN}tail -f $LOG_FILE${NC}"
echo ""
echo -e "5. Edit cron schedule:"
echo -e "   ${GREEN}crontab -e${NC}"
echo ""
echo -e "6. Remove auto cleanup:"
echo -e "   ${GREEN}crontab -e${NC} (then delete the cleanup_wrapper.sh line)"
echo ""
echo -e "${YELLOW}Next automatic cleanup: $(date -d "$SCHEDULE" 2>/dev/null || echo "Check with: crontab -l")${NC}"
echo ""
