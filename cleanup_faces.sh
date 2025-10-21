#!/bin/bash

# Face Recognition System - Storage Cleanup Script
# Tự động dọn dẹp thư mục faces khi dung lượng đĩa thấp
# Xóa các ảnh cũ nhất trước

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuration
FACES_DIR="$(pwd)/faces"
MIN_FREE_SPACE_GB=10  # Dung lượng tối thiểu (GB)
MIN_FREE_SPACE_BYTES=$((MIN_FREE_SPACE_GB * 1024 * 1024 * 1024))
LOG_FILE="cleanup_faces.log"
DRY_RUN=false  # Set true để chỉ xem mà không xóa
BATCH_SIZE=100  # Số file xóa mỗi lần
KEEP_DAYS=7  # Giữ lại ảnh trong X ngày gần nhất

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --min-space)
            MIN_FREE_SPACE_GB="$2"
            MIN_FREE_SPACE_BYTES=$((MIN_FREE_SPACE_GB * 1024 * 1024 * 1024))
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --keep-days)
            KEEP_DAYS="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --dry-run           Chỉ hiển thị mà không xóa file"
            echo "  --min-space GB      Dung lượng tối thiểu (default: 10GB)"
            echo "  --batch-size N      Số file xóa mỗi lần (default: 100)"
            echo "  --keep-days N       Giữ lại ảnh trong N ngày gần nhất (default: 7)"
            echo "  --help              Hiển thị trợ giúp"
            echo ""
            echo "Example:"
            echo "  $0 --dry-run                    # Xem trước không xóa"
            echo "  $0 --min-space 5 --batch-size 50"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Logging function
log() {
    local level=$1
    shift
    local message="$@"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$timestamp] [$level] $message" | tee -a "$LOG_FILE"
}

# Print colored message
print_color() {
    local color=$1
    shift
    echo -e "${color}$@${NC}"
}

# Get disk usage information
get_disk_info() {
    local mount_point=$(df "$FACES_DIR" | tail -1 | awk '{print $6}')
    local available_bytes=$(df -B1 "$FACES_DIR" | tail -1 | awk '{print $4}')
    local available_gb=$(echo "scale=2; $available_bytes / 1024 / 1024 / 1024" | bc)
    local used_percent=$(df "$FACES_DIR" | tail -1 | awk '{print $5}' | sed 's/%//')
    
    echo "$mount_point|$available_bytes|$available_gb|$used_percent"
}

# Get folder size
get_folder_size() {
    local folder=$1
    if [ -d "$folder" ]; then
        du -sb "$folder" 2>/dev/null | awk '{print $1}'
    else
        echo "0"
    fi
}

# Human readable size
human_readable_size() {
    local bytes=$1
    if [ $bytes -lt 1024 ]; then
        echo "${bytes}B"
    elif [ $bytes -lt $((1024*1024)) ]; then
        echo "$(echo "scale=2; $bytes/1024" | bc)KB"
    elif [ $bytes -lt $((1024*1024*1024)) ]; then
        echo "$(echo "scale=2; $bytes/1024/1024" | bc)MB"
    else
        echo "$(echo "scale=2; $bytes/1024/1024/1024" | bc)GB"
    fi
}

# Count files in directory
count_files() {
    local dir=$1
    if [ -d "$dir" ]; then
        find "$dir" -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) 2>/dev/null | wc -l
    else
        echo "0"
    fi
}

# Delete old files from a directory
cleanup_directory() {
    local dir=$1
    local dir_name=$2
    
    if [ ! -d "$dir" ]; then
        log "WARN" "Directory not found: $dir"
        return 0
    fi
    
    # Find files older than KEEP_DAYS and sort by modification time (oldest first)
    local old_files=$(find "$dir" -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) -mtime +$KEEP_DAYS -printf '%T+ %p\n' 2>/dev/null | sort | head -n $BATCH_SIZE)
    
    if [ -z "$old_files" ]; then
        log "INFO" "No old files found in $dir_name (older than $KEEP_DAYS days)"
        return 0
    fi
    
    local file_count=$(echo "$old_files" | wc -l)
    local deleted_count=0
    local freed_space=0
    
    print_color "$YELLOW" "📁 Processing: $dir_name ($file_count files to clean)"
    
    while IFS= read -r line; do
        local filepath=$(echo "$line" | awk '{print $2}')
        local filesize=$(stat -f%z "$filepath" 2>/dev/null || stat -c%s "$filepath" 2>/dev/null || echo "0")
        
        if [ "$DRY_RUN" = true ]; then
            print_color "$CYAN" "   [DRY-RUN] Would delete: $filepath ($(human_readable_size $filesize))"
            ((deleted_count++))
            freed_space=$((freed_space + filesize))
        else
            if rm -f "$filepath" 2>/dev/null; then
                log "INFO" "Deleted: $filepath ($(human_readable_size $filesize))"
                ((deleted_count++))
                freed_space=$((freed_space + filesize))
            else
                log "ERROR" "Failed to delete: $filepath"
            fi
        fi
    done <<< "$old_files"
    
    if [ $deleted_count -gt 0 ]; then
        print_color "$GREEN" "   ✓ Cleaned $deleted_count files, freed $(human_readable_size $freed_space)"
    fi
    
    # Clean empty directories
    if [ "$DRY_RUN" = false ]; then
        find "$dir" -type d -empty -delete 2>/dev/null || true
    fi
    
    echo "$freed_space"
}

# Main cleanup function
main() {
    print_color "$BLUE" "========================================"
    print_color "$BLUE" "  Face Storage Cleanup Utility"
    print_color "$BLUE" "========================================"
    echo ""
    
    if [ "$DRY_RUN" = true ]; then
        print_color "$YELLOW" "⚠️  DRY-RUN MODE: No files will be deleted"
        echo ""
    fi
    
    log "INFO" "Starting cleanup process..."
    log "INFO" "Configuration: MIN_SPACE=${MIN_FREE_SPACE_GB}GB, BATCH=${BATCH_SIZE}, KEEP_DAYS=${KEEP_DAYS}"
    
    # Check if faces directory exists
    if [ ! -d "$FACES_DIR" ]; then
        print_color "$RED" "❌ Error: Faces directory not found: $FACES_DIR"
        log "ERROR" "Faces directory not found: $FACES_DIR"
        exit 1
    fi
    
    # Get disk information
    IFS='|' read -r mount_point available_bytes available_gb used_percent <<< "$(get_disk_info)"
    
    print_color "$CYAN" "📊 Current Disk Status:"
    echo "   Mount point: $mount_point"
    echo "   Available: ${available_gb}GB"
    echo "   Used: ${used_percent}%"
    echo "   Threshold: ${MIN_FREE_SPACE_GB}GB"
    echo ""
    
    # Get faces directory statistics
    print_color "$CYAN" "📂 Faces Directory Statistics:"
    
    local captured_size=$(get_folder_size "$FACES_DIR/captured")
    local processed_size=$(get_folder_size "$FACES_DIR/processed")
    local new_size=$(get_folder_size "$FACES_DIR/new")
    local recognized_size=$(get_folder_size "$FACES_DIR/recognized")
    local total_size=$((captured_size + processed_size + new_size + recognized_size))
    
    local captured_count=$(count_files "$FACES_DIR/captured")
    local processed_count=$(count_files "$FACES_DIR/processed")
    local new_count=$(count_files "$FACES_DIR/new")
    local recognized_count=$(count_files "$FACES_DIR/recognized")
    local total_count=$((captured_count + processed_count + new_count + recognized_count))
    
    echo "   📸 captured/   : $captured_count files, $(human_readable_size $captured_size)"
    echo "   ⚙️  processed/  : $processed_count files, $(human_readable_size $processed_size)"
    echo "   🆕 new/        : $new_count files, $(human_readable_size $new_size)"
    echo "   ✅ recognized/ : $recognized_count files, $(human_readable_size $recognized_size)"
    echo "   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "   📦 Total       : $total_count files, $(human_readable_size $total_size)"
    echo ""
    
    # Check if cleanup is needed
    if [ $available_bytes -gt $MIN_FREE_SPACE_BYTES ]; then
        print_color "$GREEN" "✅ Disk space is sufficient (${available_gb}GB > ${MIN_FREE_SPACE_GB}GB)"
        log "INFO" "Cleanup not needed. Available: ${available_gb}GB"
        echo ""
        print_color "$CYAN" "💡 Tip: Run with --dry-run to see what would be cleaned"
        exit 0
    fi
    
    print_color "$YELLOW" "⚠️  Low disk space detected! Starting cleanup..."
    log "WARN" "Low disk space: ${available_gb}GB < ${MIN_FREE_SPACE_GB}GB"
    echo ""
    
    # Start cleanup process
    local total_freed=0
    
    # Priority 1: Clean captured/ (full frames - largest files)
    if [ -d "$FACES_DIR/captured" ]; then
        freed=$(cleanup_directory "$FACES_DIR/captured" "captured/ (full frames)")
        total_freed=$((total_freed + freed))
    fi
    
    # Check if we have enough space now
    IFS='|' read -r mount_point available_bytes available_gb used_percent <<< "$(get_disk_info)"
    if [ $available_bytes -gt $MIN_FREE_SPACE_BYTES ]; then
        print_color "$GREEN" "✅ Sufficient space achieved after cleaning captured/"
        log "INFO" "Cleanup completed. Available: ${available_gb}GB"
        print_cleanup_summary "$total_freed"
        exit 0
    fi
    
    # Priority 2: Clean processed/ (processed frames with face boxes)
    if [ -d "$FACES_DIR/processed" ]; then
        freed=$(cleanup_directory "$FACES_DIR/processed" "processed/ (annotated frames)")
        total_freed=$((total_freed + freed))
    fi
    
    # Check again
    IFS='|' read -r mount_point available_bytes available_gb used_percent <<< "$(get_disk_info)"
    if [ $available_bytes -gt $MIN_FREE_SPACE_BYTES ]; then
        print_color "$GREEN" "✅ Sufficient space achieved after cleaning processed/"
        log "INFO" "Cleanup completed. Available: ${available_gb}GB"
        print_cleanup_summary "$total_freed"
        exit 0
    fi
    
    # Priority 3: Clean old face crops (but keep more recent ones)
    print_color "$YELLOW" "⚠️  Still need more space, cleaning old face crops..."
    
    if [ -d "$FACES_DIR/new" ]; then
        freed=$(cleanup_directory "$FACES_DIR/new" "new/ (unrecognized faces)")
        total_freed=$((total_freed + freed))
    fi
    
    if [ -d "$FACES_DIR/recognized" ]; then
        freed=$(cleanup_directory "$FACES_DIR/recognized" "recognized/ (known faces)")
        total_freed=$((total_freed + freed))
    fi
    
    # Final status
    IFS='|' read -r mount_point available_bytes available_gb used_percent <<< "$(get_disk_info)"
    
    print_cleanup_summary "$total_freed"
    
    if [ $available_bytes -gt $MIN_FREE_SPACE_BYTES ]; then
        print_color "$GREEN" "✅ Cleanup successful! Available: ${available_gb}GB"
        log "INFO" "Cleanup completed successfully. Available: ${available_gb}GB"
        exit 0
    else
        print_color "$YELLOW" "⚠️  Warning: Still low on space (${available_gb}GB)"
        print_color "$YELLOW" "💡 Consider: Reducing --keep-days or increasing --batch-size"
        log "WARN" "Cleanup completed but space still low: ${available_gb}GB"
        exit 1
    fi
}

# Print cleanup summary
print_cleanup_summary() {
    local total_freed=$1
    
    echo ""
    print_color "$BLUE" "========================================"
    print_color "$BLUE" "  Cleanup Summary"
    print_color "$BLUE" "========================================"
    
    IFS='|' read -r mount_point available_bytes available_gb used_percent <<< "$(get_disk_info)"
    
    echo "   💾 Space freed: $(human_readable_size $total_freed)"
    echo "   📊 Available now: ${available_gb}GB"
    echo "   📈 Disk usage: ${used_percent}%"
    echo ""
    
    log "INFO" "Total space freed: $(human_readable_size $total_freed)"
}

# Run main function
main

# Create cron job helper
if [ "$DRY_RUN" = false ] && [ $available_bytes -gt $MIN_FREE_SPACE_BYTES ]; then
    cat > install_cron.sh << 'CRONEOF'
#!/bin/bash
# Install cron job for automatic cleanup

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cleanup_faces.sh"

# Run every day at 2 AM
CRON_ENTRY="0 2 * * * $SCRIPT_PATH >> /var/log/face_cleanup.log 2>&1"

# Add to crontab
(crontab -l 2>/dev/null | grep -v "cleanup_faces.sh"; echo "$CRON_ENTRY") | crontab -

echo "✅ Cron job installed successfully"
echo "   Schedule: Daily at 2:00 AM"
echo "   Log file: /var/log/face_cleanup.log"
echo ""
echo "To view cron jobs: crontab -l"
echo "To remove: crontab -e"
CRONEOF
    chmod +x install_cron.sh
fi
