#!/bin/bash

# Face Recognition System - Environment Setup Script
# Author: Generated for TWC_PC Project
# Description: Khởi tạo môi trường ảo và cài đặt thư viện

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project configuration
VENV_NAME="venv_face_recognition"
PYTHON_CMD="python3"
PROJECT_DIR=$(pwd)

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Face Recognition System Setup${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Check if Python 3 is installed
echo -e "${YELLOW}[1/7]${NC} Checking Python installation..."
if ! command -v $PYTHON_CMD &> /dev/null; then
    echo -e "${RED}Error: Python 3 is not installed!${NC}"
    echo "Please install Python 3.8 or higher"
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD --version)
echo -e "${GREEN}✓${NC} Found: $PYTHON_VERSION"
echo ""

# Check if pip is installed
echo -e "${YELLOW}[2/7]${NC} Checking pip installation..."
if ! $PYTHON_CMD -m pip --version &> /dev/null; then
    echo -e "${RED}Error: pip is not installed!${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} pip is installed"
echo ""

# Create virtual environment
echo -e "${YELLOW}[3/7]${NC} Creating virtual environment: ${VENV_NAME}..."
if [ -d "$VENV_NAME" ]; then
    echo -e "${YELLOW}⚠${NC}  Virtual environment already exists"
    read -p "Do you want to remove and recreate it? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "$VENV_NAME"
        $PYTHON_CMD -m venv "$VENV_NAME"
        echo -e "${GREEN}✓${NC} Virtual environment recreated"
    else
        echo -e "${YELLOW}⚠${NC}  Using existing virtual environment"
    fi
else
    $PYTHON_CMD -m venv "$VENV_NAME"
    echo -e "${GREEN}✓${NC} Virtual environment created"
fi
echo ""

# Activate virtual environment
echo -e "${YELLOW}[4/7]${NC} Activating virtual environment..."
source "$VENV_NAME/bin/activate"
echo -e "${GREEN}✓${NC} Virtual environment activated"
echo ""

# Upgrade pip
echo -e "${YELLOW}[5/7]${NC} Upgrading pip..."
pip install --upgrade pip setuptools wheel
echo -e "${GREEN}✓${NC} pip upgraded"
echo ""

# Install requirements
echo -e "${YELLOW}[6/7]${NC} Installing Python packages from requirements.txt..."
if [ ! -f "requirements.txt" ]; then
    echo -e "${RED}Error: requirements.txt not found!${NC}"
    exit 1
fi

echo -e "${BLUE}Installing packages (this may take a few minutes)...${NC}"
pip install -r requirements.txt

echo -e "${GREEN}✓${NC} All packages installed successfully"
echo ""

# Create necessary directories
echo -e "${YELLOW}[7/7]${NC} Creating project directories..."
mkdir -p faces/new
mkdir -p faces/recognized
mkdir -p faces/captured
mkdir -p faces/processed
mkdir -p models
mkdir -p templates

echo -e "${GREEN}✓${NC} Directories created:"
echo "   - faces/new (for new detected faces)"
echo "   - faces/recognized (for recognized faces)"
echo "   - faces/captured (for full frames)"
echo "   - faces/processed (for processed frames)"
echo "   - models (for dlib models)"
echo "   - templates (for Flask templates)"
echo ""

# Download dlib models (optional)
echo -e "${YELLOW}📦${NC} Dlib Models Information:"
echo "You need to download the following dlib models:"
echo ""
echo "1. shape_predictor_68_face_landmarks.dat"
echo "   Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
echo "   Extract and place in: ./models/"
echo ""
echo "2. dlib_face_recognition_resnet_model_v1.dat"
echo "   Download from: http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2"
echo "   Extract and place in: ./models/"
echo ""

read -p "Do you want to download dlib models automatically? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${BLUE}Downloading dlib models...${NC}"
    cd models
    
    # Download shape predictor
    if [ ! -f "shape_predictor_68_face_landmarks.dat" ]; then
        echo "Downloading shape_predictor_68_face_landmarks.dat..."
        wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
        bunzip2 shape_predictor_68_face_landmarks.dat.bz2
        echo -e "${GREEN}✓${NC} Downloaded shape_predictor_68_face_landmarks.dat"
    else
        echo -e "${YELLOW}⚠${NC}  shape_predictor_68_face_landmarks.dat already exists"
    fi
    
    # Download face recognition model
    if [ ! -f "dlib_face_recognition_resnet_model_v1.dat" ]; then
        echo "Downloading dlib_face_recognition_resnet_model_v1.dat..."
        wget http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2
        bunzip2 dlib_face_recognition_resnet_model_v1.dat.bz2
        echo -e "${GREEN}✓${NC} Downloaded dlib_face_recognition_resnet_model_v1.dat"
    else
        echo -e "${YELLOW}⚠${NC}  dlib_face_recognition_resnet_model_v1.dat already exists"
    fi
    
    cd "$PROJECT_DIR"
    echo ""
fi

# Install Qdrant (Docker instructions)
echo -e "${YELLOW}🐳${NC} Qdrant Vector Database:"
echo "You need to have Qdrant running. Install with Docker:"
echo ""
echo "  docker run -p 6333:6333 qdrant/qdrant"
echo ""
echo "Or install locally following: https://qdrant.tech/documentation/quick-start/"
echo ""

# Summary
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Setup Complete! 🎉${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${BLUE}Installed packages:${NC}"
pip list | grep -E "(opencv|dlib|numpy|qdrant|Flask|socketio)"
echo ""

echo -e "${BLUE}Next steps:${NC}"
echo ""
echo "1. Activate virtual environment:"
echo -e "   ${GREEN}source $VENV_NAME/bin/activate${NC}"
echo ""
echo "2. Make sure Qdrant is running:"
echo -e "   ${GREEN}docker run -p 6333:6333 qdrant/qdrant${NC}"
echo ""
echo "3. Start the web application first:"
echo -e "   ${GREEN}python face_webapp.py${NC}"
echo ""
echo "4. Then start the face detection system:"
echo -e "   ${GREEN}python face_ws.py${NC}"
echo ""
echo "5. Access web interface at:"
echo -e "   ${GREEN}http://localhost:5000${NC}"
echo ""
echo -e "${YELLOW}Note:${NC} Make sure dlib models are in ./models/ directory"
echo ""

# Create activation helper script
cat > activate.sh << 'EOF'
#!/bin/bash
source venv_face_recognition/bin/activate
echo "✓ Virtual environment activated"
echo "Run 'deactivate' to exit"
EOF
chmod +x activate.sh

echo -e "${GREEN}💡 Tip:${NC} Run ${GREEN}./activate.sh${NC} to quickly activate the environment"
echo ""
echo -e "${BLUE}========================================${NC}"
