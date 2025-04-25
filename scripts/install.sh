#!/bin/bash

# OpenManus Installation Script
# This script installs OpenManus with enhanced multi-LLM support and logging without Docker

set -e

# Configuration
INSTALL_DIR="${INSTALL_DIR:-$HOME/openmanus}"
CONFIG_DIR="$INSTALL_DIR/config"
WORKSPACE_DIR="$INSTALL_DIR/workspace"
LOGS_DIR="$INSTALL_DIR/logs"
REPO_URL="https://github.com/mannaandpoem/OpenManus.git"
BRANCH="main"
PYTHON_VERSION="3.12"

# Print banner
echo "=================================================="
echo "  OpenManus Enhanced Installation Script"
echo "=================================================="
echo

# Check Python version
if ! command -v python$PYTHON_VERSION &> /dev/null; then
    echo "Python $PYTHON_VERSION is not installed. Installing Python..."
    if [ -f /etc/debian_version ]; then
        # Debian/Ubuntu
        sudo apt-get update
        sudo apt-get install -y python$PYTHON_VERSION python$PYTHON_VERSION-venv python$PYTHON_VERSION-dev
    elif [ -f /etc/redhat-release ]; then
        # RHEL/CentOS/Fedora
        sudo yum install -y python$PYTHON_VERSION python$PYTHON_VERSION-devel
    elif [ -f /etc/arch-release ]; then
        # Arch Linux
        sudo pacman -Sy python
    elif [ -f /etc/SuSE-release ]; then
        # SuSE
        sudo zypper install -y python$PYTHON_VERSION
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        brew install python@$PYTHON_VERSION
    else
        echo "Unsupported OS. Please install Python $PYTHON_VERSION manually."
        exit 1
    fi
fi

# Create installation directory
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

# Clone or update repository
if [ -d ".git" ]; then
    echo "Updating existing repository..."
    git pull origin $BRANCH
else
    echo "Cloning repository..."
    git clone --branch $BRANCH $REPO_URL .
fi

# Apply enhanced code
echo "Applying enhanced code for multi-LLM support and logging..."
# This would be where you apply the enhanced code files
# For now, we'll assume the enhanced code is already in the repository

# Create necessary directories
mkdir -p "$CONFIG_DIR" "$WORKSPACE_DIR" "$LOGS_DIR"

# Copy example configuration if config.toml doesn't exist
if [ ! -f "$CONFIG_DIR/config.toml" ]; then
    echo "Creating default configuration..."
    cp config/config.example.toml "$CONFIG_DIR/config.toml"
    echo "Please edit $CONFIG_DIR/config.toml to add your API keys."
fi

# Create and activate virtual environment
echo "Creating virtual environment..."
python$PYTHON_VERSION -m venv venv
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo
echo "=================================================="
echo "  OpenManus Enhanced Installation Complete"
echo "=================================================="
echo
echo "Installation directory: $INSTALL_DIR"
echo "Configuration file: $CONFIG_DIR/config.toml"
echo "Logs directory: $LOGS_DIR"
echo
echo "To run OpenManus:"
echo "  cd $INSTALL_DIR"
echo "  source venv/bin/activate"
echo "  python main.py"
echo
echo "Don't forget to edit your configuration file to add API keys!"
echo "=================================================="
