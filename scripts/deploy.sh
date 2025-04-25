#!/bin/bash

# OpenManus Deployment Script
# This script automates the deployment of OpenManus with enhanced multi-LLM support and logging

set -e

# Configuration
INSTALL_DIR="${INSTALL_DIR:-$HOME/openmanus}"
CONFIG_DIR="$INSTALL_DIR/config"
WORKSPACE_DIR="$INSTALL_DIR/workspace"
LOGS_DIR="$INSTALL_DIR/logs"
REPO_URL="https://github.com/mannaandpoem/OpenManus.git"
BRANCH="main"

# Print banner
echo "=================================================="
echo "  OpenManus Enhanced Deployment Script"
echo "=================================================="
echo

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "Docker is not installed. Installing Docker..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    sudo usermod -aG docker $USER
    echo "Docker installed. You may need to log out and back in for group changes to take effect."
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo "Docker Compose is not installed. Installing Docker Compose..."
    sudo curl -L "https://github.com/docker/compose/releases/download/v2.18.1/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
    sudo chmod +x /usr/local/bin/docker-compose
    echo "Docker Compose installed."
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

# Build and start Docker containers
echo "Building and starting Docker containers..."
docker-compose up -d --build

echo
echo "=================================================="
echo "  OpenManus Enhanced Deployment Complete"
echo "=================================================="
echo
echo "Installation directory: $INSTALL_DIR"
echo "Configuration file: $CONFIG_DIR/config.toml"
echo "Logs directory: $LOGS_DIR"
echo
echo "To view logs: docker-compose logs -f"
echo "To stop: docker-compose down"
echo "To restart: docker-compose restart"
echo
echo "Don't forget to edit your configuration file to add API keys!"
echo "=================================================="
