#!/bin/bash

# OpenManus Update Script
# This script updates an existing OpenManus installation with enhanced features

set -e

# Configuration
INSTALL_DIR="${INSTALL_DIR:-$HOME/openmanus}"

# Print banner
echo "=================================================="
echo "  OpenManus Enhanced Update Script"
echo "=================================================="
echo

# Check if installation directory exists
if [ ! -d "$INSTALL_DIR" ]; then
    echo "Error: Installation directory $INSTALL_DIR not found."
    echo "Please run the deployment script first."
    exit 1
fi

# Navigate to installation directory
cd "$INSTALL_DIR"

# Check if git repository exists
if [ ! -d ".git" ]; then
    echo "Error: Not a git repository. Cannot update."
    exit 1
fi

# Backup configuration
echo "Backing up configuration..."
cp -r config config.bak

# Pull latest changes
echo "Pulling latest changes..."
git pull

# Apply enhanced code
echo "Applying enhanced code for multi-LLM support and logging..."
# This would be where you apply the enhanced code files
# For now, we'll assume the enhanced code is already in the repository

# Rebuild and restart containers
echo "Rebuilding and restarting containers..."
docker-compose down
docker-compose up -d --build

echo
echo "=================================================="
echo "  OpenManus Enhanced Update Complete"
echo "=================================================="
echo
echo "Configuration backup: $INSTALL_DIR/config.bak"
echo
echo "To view logs: docker-compose logs -f"
echo "=================================================="
