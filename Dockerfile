FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p /app/logs /app/workspace

# Set environment variables
ENV PYTHONPATH=/app
ENV OPENMANUS_LOG_DIR=/app/logs

# Expose port for potential web interface
EXPOSE 8000

# Run the application
CMD ["python", "main.py"]
