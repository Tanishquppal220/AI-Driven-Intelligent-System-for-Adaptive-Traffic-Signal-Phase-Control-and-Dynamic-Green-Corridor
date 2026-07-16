# Use a lightweight Python base image
FROM python:3.12-slim

# Install system dependencies required for OpenCV, audio processing (librosa), and ML libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory
WORKDIR /app

# Copy only dependency definitions first to leverage Docker cache
COPY pyproject.toml uv.lock ./

# Install dependencies using uv (creates a virtual environment by default)
RUN uv sync --frozen --no-dev

# Copy the rest of the application code
COPY . .

# Ensure the virtual environment is in the PATH
ENV PATH="/app/.venv/bin:$PATH"

# Set environment variables for production
ENV FLASK_HOST="0.0.0.0"
ENV FLASK_PORT=5000
ENV FLASK_DEBUG="False"

# Expose the port the app runs on
EXPOSE 5000

# Start the application using Gunicorn (WSGI server)
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "-k", "eventlet", "--timeout", "120", "gui:create_app()"]
