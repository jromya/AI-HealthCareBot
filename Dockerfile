# ── Base image ──────────────────────────────────────────────────────────────
FROM python:3.10-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# TensorFlow: suppress verbose logs in production
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV TF_ENABLE_ONEDNN_OPTS=0

# Working directory inside the container
WORKDIR /app

# ── System dependencies ──────────────────────────────────────────────────────
# libgomp1  → required by scikit-learn / numpy
# libgl1    → required by opencv-python (cv2)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    libgomp1 \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ──────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application files ────────────────────────────────────────────────────────
COPY . .

# ── Static files ─────────────────────────────────────────────────────────────
# collectstatic is safe to run here (whitenoise serves them at runtime)
RUN python manage.py collectstatic --noinput || true

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Production server ─────────────────────────────────────────────────────────
# gunicorn: production-grade WSGI server (NOT manage.py runserver)
# --workers 2  → 2 worker processes (safe for 512MB RAM)
# --timeout 120 → allow 120s for ML model inference
CMD ["gunicorn", "AI_HealthCareBot_Website.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--timeout", "120", \
     "--log-level", "info"]
