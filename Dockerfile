# MazeBench web app, ready for Hugging Face Spaces (Docker) or any host that runs a container.
#   docker build -t mazebench .
#   docker run -p 7860:7860 mazebench        -> http://localhost:7860
# Runs with the public-demo caps from configs/demo_limits.yaml. Add -e MAZEBENCH_LOCAL=1 to lift them.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# Hugging Face Spaces runs the container as user 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
# Torch comes from the CPU-only index (~200 MB instead of several GB with CUDA); pytest is not needed to serve.
COPY requirements.txt .
RUN grep -vE '^(torch|pytest)==' requirements.txt > /tmp/req.txt \
 && pip install -r /tmp/req.txt \
 && pip install "$(grep -E '^torch==' requirements.txt)" --index-url https://download.pytorch.org/whl/cpu

# The app reads configs/, examples/ and results/tuning/ relative to the repo root, so the package is
# installed in editable mode from /app. .dockerignore lets only those (plus the package) into the build;
# results/tuning is optional: without it the app uses each robot's default settings.
COPY --chown=user . .
RUN pip install --no-deps -e .

USER user
EXPOSE 7860
CMD ["mazebench", "app", "--host", "0.0.0.0", "--port", "7860"]
