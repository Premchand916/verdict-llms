FROM python:3.12-slim

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dep installation
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:$PATH"

# Copy project files
COPY pyproject.toml .
COPY verdict/ ./verdict/
COPY data/ ./data/
COPY dashboard/ ./dashboard/

# Install Python dependencies
RUN uv pip install --system -e .

# Default DB path inside container
ENV VERDICT_DB_URL=sqlite:////app/data/verdict.db

# Expose dashboard port
EXPOSE 8000

# Default: start the dashboard
CMD ["uvicorn", "dashboard.app:app", "--host", "0.0.0.0", "--port", "8000"]
