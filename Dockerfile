FROM python:3.11-slim

WORKDIR /app

# System deps for building native packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create instance dir for SQLite
RUN mkdir -p /app/instance

EXPOSE 8501 8000

# Default: run Streamlit (override in docker-compose for API)
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port", "8501", "--server.address", "0.0.0.0"]
