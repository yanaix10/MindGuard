FROM python:3.11-slim

WORKDIR /app

ARG REQUIREMENTS_FILE=backend/requirements.txt
COPY backend/requirements*.txt ./backend/
RUN pip install --no-cache-dir -r ${REQUIREMENTS_FILE}

COPY model/ ./model/
COPY backend/ ./backend/

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
