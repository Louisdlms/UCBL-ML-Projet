FROM python:3.11-slim

WORKDIR /app

COPY serving/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy API and training code (needs project-root build context)
COPY serving/api.py ./api.py
COPY scripts ./scripts

ENV PYTHONPATH=/app
ENV PORT=8080
EXPOSE 8080

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]
