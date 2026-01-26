FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py ./

ENV PORT=8081
EXPOSE 8081

CMD ["streamlit", "run", "api.py", "--server.address", "0.0.0.0", "--server.port", "8081"]
