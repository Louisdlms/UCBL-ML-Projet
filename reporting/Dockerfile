FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY project.py ./

ENV EVIDENTLY_WORKSPACE=/app/workspace
ENV PORT=8082
EXPOSE 8082

CMD python project.py && evidently ui --host 0.0.0.0 --port 8082
