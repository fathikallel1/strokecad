# StrokeCAD server image. frontend/dist is in the repository; rebuild it only after changing the interface.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY models models
COPY frontend/dist frontend/dist
ENV STROKECAD_DATA=/data
VOLUME /data
EXPOSE 8770
WORKDIR /app/backend
CMD ["python", "-m", "strokecad", "--host", "0.0.0.0", "--no-browser"]
