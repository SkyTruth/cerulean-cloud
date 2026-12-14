# Build with scripts/staging_restore as context. No SQL or deployment tooling.
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir 'google-cloud-storage>=2.16,<4'
COPY control.py observer.py /app/observer/
USER 65532:65532
ENTRYPOINT ["python", "-m", "observer.observer"]
