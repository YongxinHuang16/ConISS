ARG BASE_IMAGE=jrun_serve-jrun-server
FROM ${BASE_IMAGE}
USER root
WORKDIR /opt/toxicity-lifecycle
COPY service.py ./service.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8091/healthz', timeout=3)" || exit 1
ENTRYPOINT ["python", "/opt/toxicity-lifecycle/service.py"]
CMD []
