# The default build starts with upstream PyTorch, no previous Toxicity image.
ARG PYTORCH_IMAGE=pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime@sha256:923f687790bec78081c357e71dcd5dcef80b0cc00f6c34484902a5e83362c854
FROM ${PYTORCH_IMAGE} AS dependencies
USER root
WORKDIR /app
RUN apt-get -o Acquire::Retries=3 update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server ca-certificates && \
    rm -f /etc/ssh/ssh_host_* && rm -rf /var/lib/apt/lists/*
COPY requirements.lock ./
RUN --mount=type=bind,source=wheels,target=/wheels \
    if ls /wheels/*.whl >/dev/null 2>&1; then set -- --no-index --find-links=/wheels; else set -- --retries 5 --timeout 120; fi && \
    python -m pip install --no-cache-dir --only-binary=:all: --require-hashes --no-deps "$@" -r requirements.lock && \
    python -m pip check

FROM dependencies AS backend
USER root
WORKDIR /app
LABEL org.opencontainers.image.title="FlagSafe Toxicity backend" org.opencontainers.image.version="v1.1.3"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false GENARRM_MODEL_ROOT=/share/project/shared/models/flagsafe/toxity \
    GENARRM_DEVICE=cuda:0 GENARRM_DETOXIFY_DEVICE=cpu
COPY flagsafe.conf /etc/ssh/sshd_config.d/flagsafe.conf
COPY frpc /usr/local/bin/frpc
COPY start_backend.sh start_backend_core.sh requirements.txt ./
RUN echo 'a89129b922f91f1327853a46da65136c52ad421c85315299d333ec06da3f3bbb  /usr/local/bin/frpc' | sha256sum -c - \
    && chmod 0755 /usr/local/bin/frpc /app/start_backend*.sh && test -x /usr/sbin/sshd
COPY resources/ ./resources/
COPY reward_model_two_dev/ ./reward_model_two_dev/
COPY server.py ./
RUN python -B -c "import server, torch; assert torch.__version__.split('+')[0] == '2.2.2'"
EXPOSE 22 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=3)" || exit 1
CMD ["/app/start_backend.sh"]
