ARG BASE_IMAGE=toxicity-backend:v1.0.2
FROM ${BASE_IMAGE}
COPY base-files.sha256 /tmp/toxicity-base-files.sha256
RUN cd /app && sha256sum -c /tmp/toxicity-base-files.sha256
COPY server.py /app/server.py
COPY reward_model_two_dev/ /app/reward_model_two_dev/
