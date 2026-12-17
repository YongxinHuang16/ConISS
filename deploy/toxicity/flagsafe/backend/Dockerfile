FROM toxicity-backend:prefill-rc1
LABEL org.opencontainers.image.version="v1.0.4"
RUN echo "972b9b574b119cc208cdb5834d20dcdae1d93716dc35007d81cb83ced91d019c  /app/server.py" | sha256sum -c -
COPY server.py /app/server.py
