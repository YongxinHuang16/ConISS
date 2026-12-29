ARG BASE_IMAGE=nginx:1.28.2-alpine@sha256:5b4900b042ccfa8b0a73df622c3a60f2322faeb2be800cbee5aa7b44d241649e
FROM ${BASE_IMAGE}
LABEL org.opencontainers.image.version="v1.1.4"
COPY frpc /usr/local/bin/frpc
COPY start_frontend.sh /usr/local/bin/start_frontend.sh
RUN echo 'a89129b922f91f1327853a46da65136c52ad421c85315299d333ec06da3f3bbb  /usr/local/bin/frpc' | sha256sum -c - \
    && chmod 0755 /usr/local/bin/frpc /usr/local/bin/start_frontend.sh
COPY site/ /usr/share/nginx/html/
COPY nginx.conf /etc/nginx/conf.d/default.conf
RUN nginx -t
EXPOSE 8083
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD wget -q -O /dev/null http://127.0.0.1:8083/healthz || exit 1
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/local/bin/start_frontend.sh"]
