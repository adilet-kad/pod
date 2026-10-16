FROM nvcr.io/nvidia/vllm:26.01-py3
COPY pyproject.toml README.md /opt/pod/
COPY pod /opt/pod/pod
COPY docker/install.sh /opt/pod/docker/install.sh
RUN bash /opt/pod/docker/install.sh /opt/pod
WORKDIR /workspace/pod
