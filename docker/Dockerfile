# Build/run environment used for the experiments (CUDA 13.2, sm_120). GPU access needs the NVIDIA container toolkit (`docker run --gpus all`);
# compiling does not need a GPU. Non-root user: pass your own UID/GID.
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential cmake ripgrep \
        python3 python3-pip python3-venv && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ARG UID=1000
ARG GID=1000
RUN userdel -r ubuntu 2>/dev/null || true && \
    (groupadd -g ${GID} group || true) && \
    useradd -m -u ${UID} -g ${GID} -s /usr/bin/bash user
USER user
WORKDIR /work
CMD ["bash"]
