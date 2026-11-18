# syntax=docker/dockerfile:1
FROM python:3.13-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git pkg-config \
      libgsl-dev \
    && rm -rf /var/lib/apt/lists/*

# Use the same source revisions as the native Mac installation.
COPY --chmod=755 <<'BUILD' /usr/local/bin/build-swarm-package
#!/bin/sh
set -eu
git clone --quiet "$1" /tmp/package
cd /tmp/package
git checkout --quiet "$2"
shift 2
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DARGOS_FORCE_NO_QTOPENGL=ON -DARGOS_DOCUMENTATION=OFF
if [ "$#" -gt 0 ]; then
    # Buzz compiles test scripts during its build using these two tools.
    cmake --build build --parallel 2 --target "$@"
    export PATH="/tmp/package/build/buzz:$PATH"
fi
cmake --build build --parallel 2
cmake --install build
ldconfig
cd /
rm -rf /tmp/package
BUILD

RUN build-swarm-package https://github.com/ilpincy/argos3.git 1d5ca3389e1066a1ae8ab0e4c54cc3bc7f85a339
RUN build-swarm-package https://github.com/NESTLab/Buzz.git d909a9184cf9f96556c677417eb31ac96063c2bd bzzparse bzzasm
RUN build-swarm-package https://github.com/ilpincy/argos3-kheperaiv.git 9700bc1d01c7c5a4c44921fb79040b1e77a92868

WORKDIR /swarm
COPY requirements.txt .
RUN uv venv /opt/swarm-venv && uv pip install --python /opt/swarm-venv/bin/python -r requirements.txt
ENV PATH="/opt/swarm-venv/bin:${PATH}" \
    BUZZ_INCLUDE_PATH=/swarm/build

RUN useradd --create-home swarm && chown swarm:swarm /swarm
COPY --chown=swarm:swarm . .
USER swarm

RUN make build

# Buzz can report a robot VM error even when ARGoS exits successfully.
CMD ["bash", "-o", "pipefail", "-ec", "argos3 -n -z -c experiments/demo.argos 2>&1 | tee /tmp/argos.log; ! grep -Fq 'execution terminated abnormally' /tmp/argos.log"]
