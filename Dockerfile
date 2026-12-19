FROM rust:1.83-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip curl ca-certificates && \
    pip3 install --no-cache-dir --break-system-packages numpy scipy mpmath && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN cargo test --release -p kmall-rs -p raytrace-cpu

CMD ["cargo", "test", "--release", "-p", "kmall-rs", "-p", "raytrace-cpu"]
