# Multi-stage reproducibility container for p256-rho-kangaroo
#
# Default toolchain: NVIDIA CUDA 13.0 (Blackwell sm_120 + Ada sm_89 + Ampere sm_86).
# Portable container binaries: P256_ENABLE_BMI2_ADX=ON (x86-64 BMI2+ADX CPU baseline), P256_ENABLE_MARCH_NATIVE=OFF.
#
# For CUDA 12.8 / 12.9 hosts, override BASE_IMAGE and RUNTIME_IMAGE at build time:
#   docker build \
#     --build-arg BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 \
#     --build-arg RUNTIME_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04 \
#     -t p256-rho-kangaroo:cuda12.8 .
#
# To keep full nvcc/cuobjdump/cmake tooling inside the image (for custom rebuilds):
#   docker build --target devel -t p256-rho-kangaroo:devel .

ARG BASE_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG RUNTIME_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu24.04
ARG CUDA_ARCHS="86;89;120"

# ============================================================================
# Stage 1: Multi-architecture C++20 / CUDA builder (`devel` target)
# ============================================================================
FROM ${BASE_IMAGE} AS devel

ARG CUDA_ARCHS
ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_ARCHS=${CUDA_ARCHS}

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        git \
        python3 \
        ca-certificates \
        bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY . /workspace

# 1. Configure and build all 6 CMake CUDA/C++20 targets (test_p256, bench_p256,
#    p256_cpu_bench, test_p256_cpu_baseline, p256_kangaroo_solver, test_p256_kangaroo_cpu).
RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DP256_ENABLE_BMI2_ADX=ON \
        -DP256_ENABLE_MARCH_NATIVE=OFF \
        -DP256_BUILD_TESTS=ON \
    && cmake --build build -j "$(nproc)"

# 2. CPU-only build-time integrity, algebraic Pratt proofs, Kangaroo key checks, table consistency & bit-exactness
RUN python3 -B scripts/hash_results.py --verify && \
    python3 -B scripts/verify_p256_algebra.py && \
    python3 -B scripts/verify_kangaroo_keys.py && \
    python3 -B scripts/verify_paper_tables.py && \
    test -x ./build/p256_kangaroo_solver && \
    ./build/test_p256 --cpu-only && \
    ./build/p256_cpu_bench --verify-only && \
    ./build/test_p256_cpu_baseline && \
    ./build/test_p256_kangaroo_cpu --trials-32 10 --trials-40 1

CMD ["bash", "scripts/quick_repro.sh"]

# ============================================================================
# Stage 2: Lean verified runtime image (default final stage)
# ============================================================================
FROM ${RUNTIME_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        ca-certificates \
        bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copy compiled binaries, source tree, tests, datasets, and reproduction scripts
COPY --from=devel /workspace/build /workspace/build
COPY --from=devel /workspace/src /workspace/src
COPY --from=devel /workspace/tests /workspace/tests
COPY --from=devel /workspace/CMakeLists.txt /workspace/CMakeLists.txt
COPY --from=devel /workspace/results /workspace/results
COPY --from=devel /workspace/scripts /workspace/scripts
COPY --from=devel /workspace/ARTIFACT.md /workspace/README.md /workspace/LICENSE /workspace/

LABEL org.opencontainers.image.title="p256-rho-kangaroo" \
      org.opencontainers.image.description="NIST P-256 (secp256r1) Radix-2^96 Block Montgomery, L2-Resident Multi-Warp Coop Pollard Rho & Z/2 Kangaroo on NVIDIA Blackwell" \
      org.opencontainers.image.licenses="MIT"

# Default entrypoint runs the < 10 min quick-reproduction suite
CMD ["bash", "scripts/quick_repro.sh", "--skip-build"]
