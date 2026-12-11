#!/usr/bin/env bash

# Copyright (c) 2025 HomomorphicEncryption.org
# All rights reserved.
#
# This software is licensed under the terms of the Apache v2 License.
# See the LICENSE.md file for details.

# ----------------------------------------------------------------------
# Build OpenFHE (CPU backend) at a fixed tag and install to
#   third_party/openfhe
# Reruns only if libopenfhe.a is missing.
#   ./scripts/get_openfhe.sh          # build once, skip if present
#   ./scripts/get_openfhe.sh --force  # wipe & rebuild even if present

set -euo pipefail

# -------- configurable -------------------------------------------------
# A tag, branch or full commit hash. The dev commit below (after v1.6.1, no release yet) adds the HYBRID_TERNARY
# secret (openfhe-development PR #1376) and the HEORG24_* security levels (PR #1382) used for 128-bit bootstrapping.
TAG="247c6913718fa9f86660151d9cdfdd6fc8007bcf"   # bump only after CI/Docker update
ROOT_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )/.." &> /dev/null && pwd )"
SRC_DIR="$ROOT_DIR/third_party/openfhe-src"          # git clone here
INSTALL_DIR="$ROOT_DIR/third_party/openfhe"          # cmake --install here
NPROC=$(nproc 2>/dev/null || sysctl -n hw.ncpu || echo 4)
# ----------------------------------------------------------------------

FORCE=0
[[ ${1:-} == "--force" ]] && FORCE=1

# 0) short-circuit if library already installed and not forcing rebuild
# Uncomment this if you want to use a system-wide OpenFHE installation
# but ensure the version is the correct one for the workload.
# if [[ -d "/usr/local/lib/OpenFHE" && $FORCE -eq 0 ]]; then
#     echo "[get_openfhe] Found OpenFHE installed at /usr/local/lib/ (use --force to rebuild)."
#     exit 0
# fi
if [[ -d "$INSTALL_DIR/lib" && $FORCE -eq 0 ]]; then
    echo "[get_openfhe] Found OpenFHE at $INSTALL_DIR (use --force to rebuild)."
    exit 0
fi

# 1) clone or update repo ------------------------------------------------
mkdir -p "$ROOT_DIR/third_party"
if [[ -d "$SRC_DIR/.git" ]]; then
    echo "[get_openfhe] Updating existing clone in $SRC_DIR"
else
    echo "[get_openfhe] Cloning OpenFHE $TAG"
    git init -q "$SRC_DIR"
    git -C "$SRC_DIR" remote add origin https://github.com/openfheorg/openfhe-development.git
fi
# fetching by name works for tags, branches and full commit hashes alike
git -C "$SRC_DIR" fetch -q --depth 1 origin "$TAG"
git -C "$SRC_DIR" checkout -q FETCH_HEAD

# 2) wipe previous install if --force -----------------------------------
if [[ $FORCE -eq 1 ]]; then
    echo "[get_openfhe] --force: removing $INSTALL_DIR"
    rm -rf "$INSTALL_DIR"
fi

# 3) configure & build ---------------------------------------------------
echo "[get_openfhe] Configuring CMake…"
cmake -S "$SRC_DIR" -B "$SRC_DIR/build" \
      -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
      -DBUILD_BENCHMARKS=OFF -DWITH_OPENMP=ON \
      -DBUILD_EXTRAS=OFF -DWITH_NTL=OFF \
      -DCMAKE_BUILD_TYPE=Release

echo "[get_openfhe] Building…"
cd "$SRC_DIR/build"
make -j"$NPROC"

echo "[get_openfhe] Installing to $INSTALL_DIR"
make install 

echo "[get_openfhe] Done."