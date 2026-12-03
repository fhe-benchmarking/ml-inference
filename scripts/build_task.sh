#!/usr/bin/env bash

# Copyright (c) 2025 HomomorphicEncryption.org
# All rights reserved.
#
# This software is licensed under the terms of the Apache v2 License.
# See the LICENSE.md file for details.
#
# Modified 2026 for the Poulpy submission: a cargo build of the stage binaries.

# ------------------------------------------------------------
# Usage: ./scripts/build_task.sh <TASK_DIR>
# Builds the Rust crate in <TASK_DIR> and copies its stage
# binaries to <TASK_DIR>/build, where the harness looks for them.
# ------------------------------------------------------------
set -euo pipefail

TASK_DIR="$( cd -- "$1" &> /dev/null && pwd )"
BUILD="$TASK_DIR/build"
STAGES=(client_key_generation server_preprocess_model client_preprocess_input client_encode_encrypt_input
        server_encrypted_compute client_decrypt_decode client_postprocess)

if ! command -v cargo > /dev/null 2>&1; then
    echo "[build_task] ERROR: cargo not found. Install Rust with rustup, https://rustup.rs." >&2
    exit 1
fi

# rustup reads the toolchain of rust-toolchain.toml from the working directory.
cd "$TASK_DIR"
echo "[build_task] Building the Poulpy submission..."
cargo build --release --locked --bins

mkdir -p "$BUILD"
for stage in "${STAGES[@]}"; do
    # The harness skips a stage whose binary is missing, without an error.
    if [[ ! -x "target/release/$stage" ]]; then
        echo "[build_task] ERROR: stage binary target/release/$stage was not built." >&2
        exit 1
    fi
    # -f: a stage that is still running keeps its old file.
    cp -f "target/release/$stage" "$BUILD/$stage"
done
# Not a stage: prints the parameters and validates their security.
cp -f target/release/parameters "$BUILD/parameters"

echo "[build_task] Build complete."
