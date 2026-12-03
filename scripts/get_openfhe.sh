#!/usr/bin/env bash

# Copyright (c) 2025 HomomorphicEncryption.org
# All rights reserved.
#
# This software is licensed under the terms of the Apache v2 License.
# See the LICENSE.md file for details.
#
# Modified 2026 for the Poulpy submission: it does not use OpenFHE.

# The harness runs this script before every build. The Poulpy submission is a
# Rust crate that cargo builds with its dependencies in scripts/build_task.sh.
echo "[get_openfhe] The Poulpy submission does not use OpenFHE: nothing to fetch."
