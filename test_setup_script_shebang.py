# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "deploy" / "compose" / "setup_nsc_with_offline_inference.py"


def test_setup_script_starts_with_shebang():
    content = SCRIPT.read_bytes()
    assert content.startswith(b"#!/usr/bin/env python3\n")
    lines = content.splitlines()
    assert lines[1] == b"# /// script"
