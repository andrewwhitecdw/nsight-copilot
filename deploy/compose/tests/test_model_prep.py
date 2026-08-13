# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "model-prep.sh"


class ModelPrepScriptTests(unittest.TestCase):
    def test_script_passes_bash_syntax_check(self):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_script_invokes_hf_download_with_expected_args(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            bin_dir = tmpdir / "bin"
            bin_dir.mkdir()
            hf_home = tmpdir / "hf_home"

            args_log = tmpdir / "hf_args.log"
            env_log = tmpdir / "hf_env.log"

            fake_hf = bin_dir / "hf"
            fake_hf.write_text(
                "#!/bin/sh\n"
                "for arg in \"$@\"; do\n"
                "  echo \"$arg\"\n"
                "done > \"$HF_TEST_ARGS_LOG\"\n"
                "echo \"HF_HOME=$HF_HOME\" > \"$HF_TEST_ENV_LOG\"\n"
            )
            fake_hf.chmod(0o755)

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["HF_HOME"] = str(hf_home)
            env["HF_TEST_ARGS_LOG"] = str(args_log)
            env["HF_TEST_ENV_LOG"] = str(env_log)

            result = subprocess.run(
                ["bash", str(SCRIPT)],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"stdout: {result.stdout}\nstderr: {result.stderr}",
            )

            self.assertTrue((hf_home / ".check_for_update_done").exists())
            self.assertTrue((tmpdir / "models").is_dir())

            args = args_log.read_text().splitlines()
            self.assertEqual(
                args,
                [
                    "download",
                    "BAAI/bge-m3",
                    "--local-dir",
                    "models/bge-m3",
                ],
            )

            env_lines = env_log.read_text().splitlines()
            self.assertIn(f"HF_HOME={hf_home}", env_lines)


if __name__ == "__main__":
    unittest.main()
