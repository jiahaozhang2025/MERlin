"""Check startup in a clean interpreter, independent of test import order."""
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


class TaskImportsTest(unittest.TestCase):
    def test_filter_only_loads_torch_on_demand(self):
        program = textwrap.dedent("""
            import sys

            class MissingTorch:
                attempts = 0

                def find_spec(self, fullname, path, target=None):
                    if fullname == 'torch':
                        self.attempts += 1
                        raise ImportError("Simulated missing PyTorch")

            missing = MissingTorch()
            sys.meta_path.insert(0, missing)
            from merlin.merlin import build_parser
            from merlin.analysis.filterbarcodes import AdaptiveFilterBarcodes
            from merlin.util import decoding

            assert missing.attempts == 0
            assert 'merlin.analysis.depth' not in sys.modules
            assert 'merlin.util.snakewriter' not in sys.modules
            assert decoding.TORCH_AVAILABLE is False
            assert decoding.torch is None
            assert missing.attempts == 1
        """)
        subprocess.run([sys.executable, '-c', program],
                       cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == '__main__':
    unittest.main()
