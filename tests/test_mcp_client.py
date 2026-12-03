"""Exercise the real browser workflow against deterministic HTTP receipts."""
from pathlib import Path
import shutil
import subprocess
import unittest


class MCPClientTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node.js is required for browser workflow tests')
    def test_tool_workflows(self):
        script = Path(__file__).with_name('mcp_client_contract.cjs')
        result = subprocess.run(['node', str(script)], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PASS MCP client workflow scenarios', result.stdout)


if __name__ == '__main__':
    unittest.main()
