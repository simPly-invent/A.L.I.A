import io
import sys
import unittest
from unittest.mock import patch, MagicMock

import example_subprocess

class TestExampleSubprocess(unittest.TestCase):
    @patch('subprocess.run')
    def test_main_prints_output(self, mock_run):
        # Mock the result of subprocess.run
        mock_result = MagicMock()
        mock_result.stdout = 'salut-vscode\n'
        mock_run.return_value = mock_result

        # Capture stdout
        captured_output = io.StringIO()
        sys_stdout = sys.stdout
        sys.stdout = captured_output
        try:
            example_subprocess.main()
        finally:
            sys.stdout = sys_stdout

        # Verify printed output (strip to remove newline)
        self.assertEqual(captured_output.getvalue().strip(), 'salut-vscode')

if __name__ == '__main__':
    unittest.main()
