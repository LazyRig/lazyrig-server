import contextlib, io, pathlib, socket, sys, tempfile, unittest
from unittest.mock import patch
from lazyrig import server, runtime_update
from lazyrig.storage_lock import DirectoryLock
class StartupConflictTest(unittest.TestCase):
    def expect_conflict(self,args,wording):
        output=io.StringIO()
        with contextlib.redirect_stderr(output),patch.object(sys,'argv',['lazyrig',*args]), self.assertRaises(SystemExit) as raised:
            server.main()
        self.assertEqual(raised.exception.code,73)
        self.assertIn(wording,output.getvalue())
        self.assertNotIn('Traceback',output.getvalue())
        self.assertNotIn('setup-',output.getvalue())

    def test_runtime_lock(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(sys,'prefix',temp), patch.object(runtime_update,'managed_environment',return_value=True):
            with runtime_update.environment_lock(exclusive=True):
                self.expect_conflict(['--no-browser'],'Another LazyRig instance or runtime update')

    def test_occupied_port(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runtime_update,'managed_environment',return_value=False), socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            sock.listen()
            self.expect_conflict(['--data-dir',temp,'--port',str(sock.getsockname()[1]),'--no-browser'],'already in use by another LazyRig instance or app')

    def test_data_directory_lock(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(runtime_update,'managed_environment',return_value=False):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                port=str(sock.getsockname()[1])
            lock=DirectoryLock(pathlib.Path(temp))
            try:
                self.expect_conflict(['--data-dir',temp,'--port',port,'--no-browser'],'Another LazyRig instance is already using this data folder')
            finally:
                lock.close()
