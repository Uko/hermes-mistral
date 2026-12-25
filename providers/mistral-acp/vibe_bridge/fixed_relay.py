"""Single-destination Unix-to-TCP relay; experimental, not an HTTP proxy."""
import asyncio
import os
from pathlib import Path
import stat


class FixedRelay:
    def __init__(self, path, host, port):
        self.path = Path(path)
        self._target = (host, port)
        self._server = None
        self._tasks = set()
        self._inode = None

    async def start(self):
        parent = self.path.parent.stat()
        if parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode) & 0o077:
            raise PermissionError('socket directory must be private and owned by this user')
        if len(os.fsencode(self.path)) > 107:
            raise ValueError(f'Unix socket path too long ({len(os.fsencode(self.path))} bytes): {self.path}')
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(self.path)
        self._server = await asyncio.start_unix_server(self._connect, path=str(self.path))
        os.chmod(self.path, 0o600)
        self._inode = self.path.lstat().st_ino

    async def _open_remote(self):
        return await asyncio.open_connection(*self._target)

    async def _connect(self, local_reader, local_writer):
        task = asyncio.current_task()
        self._tasks.add(task)
        remote_writer = None
        try:
            remote_reader, remote_writer = await self._open_remote()
            async def pump(reader, writer):
                while data := await reader.read(65536):
                    writer.write(data)
                    await writer.drain()
                if writer.can_write_eof():
                    writer.write_eof()
            await asyncio.gather(pump(local_reader, remote_writer), pump(remote_reader, local_writer))
        except (ConnectionError, OSError):
            pass
        finally:
            for writer in (remote_writer, local_writer):
                if writer:
                    writer.close()
            self._tasks.discard(task)

    async def close(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            if self.path.lstat().st_ino == self._inode:
                self.path.unlink()
        except FileNotFoundError:
            pass


class LocalRelay(FixedRelay):
    """Loopback-only TCP listener pinned to a single Unix socket."""
    def __init__(self, path, *, port):
        super().__init__(path, '', 0)
        self.port = port

    async def start(self):
        self._server = await asyncio.start_server(self._connect, '127.0.0.1', self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    async def _open_remote(self):
        return await asyncio.open_unix_connection(str(self.path))
