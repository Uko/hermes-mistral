"""Container-only, single-use import barrier. No profile data before checkout."""
import json
import os
import socket
import sys

ADDRESS = '/tmp/claim.sock'


def client():
    # Import expensive modules but do not load an agent or start ACP yet.
    from vibe.acp import entrypoint
    import vibe.acp.agent
    print('ready', flush=True)
    os.environ['MISTRAL_API_KEY'] = json.loads(sys.stdin.buffer.readline())
    sys.argv = [entrypoint.__file__]
    entrypoint.main()


def attach():
    # Only the runner in this same isolated container receives these pipes.
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(ADDRESS)
        socket.send_fds(sock, [b'x'], [0, 1, 2])
        return 0 if sock.recv(1) == b'0' else 1


def receive(timeout):
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(ADDRESS)
        listener.listen(1)
        listener.settimeout(timeout)
        try:
            sock, _ = listener.accept()
        except TimeoutError:
            raise SystemExit(0)
    os.unlink(ADDRESS)
    sock.settimeout(15)
    _, fds, _, _ = socket.recv_fds(sock, 1, 3)
    if len(fds) != 3:
        raise RuntimeError('missing transport')
    for target, fd in enumerate(fds):
        os.dup2(fd, target)
        os.close(fd)
    return sock


if __name__ == '__main__':
    if sys.argv[1] == 'attach':
        raise SystemExit(attach())
    client()
