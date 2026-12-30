"""Single-use Vibe stdio entrypoint; import before claim, initialize only after."""

import json
import os
import sys


def main():
    from vibe.app_server.stdio import main as serve

    # stdio imports these lazily. Load code only, never construct a session
    # or resolve the claiming profile's settings before the stdin barrier.
    from vibe.app_server import _agent_socket, _process_services, _serving  # noqa: F401

    print("ready", flush=True)
    os.environ["MISTRAL_API_KEY"] = json.loads(sys.stdin.buffer.readline())
    serve()


if __name__ == "__main__":
    main()
