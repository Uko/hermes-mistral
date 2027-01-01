class CLIError(RuntimeError):
    pass


def register():
    from .profile import register as install

    return install()
