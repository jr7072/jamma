from importlib.metadata import PackageNotFoundError, version

try:
    # The version stamped into the package metadata at install time, which
    # the build backend reads from [project] version in pyproject.toml.
    __version__ = version("jamma")
except PackageNotFoundError:
    # Running from a source tree without install metadata
    __version__ = "0.0.0"
