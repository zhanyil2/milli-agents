"""milli-agents: multi-agent trading systems whose models learn by reinforcement learning in rounds."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("milli-agents")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0.0.0+unknown"
