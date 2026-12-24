from importlib.metadata import PackageNotFoundError, version as _version

try:
    PACKAGE_VERSION = _version("verifyEX")
except PackageNotFoundError:
    PACKAGE_VERSION = "0+unknown"
