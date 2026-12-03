import os
import sys
import platform
from pathlib import Path
from enum import Enum
from importlib.metadata import distributions, version, PackageNotFoundError

# region Aux Class -------------------------------------------------------------

class Environment(Enum):
    """Supported execution environments."""

    LOCAL = "local"
    KAGGLE = "kaggle"
    COLAB = "colab"

# endregion Aux Class ----------------------------------------------------------

# region CONSTANTS -------------------------------------------------------------

# endregion CONSTANTS ----------------------------------------------------------

# region Aux Functions ---------------------------------------------------------

# region Aux Functions ---------------------------------------------------------

# region Environment Functions -------------------------------------------------

def get_environment() -> Environment:
    """
    Detect the current execution environment.

    Returns
    -------
    Environment
        Detected execution environment.
    """

    if (
        os.getenv("KAGGLE_KERNEL_RUN_TYPE")
        or os.getenv("KAGGLE_URL_BASE")
        or os.path.exists("/kaggle/working")
    ):
        return Environment.KAGGLE

    if (
        "google.colab" in sys.modules
        or os.getenv("COLAB_RELEASE_TAG")
    ):
        return Environment.COLAB

    return Environment.LOCAL

def get_environment_info(
    include_dependencies: bool = False,
) -> dict:
    """
    Retrieve information about the current execution environment.

    Parameters
    ----------
    include_dependencies : bool, default=False
        Whether to include installed Python packages and their versions.

    Returns
    -------
    dict
        Dictionary containing execution environment information.
    """

    try:
        pip_version = version("pip")
    except PackageNotFoundError:
        pip_version = None

    info = {
        "operating_system": platform.system(),
        "os_version": platform.release(),
        "architecture": platform.machine(),
        "environment": get_environment().value,
        "python_version": platform.python_version(),
        "pip_version": pip_version,
        "working_directory": os.getcwd(),
    }

    if include_dependencies:

        info["dependencies"] = {
            dist.metadata["Name"]: dist.version
            for dist in distributions()
            if dist.metadata["Name"]
        }

    return info

def get_required_env_var(name: str) -> str:
    """
    Retrieve a required environment variable.

    Parameters
    ----------
    name : str
        Name of the environment variable.

    Returns
    -------
    str
        Value of the environment variable.

    Raises
    ------
    ValueError
        If the environment variable is not defined or contains
        an empty value.

    Notes
    -----
    Environment variables must be available in the execution
    environment before calling this function. For environment-specific
    configuration, `python-dotenv` can optionally be installed
    (`pip install python-dotenv`) to load variables from a `.env` file
    using `load_dotenv()` from the `dotenv` module.
    """
    value = os.getenv(name)

    if not value:
        raise ValueError(
            f"Environment variable '{name}' is not defined "
            "or contains an empty value."
        )

    return value


def validate_required_env_vars(
    required_vars: list[str],
    dotenv_path: Path,
) -> None:
    """
    Validate that all required environment variables are defined
    and have a non-empty value.

    Environment variables are checked first in os.environ and then
    in the .env file.

    Parameters
    ----------
    required_vars : list[str]
        List of required environment variable names.
    dotenv_path : Path
        Path to the .env file.

    Raises
    ------
    FileNotFoundError
        If the .env file does not exist.
    EnvironmentError
        If one or more required variables are missing or empty.
    """

    from dotenv import dotenv_values

    if not dotenv_path.is_file():
        raise FileNotFoundError(
            f"Environment file not found: '{dotenv_path}'"
        )

    config = dotenv_values(dotenv_path)

    missing_vars = [
        var
        for var in required_vars
        if not os.environ.get(var) and not config.get(var)
    ]

    if missing_vars:
        raise EnvironmentError(
            "Missing required environment variables: "
            f"{', '.join(missing_vars)}"
        )

# endregion Environment Functions ----------------------------------------------
