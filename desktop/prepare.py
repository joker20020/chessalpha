"""Generate bridge resources using the pinned Serpens template and its origin settings."""

from importlib.resources import files
from pathlib import Path

from serpens.scaffold import _copy_template

_copy_template(files("serpens").joinpath("templates/desktop/sdk"), Path("src-serpens/sdk"))
