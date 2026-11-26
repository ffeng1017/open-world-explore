"""Exploration policies for autonomous interaction-data collection.

See :mod:`openworld.exploration.base` for the interface. Importing this
package registers the built-in explorers (``random``, ``replay``).
"""

from openworld.exploration.base import (
    Explorer,
    get_explorer_class,
    make_explorer,
    register_explorer,
    registered_explorers,
)
from openworld.exploration import explorers as _builtin  # noqa: F401  (registers built-ins)

__all__ = ["Explorer", "get_explorer_class", "make_explorer", "register_explorer", "registered_explorers"]
