"""Moved to api/ipo_core so the browser reader and this pipeline share one copy."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "api"))
from ipo_core.sections import *  # noqa: F401,F403
from ipo_core.sections import build_document_section_hierarchy, extract_headings_from_page  # noqa: F401
