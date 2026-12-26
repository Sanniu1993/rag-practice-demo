import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.repositories import vector_repository as repository
from app.schemas.document import DocumentChunk


PROJECT_ROOT = Path(__file__).resolve().parents[1]


