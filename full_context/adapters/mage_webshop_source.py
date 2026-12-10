"""Locate the immutable reference snippet published by the MAGE authors."""

import hashlib
import os
from pathlib import Path


COMMENT_ID = 7511917985
COMMENT_URL = f"https://github.com/Komorebi660/MAGE/issues/1#issuecomment-{COMMENT_ID}"
COMMENT_SHA256 = "15fe22a3991908182fb1b3cd7937fcf39448cbaa24a5422c567fc6ee140d610a"


def verify_reference(raw):
    if hashlib.sha256(raw).hexdigest() != COMMENT_SHA256:
        raise ValueError(f"WebShop reference snippet differs from {COMMENT_URL}")


def reference_file():
    path = Path(
        os.getenv("MAGE_WEBSHOP_SNIPPET", "/study/assets/mage-webshop-reference.py")
    )
    verify_reference(path.read_bytes())
    return path
