"""Keep the DGX 1214 SSH tunnel disabled for isolated unit tests.

Deployment machines may enable ``KOOKAI_DGX1214_ENABLED=1`` in the repo ``.env``
(which ``main._load_env_file`` imports at startup). Pinning the flag off before
any test imports ``main`` guarantees no test opens a real SSH tunnel or touches
the DGX model API; tests that exercise the DGX endpoint patch the module/tunnel
and enable it explicitly.
"""
import os

os.environ["KOOKAI_DGX1214_ENABLED"] = "0"
os.environ["KOOKAI_VELTRAQWEN4_ENABLED"] = "0"
os.environ["KOOKAI_OCC4B_ENABLED"] = "0"
