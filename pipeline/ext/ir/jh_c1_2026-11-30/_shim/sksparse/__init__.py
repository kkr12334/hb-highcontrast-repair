"""Local stand-in for scikit-sparse (not installed on this machine). Geometry and assembly in sa_core import it at
module level but do not call it; any call raises, so no result can silently depend on this shim."""
