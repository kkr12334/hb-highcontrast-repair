"""Windows stand-in for the Unix 'resource' module (not available here). Any use raises."""
RLIMIT_AS = 9
def _no(*a, **k):
    raise NotImplementedError('resource shim: not available on Windows')
getrlimit = setrlimit = getrusage = _no
RUSAGE_SELF = 0
