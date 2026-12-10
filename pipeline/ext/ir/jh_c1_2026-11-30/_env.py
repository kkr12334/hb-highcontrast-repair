"""Path setup for the J_H pilot (local Windows machine; shims for sksparse/resource, which are never called)."""
import os, sys
B = os.path.dirname(os.path.abspath(__file__)); E = os.path.dirname(os.path.dirname(B))
for p in (os.path.dirname(E), os.path.join(E, 'ir', 'cert'), os.path.join(E, 'ir'), os.path.join(E, 'sa'), os.path.join(B, '_shim')):
    if p not in sys.path: sys.path.insert(0, p)
