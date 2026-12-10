"""Step 0: place the SPE10 Model 2 permeability file in data/ and check its SHA-256.

The data set (Christie and Blunt, SPE Reserv. Eval. Eng. 4(4):308-317, 2001) is published by the SPE on the
comparative-solution page https://www.spe.org/web/csp/datasets/set02.htm without a stated licence, so this release
does not redistribute it. This script downloads por_perm_case2a.zip from that page (or takes a copy you downloaded
yourself), extracts spe_perm.dat and checks both files against the digests recorded for the benchmark.

Usage:
    python 00_fetch_data.py                     # download from spe.org
    python 00_fetch_data.py PATH/por_perm_case2a.zip   # use a local copy of the zip
"""
import hashlib, os, shutil, sys, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
URL = 'https://www.spe.org/web/csp/datasets/por_perm_case2a.zip'
SHA_ZIP = '12293c23688069c9600d3498c2ca62c59437daf8dbf4c61efec4a0538cb772e0'
SHA_PERM = '7e5d613bf44dabaec2ed2dd7ebe87e79515bb77ac071dad9d33823efc37c7914'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    os.makedirs(DATA, exist_ok=True)
    perm = os.path.join(DATA, 'spe_perm.dat')
    if os.path.exists(perm) and sha256(perm) == SHA_PERM:
        print('data/spe_perm.dat present, SHA-256 matches')
        return
    zpath = os.path.join(DATA, 'por_perm_case2a.zip')
    if len(sys.argv) > 1:
        shutil.copyfile(sys.argv[1], zpath)
    elif not os.path.exists(zpath):
        print('downloading', URL)
        req = urllib.request.Request(URL, headers={'User-Agent': 'python-urllib'})
        with urllib.request.urlopen(req, timeout=120) as r, open(zpath, 'wb') as f:
            shutil.copyfileobj(r, f)
    got = sha256(zpath)
    if got != SHA_ZIP:
        print(f'note: zip SHA-256 {got} differs from the recorded {SHA_ZIP}; checking the extracted file')
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if os.path.basename(n) == 'spe_perm.dat']
        if not name:
            sys.exit('spe_perm.dat not found in the zip')
        with z.open(name[0]) as src, open(perm, 'wb') as dst:
            shutil.copyfileobj(src, dst)
    got = sha256(perm)
    if got != SHA_PERM:
        sys.exit(f'spe_perm.dat SHA-256 {got} differs from the recorded {SHA_PERM}: not the file the benchmark used')
    print('data/spe_perm.dat extracted, SHA-256 matches')


if __name__ == '__main__':
    main()
