"""Checks that only apply when private release assets are included."""
import hashlib
import json
from pathlib import Path
import unittest
import zipfile

from bitloom_cli import cli, correction, sfcodec


ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'frozen'


@unittest.skipUnless(PRIVATE.is_dir(), 'Private assets excluded')
class FrozenPackage(unittest.TestCase):
    def setUp(self):
        self.file=PRIVATE/'profile.json'
        self.profile=json.loads(self.file.read_bytes())

    def test_pinned_files(self):
        self.assertEqual(sfcodec.digest(self.file),'48ff22af57ce0e25b59773da0c58815b3e6750959298a96118852e52d63686f2')
        self.assertEqual(self.profile['base_sha256'],cli.BASE_HASH)
        for path,pin in self.profile['validation_sha256'].items():
            self.assertEqual(sfcodec.digest(ROOT/'validation'/path),pin)
        wheel=ROOT/'dist'/self.profile['wheel']
        self.assertEqual(sfcodec.digest(wheel),self.profile['wheel_sha256'])
        with zipfile.ZipFile(wheel) as z:
            for file in (ROOT/'src'/'bitloom_cli').iterdir():
                if file.suffix in ('.py','.json'):
                    self.assertEqual(z.read('bitloom_cli/'+file.name),file.read_bytes())

    def test_trained_corrections(self):
        size=628914041
        for name,entry in sfcodec.sidecars(self.profile).items():
            self.assertTrue(sfcodec.verified(PRIVATE/name,entry))
            size+=(PRIVATE/name).stat().st_size
        self.assertEqual(size,self.profile['expected_bytes'])
        self.assertLessEqual(size,640000000)
        self.assertLessEqual(size*5,2*self.profile['full_bytes'])
        self.assertEqual(len(correction.offset(PRIVATE/'offset.bin')),4)
        pairs=correction.factors(PRIVATE/'adapter.npz')
        self.assertEqual(len(pairs),56)
        for a,b in pairs.values():
            self.assertEqual(a.shape[0],6)
            self.assertTrue(a.any() and b.any())
