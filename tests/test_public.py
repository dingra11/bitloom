import unittest
import importlib.metadata
import bitloom_cli


class PublicPackage(unittest.TestCase):
    def test_installation(self):
        self.assertEqual(bitloom_cli.sfcodec.STAGES, (3, 4, 8))
        self.assertTrue(callable(bitloom_cli.demo))
        self.assertTrue(importlib.metadata.version("bitloom-cli"))
