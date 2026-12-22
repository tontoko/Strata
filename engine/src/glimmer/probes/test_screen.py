"""CPU-only tests. No service, model or driver access."""
import unittest
from unittest.mock import patch
import clean_bench as bench


class Gate(unittest.TestCase):
    def test_screen(self):
        row = dict(tf_sha="a", gen_ids=[1]*128, pp_tok_s=200, decode_tok_s=42)
        faster = dict(row, pp_tok_s=240)
        self.assertTrue(bench.screen("A4", [row]*3, [faster]*3)["candidate"])
        self.assertFalse(bench.screen("C", [row]*3, [faster]*3)["candidate"])
        self.assertFalse(bench.screen("A4", [row], [faster])["candidate"])
        for mismatch in (dict(faster, tf_sha="b"), dict(faster, gen_ids=[2]*128)):
            self.assertFalse(bench.screen("A4", [row]*3, [faster, mismatch, faster])["parity"])
        with self.assertRaises(RuntimeError):
            bench.screen("A4", [row], [])

    def test_vision(self):
        row = dict(wall=60, embedding_sha="a")
        fast = dict(wall=15, embedding_sha="b")
        self.assertFalse(bench.screen("D", [row]*3, [fast]*3)["candidate"])

    def test_busy(self):
        for rx, rx_used, halo_used, state in [(True, 500, 0, "inactive"), (False, 0, 2048, "inactive"),
                                              (False, 0, 0, "active")]:
            def memory(card, key):
                if key == "vram_total":
                    return (16000 if card == 1 else 2048) * bench.MIB
                return (rx_used if card == 1 else halo_used) * bench.MIB
            with patch.object(bench, "memory", memory), patch.object(bench.subprocess, "run"), \
                    patch.object(bench.subprocess, "check_output", return_value=state):
                with self.assertRaises(RuntimeError):
                    bench.idle(rx)
