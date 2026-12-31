"""Selection tests need no GPU or downloaded weights."""

import argparse
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from inference_engine.devices import device_name, resolve_device, synchronize


class DeviceTests(unittest.TestCase):
    def test_cli_names(self):
        for name in ("cuda", "cuda:2", "auto", "cpu", "mps"):
            self.assertEqual(device_name(name), name)
        for name in ("cuda:-1", "cuda:", "mps:1", "cuda:0,1", "gpu"):
            with self.assertRaises(argparse.ArgumentTypeError):
                device_name(name)

    @unittest.skipUnless(find_spec("aiohttp"), "needs server extra")
    def test_server_defaults_and_override(self):
        from inference_engine.server import arguments

        self.assertEqual(arguments([]).attention, "torch")
        self.assertEqual(arguments(["--device", "cuda:1"]).attention, "sdpa")
        self.assertEqual(arguments(["--device", "cuda", "--attention", "torch"]).attention, "torch")
        self.assertEqual(arguments(["--attention", "sdpa"]).attention, "sdpa")

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_visible_ordinals(self):
        with (patch("torch.cuda.is_available", return_value=True),
              patch("torch.cuda.device_count", return_value=2),
              patch("torch.cuda.current_device", return_value=1),
              patch("torch.cuda.synchronize") as wait):
            self.assertEqual(str(resolve_device("auto")), "cuda:1")
            self.assertEqual(str(resolve_device("cuda")), "cuda:1")
            device = resolve_device("cuda:0")
            self.assertEqual(device.index, 0)
            synchronize(device)
            wait.assert_called_once_with(device)
            with self.assertRaisesRegex(ValueError, "visible devices"):
                resolve_device("cuda:2")

    @unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "needs pytorch extra")
    def test_unavailable_cuda_fails_before_download(self):
        from inference_engine.torch_runner import TorchRunner

        with (patch("torch.cuda.is_available", return_value=False),
              patch("inference_engine.torch_runner.AutoTokenizer.from_pretrained") as load):
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                TorchRunner.load("unused", device="cuda:0")
            load.assert_not_called()

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_only_auto_falls_back(self):
        with (patch("torch.cuda.is_available", return_value=False),
              patch("torch.backends.mps.is_available", return_value=False) as mps):
            self.assertEqual(resolve_device("auto").type, "cpu")
            for name in ("cuda", "cuda:0", "mps"):
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    resolve_device(name)
            mps.return_value = True
            self.assertEqual(resolve_device("auto").type, "mps")
