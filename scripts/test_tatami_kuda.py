"""CPU wiring and optional live CUDA checks for the Comfy-Tatami adapter."""
import ctypes as ct
import math
import threading
from concurrent.futures import ThreadPoolExecutor
import sys
import unittest
from unittest.mock import Mock, patch

import tatami_pbr as tatami

try:
    import torch
except ImportError:
    torch = None
else:
    import comfyui_eos_kuda as node


class TatamiPromptTest(unittest.TestCase):
    def test_kuda_wraps_each_lora_and_checks_its_own_sampler(self):
        maps = list(tatami.MAP_SPECS)
        stock, stock_saves = tatami.build_tatami_prompt("tile.png", "pbr", maps)
        graph, saves = tatami.build_tatami_prompt("tile.png", "pbr", maps, kuda=True)
        self.assertEqual(list(saves.values()), maps)
        self.assertEqual(list(stock_saves.values()), maps)
        self.assertFalse(any(n["class_type"].startswith("Eos") for n in stock.values()))
        self.assertEqual(len(graph), len(stock) + 2 * len(maps))
        for save, name in saves.items():
            def upstream(current, key, expected):
                link, index = graph[current]["inputs"][key]
                self.assertEqual(index, 0)
                self.assertEqual(graph[link]["class_type"], expected)
                return link

            spec = tatami.MAP_SPECS[name]
            if spec["postprocess"]:
                post = upstream(save, "images", "MarigoldV2PostProcess")
                decode = upstream(post, "image", "VAEDecode")
            else:
                decode = upstream(save, "images", "VAEDecode")
            check = upstream(decode, "samples", "EosKudaTatamiCheck")
            sampler = upstream(check, "samples", "SamplerCustomAdvanced")
            guider = upstream(sampler, "guider", "BasicGuider")
            patch = upstream(guider, "model", "EosKudaTatami")
            self.assertEqual(graph[check]["inputs"]["calls"], [patch, 1])
            lora = upstream(patch, "model", "LoraLoaderModelOnly")
            self.assertEqual(graph[lora]["inputs"]["lora_name"], spec["lora"])

    def test_subset_without_tiling(self):
        graph, saves = tatami.build_tatami_prompt("tile.png", "pbr", ["height"], False, False, kuda=True)
        self.assertEqual(list(saves.values()), ["height"])
        self.assertFalse(any(n["class_type"].startswith("Seamless") for n in graph.values()))
        self.assertEqual(sum(n["class_type"] == "EosKudaTatamiCheck" for n in graph.values()), 1)


@unittest.skipIf(torch is None, "requires ComfyUI's PyTorch environment")
class TatamiNodeTest(unittest.TestCase):
    def test_scoped_patch_and_fallback(self):
        class QwenImageTransformerBlock:
            pass

        model = Mock()
        clone = model.clone.return_value
        original = Mock(return_value="original")
        diffusion = Mock(transformer_blocks=[QwenImageTransformerBlock()])
        clone.get_model_object.side_effect = lambda key: diffusion if key == "diffusion_model" else original
        patch = node.EosKudaTatami()
        self.assertTrue(math.isnan(patch.IS_CHANGED(model)))
        out, calls = patch.patch(model)
        self.assertIs(out, clone)
        model.add_object_patch.assert_not_called()
        wrappers = {path: fn for (path, fn), _ in clone.add_object_patch.call_args_list}
        prefix = "diffusion_model.transformer_blocks.0."
        self.assertEqual(set(wrappers), {prefix + "_modulate", prefix + "_apply_gate"})
        x, p = torch.ones((1, 2, 3)), torch.ones((1, 9))
        with torch.inference_mode():
            self.assertEqual(wrappers[prefix + "_modulate"](x, p), "original")
            self.assertEqual(wrappers[prefix + "_apply_gate"](x, x, (x, x), 1), "original")
        self.assertFalse(any(calls.values()))
        self.assertIsNot(calls, patch.patch(model)[1])
        diffusion.transformer_blocks = [object()]
        with self.assertRaises(TypeError):
            patch.patch(model)

    def test_requires_both_kernels(self):
        samples = object()
        for modulation, gate in ((0, 0), (1, 0), (0, 1)):
            with self.assertRaises(RuntimeError):
                node.EosKudaTatamiCheck().check(samples, {"modulate": modulation, "gate": gate})
        checked = node.EosKudaTatamiCheck().check(samples, {"modulate": 4, "gate": 2})
        self.assertEqual(checked["ui"], {"modulate": [4], "gate": [2]})
        self.assertIs(checked["result"][0], samples)

    def test_arguments_are_reused_only_on_the_submitting_thread(self):
        barrier = threading.Barrier(2)

        def check(value):
            args, ptrs = node._state.args, node._state.ptrs
            self.assertIs(args, node._state.args)
            self.assertIs(ptrs, node._state.ptrs)
            args.x, args.p, args.residual, args.out = value, value + 1, value + 2, value + 3
            args.width, args.stride = 257, 1542
            barrier.wait(timeout=5)
            return [ctype.from_address(ptr).value for ctype, ptr in
                    zip([ct.c_uint64] * 4 + [ct.c_uint32] * 2, ptrs, strict=True)]

        values = [2**40, 2**44]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for value, result in zip(values, pool.map(check, values), strict=True):
                self.assertEqual(result, [value, value + 1, value + 2, value + 3, 257, 1542])

    def test_gate_layout(self):
        fallback = Mock(return_value="fallback")
        gate = node._gate(fallback, {"gate": 0})
        x = torch.ones(2, 7, 5)
        with torch.inference_mode():
            for p in (torch.ones(2, 5), torch.ones(2, 2, 5), torch.ones(2, 1, 10)[:, :, ::2]):
                self.assertEqual(gate(x, x, p), "fallback")
        self.assertEqual(fallback.call_count, 3)

    def test_first_launch_on_a_fresh_worker(self):
        if (sys.platform != "linux" or torch.version.cuda is None or not torch.cuda.is_available()
                or torch.cuda.get_device_capability()[0] < 8):
            self.skipTest("requires a Linux CUDA SM80+ device")
        x, y = torch.randn(2, 2, 7, 256, device="cuda", dtype=torch.bfloat16)
        p = torch.randn(2, 1536, device="cuda", dtype=x.dtype).chunk(2, dim=-1)[1]
        torch.cuda.synchronize()

        def submit():
            with torch.inference_mode():
                calls = {"modulate": 0, "gate": 0}
                a, gate = node._modulate(self.fail, calls)(x, p)
                z = node._gate(self.fail, calls)(x, y, gate)
                shift, scale, g = p.chunk(3, dim=-1)
                self.assertTrue(torch.equal(a, torch.addcmul(shift[:, None], x, 1 + scale[:, None])))
                self.assertTrue(torch.equal(z, torch.addcmul(y, g[:, None], x)))
                self.assertEqual(calls, {"modulate": 1, "gate": 1})

        for query in (node._raw_stream, None):
            with patch.object(node, "_raw_stream", query), ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(submit).result()

    def test_matches_qwen_on_non_default_stream(self):
        if (sys.platform != "linux" or torch.version.cuda is None or not torch.cuda.is_available()
                or torch.cuda.get_device_capability()[0] < 8):
            self.skipTest("requires a Linux CUDA SM80+ device")
        rng = torch.Generator(device="cuda").manual_seed(544)
        calls = {"modulate": 0, "gate": 0}
        modulate = node._modulate(self.fail, calls)
        apply_gate = node._gate(self.fail, calls)
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for b, n, d in ((1, 1, 1), (2, 41, 3072), (3, 13, 257), (1, 1024, 3072)):
                    with self.subTest(dtype=dtype, shape=(b, n, d)):
                        x, y = torch.randn(2, b, n, d, device="cuda", dtype=dtype, generator=rng)
                        p = torch.randn(b, d * 6, device="cuda", dtype=dtype, generator=rng).chunk(2, dim=-1)[1]
                        a, g = modulate(x, p)
                        z = apply_gate(x, y, g)
                        shift, scale, gate = p.chunk(3, dim=-1)
                        self.assertTrue(torch.equal(g, gate[:, None]))
                        self.assertTrue(torch.equal(a, torch.addcmul(shift[:, None], x, 1 + scale[:, None])))
                        self.assertTrue(torch.equal(z, torch.addcmul(y, gate[:, None], x)))
            self.assertEqual(calls, {"modulate": 12, "gate": 12})
            self.assertFalse(node._eligible(x.transpose(1, 2), p))
            self.assertFalse(node._eligible(torch._neg_view(x), p))
            self.assertFalse(node._eligible(g, p, gate=True))
            self.assertFalse(node._eligible(x, g[:, :, ::2], gate=True))

            # Capture and replay on a second stream after warming the module.
            other = torch.cuda.Stream()
            other.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(other):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=other):
                    a, g = modulate(x, p)
                    z = apply_gate(x, y, g)
                x.fill_(0.75)
                graph.replay()
                self.assertTrue(torch.equal(a, torch.addcmul(shift[:, None], x, 1 + scale[:, None])))
                self.assertTrue(torch.equal(z, torch.addcmul(y, gate[:, None], x)))


if __name__ == "__main__":
    unittest.main()
