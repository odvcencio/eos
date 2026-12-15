import unittest

import torch

from train_neutts_air_lora import supervised_loss


class SpeechLossTest(unittest.TestCase):
    def test_chunked_training_and_evaluation(self):
        torch.manual_seed(42)
        head = torch.nn.Linear(7, 53, bias=False).requires_grad_(False)
        x = torch.randn(15, 7)
        targets = torch.randint(0, 53, (11,))
        # A shared trainable parameter before the supervised suffix models
        # the gradient path through the decoder, including prompt positions.
        weight = torch.randn(7, 7, requires_grad=True)

        def decode():
            return (x @ weight).cumsum(0)[4:]

        expected = torch.nn.functional.cross_entropy(head(decode()), targets)
        expected.backward()
        reference = weight.grad.clone()
        for chunk in (0, 1, 4, 11, 32):
            with self.subTest(chunk=chunk):
                weight.grad = None
                sizes = []
                hook = head.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0])))
                try:
                    actual = supervised_loss(head, decode(), targets, chunk, backward=True)
                    with torch.inference_mode():
                        validation = supervised_loss(head, decode(), targets, chunk)
                finally:
                    hook.remove()
                self.assertLessEqual(max(sizes), chunk or len(targets))
                torch.testing.assert_close(actual, expected.detach())
                torch.testing.assert_close(validation, expected.detach())
                torch.testing.assert_close(weight.grad, reference)


if __name__ == "__main__":
    unittest.main()
