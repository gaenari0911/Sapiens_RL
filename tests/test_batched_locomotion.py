"""Compare bundled locomotion graphs on the same measured 50 Hz K1 actor inputs."""

import hashlib

import pytest
import torch

from k1_course.navigation_env import NavigationCfg, NavigationEnv
from k1_course.policy import DEFAULT_ONNX, POLICY_DIR, OnnxPolicy


@pytest.fixture(scope="module")
def walking_inputs():
  if not DEFAULT_ONNX.exists():
    pytest.skip("bundled locomotion weights required")
  env = NavigationEnv(NavigationCfg(stage="flat", num_envs=4, seed=101))
  samples = []
  original = OnnxPolicy(DEFAULT_ONNX, "cpu")

  def collect(obs):
    samples.append(obs["actor"].clone())
    return original(obs)

  env._policy = collect
  try:
    action = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0.6, 0.5, -1.], [0.4, -0.5, 1.]])
    for _ in range(13):
      env.step(action)
    return torch.cat(samples)
  finally:
    env.close()


@pytest.mark.parametrize("name", ["k1_stairs.onnx", "k1_flat.onnx"])
def test_fixed_and_dynamic_on_real_inputs(walking_inputs, name):
  path = POLICY_DIR / name
  if not path.exists():
    pytest.skip(f"{name} required")
  before = hashlib.sha256(path.read_bytes()).digest()
  fixed = OnnxPolicy(path, "cpu")
  batched = OnnxPolicy(path, "cpu", batch_locomotion=True)
  assert fixed.fixed_batch_1 and batched.batched_locomotion and not batched.fixed_batch_1
  for n in (1, 16, 64, 256):
    x = walking_inputs[-n:]
    assert x.shape == (n, 80)
    original = fixed({"actor": x})
    actual = batched({"actor": x})
    assert actual.shape == (n, 23)
    torch.testing.assert_close(actual, original, rtol=1e-5, atol=2e-5)
    print(f"{name} batch={n} max_abs_error={(actual-original).abs().max().item():.9g}")
  assert hashlib.sha256(path.read_bytes()).digest() == before
