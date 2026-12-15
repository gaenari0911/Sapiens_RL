"""MuJoCo viewer for a 2x2-experiment checkpoint (e.g. C/plus_850.pt = C+300).

Same driver and gate as evaluate.py (eval90.Driver + the arm's yaw range), shown in the
official CourseViewer.  Usage:  python view_arm.py C 300 [--spawn-noise 0.05] [--seed N]
"""
import argparse
import sys
from pathlib import Path

import torch

from common import ROOT, enable
import eval90
import view_integrated_lap as viewer_module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["A", "B", "C", "D", "base"],
                        help="A-D: 2x2 arm (step 100-400); base: training/plus_<step>.pt (step 450-600)")
    parser.add_argument("step", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026121353)
    parser.add_argument("--spawn-noise", type=float, default=0.05)
    args = parser.parse_args()

    if args.arm == "base":
        checkpoint = ROOT.parent / "training" / f"plus_{args.step}.pt"
    else:
        checkpoint = ROOT / args.arm / f"plus_{550 + args.step}.pt"
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)["infos"]["factorial"]
        assert cfg["arm"] == args.arm

        previous = eval90.setup_switch

        def install(e):
            gate = previous(e)
            enable(e.hurdle_switch, e.last_command.new_tensor(cfg["command_range"]))
            return gate

        eval90.setup_switch = install
    assert checkpoint.exists(), checkpoint
    viewer_module.Driver = eval90.Driver  # same driver the evaluation used

    sys.argv = [sys.argv[0], "--checkpoint", str(checkpoint), "--device", args.device,
                "--seed", str(args.seed), "--spawn-noise", str(args.spawn_noise)]
    viewer_module.main()


if __name__ == "__main__":
    main()
