#!/usr/bin/env python3
"""A small GPU workload for trying out the monitor.

    python example_training.py --duration 60      # trains, then exits normally
    python example_training.py --fail error       # crashes halfway with a traceback
    python example_training.py --fail oom         # hits a real CUDA out-of-memory error
    python example_training.py --linger 120       # stays alive with the GPU idle after training

It prints Hugging Face-style lines such as {'loss': 0.52, 'epoch': 1.0} so the monitor has something to parse.
"""

import argparse
import math
import random
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration", type=float, default=60, help="seconds of training (default: 60)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--size", type=int, default=4096, help="matrix size; lower it if you run out of VRAM")
    parser.add_argument("--fail", choices=["error", "oom"], help="fail halfway through")
    parser.add_argument("--linger", type=float, default=0, help="seconds to stay alive after training")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        torch = None
    use_gpu = torch is not None and torch.cuda.is_available()
    if use_gpu:
        print(f"Training on {torch.cuda.get_device_name(0)}")
        matrix = torch.randn((args.size, args.size), device="cuda")
    else:
        print("CUDA isn't available, so this runs on the CPU and the monitor will see no GPU load.")

    start = time.time()
    next_log = start
    step = 0
    while (elapsed := time.time() - start) < args.duration:
        if use_gpu:
            matrix = torch.tanh(matrix @ matrix)
            torch.cuda.synchronize()
        else:
            sum(i * i for i in range(200_000))
        step += 1
        progress = elapsed / args.duration

        if args.fail and progress >= 0.5:
            if args.fail == "oom" and use_gpu:
                torch.empty((1 << 40,), device="cuda")  # 4 TiB, so this always runs out of memory
            raise RuntimeError(f"Simulated failure at step {step}")

        if time.time() >= next_log:
            loss = 2.0 * math.exp(-3 * progress) + random.uniform(0, 0.05)
            print({"loss": round(loss, 4), "step": step, "epoch": round(progress * args.epochs, 2)})
            next_log += 2

    print({"eval_loss": round(0.1 + random.uniform(0, 0.02), 4), "epoch": float(args.epochs)})
    print("Training complete")
    if args.linger:
        print(f"Staying alive for {args.linger:g}s with the GPU idle")
        time.sleep(args.linger)


if __name__ == "__main__":
    main()
