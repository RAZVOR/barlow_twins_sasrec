import subprocess
import argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import itertools
import signal
import sys
import os

# Global list to track running processes
running_processes = []

# Signal handler for Ctrl+C
def signal_handler(sig, frame):
    print("\n🛑 Received Ctrl+C. Terminating all processes...")
    for process in running_processes:
        try:
            process.terminate()  # Send SIGTERM
            process.wait(timeout=2)  # Wait briefly for clean exit
        except subprocess.TimeoutExpired:
            process.kill()  # Force kill if still running
        except Exception as e:
            print(f"⚠️ Failed to terminate process: {e}")
    print("✅ All processes terminated.")
    sys.exit(0)

# Register the signal handler
signal.signal(signal.SIGINT, signal_handler)

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--method", type=str, required=True)
parser.add_argument("--ssl_method", type=str, required=True, default="barlow_twins")
parser.add_argument("--lmd_add", type=float, required=True)
parser.add_argument("--devices", type=str, required=True)
parser.add_argument("--runs_per_device", type=int, required=True)
parser.add_argument("--skip_iters", type=int, required=True)
args = parser.parse_args()

# Define lambda (lmd) and seed values to iterate over
lmd_values = np.arange(0, 0.5, 0.05)
if args.lmd_add not in lmd_values:
    lmd_values = np.append(lmd_values, args.lmd_add)
seeds = [34]

# Split devices string into list
devices = args.devices.split(',')

# Base command (uses {dataset} from CLI argument)
base_command = (
    "python train.py "
    "--config-path=configs/temporal/{dataset} "
    "--config-name={method} "
    "model_params.ssl.{ssl_method}.lmd_sem={lmd} "
    "trainer_params.seed={seed} "
    "cuda_visible_devices={device} "
)

def run_command(command, device):
    print(f"🚀 Running on device {device}: {command}")
    try:
        # Use Popen instead of run to track the process
        process = subprocess.Popen(command.split())
        running_processes.append(process)  # Track the process
        process.wait()  # Wait for completion
        print(f"✅ Success on device {device}\n" + "-" * 60)
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed on device {device}: {e}\n" + "-" * 60)
    finally:
        if process in running_processes:
            running_processes.remove(process)  # Clean up

# Generate all combinations of lmd and seed
combinations = list(itertools.product(lmd_values, seeds))
total_combinations = len(combinations)

# Calculate how many runs each device should handle
runs_per_device = args.runs_per_device
num_devices = len(devices)
total_parallel_runs = num_devices * runs_per_device

# Run training in parallel
with ThreadPoolExecutor(max_workers=total_parallel_runs) as executor:
    for i in range(args.skip_iters, total_combinations):
        lmd, seed = combinations[i]
        # Determine which device to use (round-robin assignment)
        device_idx = (i // runs_per_device) % num_devices
        device = devices[device_idx]
        
        command = base_command.format(
            dataset=args.dataset,
            method=args.method,
            lmd=lmd,
            seed=seed,
            device=device,
            ssl_method=args.ssl_method
        )
        
        executor.submit(run_command, command, device)