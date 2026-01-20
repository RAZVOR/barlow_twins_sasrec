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
parser.add_argument("--devices", type=str, required=True)
parser.add_argument("--runs_per_device", type=int, required=True)
args = parser.parse_args()

params = {
    "ml1m": [ 0.2, 0.05 ],
    "yelp": [ 0.1, 0.05 ],
    "gowalla": [ 0.1, 0.05 ],
    "kindle_store": [ 0.08, 0.05 ],
    "beauty": [ 0.25, 0.05 ]
}
method = "bce"
seed = 34

# Split devices string into list
devices = args.devices.split(',')

# Base command (uses {dataset} from CLI argument)
base_command = (
    "python train.py "
    "--config-path=configs/temporal/{dataset} "
    "--config-name={method} "
    "model_params.ssl.lmd={alp} "
    "model_params.ssl.barlow_twins.lmd_sem={lmd} "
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

combinations = list(params.values())
total_combinations = len(combinations)

# Calculate how many runs each device should handle
runs_per_device = args.runs_per_device
num_devices = len(devices)
total_parallel_runs = num_devices * runs_per_device

# Run training in parallel
with ThreadPoolExecutor(max_workers=total_parallel_runs) as executor:
    for i in range(args.skip_iters, total_combinations):
        alp, lmd = combinations[i]
        dataset = list(params.keys())[i]
        # Determine which device to use (round-robin assignment)
        device_idx = (i // runs_per_device) % num_devices
        device = devices[device_idx]
        
        command = base_command.format(
            dataset=dataset,
            method=method,
            alp=alp,
            lmd=lmd
            seed=seed,
            device=device
        )
        
        executor.submit(run_command, command, device)