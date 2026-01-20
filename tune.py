import subprocess
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--method", type=str, required=True)
parser.add_argument("--lmd_add", type=float, required=False)
parser.add_argument("--device", type=int, required=True)
parser.add_argument("--skip_iters", type=int, required=True)
args = parser.parse_args()

# Define lambda (lmd) and seed values to iterate over
lmd_values = [0.1, 0.2, 0.3, 0.4, 0.5]  # Modify as needed
if 'lmd_add' in args and not args.lmd_add in lmd_values:
    lmd_values.append(args.lmd_add)
seeds = [37]       # Modify as needed

# Base command (uses {dataset} from CLI argument)
base_command = (
    "python train.py "
    "--config-path=configs/temporal/{dataset} "
    "--config-name={method} "
    "model_params.ssl.lmd={lmd} "
    "trainer_params.seed={seed} "
    "cuda_visible_devices={device}"
)

# Run training for each (lmd, seed) combination
itr = 0
for lmd in lmd_values:
    for seed in seeds:
        itr += 1
        if itr <= args.skip_iters:
            continue
        command = base_command.format(
            dataset=args.dataset,
            method=args.method,
            lmd=lmd,
            seed=seed,
            device=args.device
        )

        print(f"🚀 Running: {command}")

        try:
            # Split command into parts for subprocess
            subprocess.run(command.split(), check=True)
            print("✅ Success\n" + "-" * 60)
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed: {e}\n" + "-" * 60)
        