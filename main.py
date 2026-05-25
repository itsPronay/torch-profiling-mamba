import argparse
import torch
import torch
import torch.profiler
from mamba import SSM


parser = argparse.ArgumentParser()

parser.add_argument('--d_model', type=int, default=512)
parser.add_argument('--d_state', type=int, default=8)
parser.add_argument('--ssm_ratio', type=int, default=2)
parser.add_argument('--seq_len', type=int, default=256)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--sort_by', type=str, choices=['cpu_time_total', 'cuda_time_total', 'None'], default='cuda_time_total')
parser.add_argument('--row_limit', type=int, default=15)
parser.add_argument('--wait', type=int, default=1)
parser.add_argument('--warmup', type=int, default=1)
parser.add_argument('--active', type=int, default=3)
parser.add_argument('--repeat', type=int, default=1)
parser.add_argument('--record_shapes', type=bool, default=True)
parser.add_argument('--profile_memory', type=bool, default=True)
parser.add_argument('--with_stack', type=bool, default=True)

args = parser.parse_args()


def main():
    # check for cuda availability 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = SSM(d_model=args.d_model, d_state=args.d_state, ssm_ratio=args.ssm_ratio).to(device)
    model.eval()

    dummy_input = torch.randn(args.batch_size, args.seq_len, args.d_model).to(device)

    print("\nModel and input tensor created. Starting profiler...")
    print("-" * 50)

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA, # Only include if CUDA is available
        ],
        schedule=torch.profiler.schedule(wait=args.wait, warmup=args.warmup, active=args.active, repeat=args.repeat),
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/mamba'),
        record_shapes=args.record_shapes,
        profile_memory=args.profile_memory,
        with_stack=args.with_stack
    ) as prof:
        # The profiler will step through a schedule of wait, warmup, and active phases.
        # We need to call `prof.step()` at the end of each iteration.
        for i in range(10):
            # We only care about the forward pass for this example
            with torch.no_grad():
                model(dummy_input)
            prof.step() # Notify the profiler that a step is complete

    # --- Print Profiler Results ---
    print("Profiler run complete. Printing summary...")
    print("-" * 50)

    # Print a summary of the results to the console, grouped by our custom labels.
    # The `group_by_input_shape` is useful for seeing how different tensor sizes perform.
    # The `group_by_stack_n` helps attribute time to specific lines of code.
    print(prof.key_averages(group_by_input_shape=True).table(sort_by=args.sort_by, row_limit=args.row_limit))

    print("\n" + "-" * 50)
    print("To view the detailed trace, run the following command in your terminal:")
    print("tensorboard --logdir=./log")
    print("-" * 50)


if __name__ == "__main__":
    main()



    