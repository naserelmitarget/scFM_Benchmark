"""Run a Stack CLI entry point (embedding | generation | finetune | train) in-process with the Ascend shim loaded.
Usage: python scripts/stack_cli_npu.py embedding --checkpoint ... --device cuda   (cuda -> npu via transfer_to_npu)"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__)); import npu_compat  # noqa
import importlib
sub = sys.argv[1]; mod = {"embedding": "stack.cli.embedding", "generation": "stack.cli.generation",
                          "finetune": "stack.cli.launch_finetuning", "train": "stack.cli.launch_training"}[sub]
sys.argv = [f"stack-{sub}"] + sys.argv[2:]
importlib.import_module(mod).main()
