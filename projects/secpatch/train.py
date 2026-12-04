"""Training entrypoint registering SecPatchEnvironment before launching Halo's environmental GRPO."""

import projects.secpatch.env  # noqa: F401 — registers "secpatch" environment
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
