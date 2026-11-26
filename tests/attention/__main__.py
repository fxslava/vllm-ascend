# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the TurboQuant digital twin on a development machine."""


def main() -> None:
    from tests.ut.attention import stub_vllm

    if not stub_vllm.vllm_is_importable():
        stub_vllm.install()

    from tests.attention.turboquant_digital_twin import main as run_twin

    run_twin()


if __name__ == "__main__":
    main()
