# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import gc
import inspect
import logging  # Added logging import
import traceback
from typing import Any, Callable

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, *args, **kwargs):
            self._it = iterable

        def __iter__(self):
            return iter(self._it) if self._it is not None else iter(())

        def update(self, n: int = 1):
            pass

        def close(self):
            pass

from .cache_manager import get_cache_manager

# Configure logging
logger = logging.getLogger(__name__)


def input_to_key_default(**args) -> str:
    key_parts = []
    for arg in args:
        if hasattr(arg, "shape") and hasattr(arg, "dtype"):
            key_parts.append(f"{list(arg.shape)}_{arg.dtype}")
        elif isinstance(arg, bool):
            key_parts.append("True" if arg else "False")
        elif isinstance(arg, str):
            key_parts.append(arg)
        else:
            key_parts.append(str(arg.__class__.__name__))

    return "_".join(key_parts)


def combine_all_kwargs(
    fn: Callable,
    args: tuple,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    # Get the function signature
    sig = inspect.signature(fn)
    params = sig.parameters
    param_names = list(params.keys())

    # Create dictionary of default values
    defaults = {
        name: param.default
        for name, param in params.items()
        if param.default is not inspect.Parameter.empty
    }
    # Create dictionary mapping positional args to parameter names
    args_as_kwargs = {
        param_names[i]: args[i] for i in range(min(len(args), len(param_names)))
    }
    # Create combined dictionary of all parameters
    all_kwargs = defaults.copy()  # Start with defaults
    all_kwargs.update(args_as_kwargs)  # Override with positional args
    all_kwargs.update(kwargs)  # Override with explicit kwargs

    return all_kwargs


def autotune_aot(
    input_generator: Callable,
    input_to_key: Callable | None,
    config_to_key: Callable,
    input_configs: list[dict[str, Any]],
    tunable_configs: list[dict[str, Any]],
    prune_configs_fn: Callable[
        [list[dict[str, Any]], dict[str, Any]], list[dict[str, Any]]
    ]
    | None,
    run_decoy: Callable[[Callable, dict[str, Any]], None],
    run_bench: Callable[[Callable, dict[str, Any]], float],
) -> None:
    def decorator(fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            all_kwargs = combine_all_kwargs(fn, args, kwargs)
            nonlocal input_to_key
            nonlocal input_configs

            if input_to_key is None:
                input_to_key = input_to_key_default

            # Check if the function is already cached
            function_key = fn.__name__
            input_key = input_to_key(**all_kwargs)
            cache_manager = get_cache_manager()
            best_cached_config = cache_manager.get(function_key, input_key)

            aot_mode = cache_manager.aot_mode

            # Only autotune if aot_mode is explicitly set (AOT or ONDEMAND)
            # If aot_mode is None, skip autotuning even if cache is empty
            if best_cached_config is None and aot_mode is not None:
                # start autotuning process
                # input_configs = input_configs + [None]
                if aot_mode == "ONDEMAND":
                    input_configs = [None]

                try:
                    # Track if we're actually tuning (have configs to test)
                    is_actually_tuning = False
                    new_entries = 0
                    progress_bar = None
                    processed_count = 0

                    for input_config in input_configs:
                        if input_config is None:
                            current_input_key = input_key
                            input_data = all_kwargs
                        else:
                            current_input_key = config_to_key(**input_config)

                            best_cached_config = cache_manager.get(
                                function_key, current_input_key
                            )

                            if best_cached_config is not None:
                                processed_count += 1
                                if progress_bar is not None:
                                    progress_bar.update(1)
                                continue

                        # generate input based on the config
                        input_data = (
                            input_generator(**input_config)
                            if input_config is not None
                            else all_kwargs
                        )

                        # Make a copy of all_kwargs to avoid modifying the original
                        current_kwargs = all_kwargs.copy()
                        current_kwargs.update(input_data)

                        # prune the tunable configs based on the all_kwargs
                        pruned_tunable_configs = (
                            prune_configs_fn(tunable_configs, **all_kwargs)
                            if prune_configs_fn is not None
                            else tunable_configs
                        )

                        # Create progress bar only when we actually start tuning
                        if not is_actually_tuning and pruned_tunable_configs:
                            is_actually_tuning = True
                            progress_bar = tqdm(
                                input_configs,
                                desc="Autotuning Progress",
                                unit="config",
                                initial=processed_count,
                            )

                        best_config = None
                        best_time = float("inf")
                        working_config = []

                        # Test all pruned configurations
                        for tunable in pruned_tunable_configs:
                            try:
                                current_kwargs.update(tunable)
                                run_decoy(fn, current_kwargs)
                                working_config.append(tunable)
                            except Exception as e:
                                logger.debug(
                                    f"Configuration {tunable} failed for input {current_input_key}: {type(e).__name__}: {e}"
                                )

                        # Check if we found any working configurations
                        if not working_config:
                            logger.warning(
                                f"No valid configurations found for input: {current_input_key}"
                            )
                            processed_count += 1
                            if progress_bar is not None:
                                progress_bar.update(1)
                            continue

                        # Benchmark all working configurations
                        for tunable in working_config:
                            current_kwargs.update(tunable)
                            elapse = run_bench(fn, current_kwargs)
                            if elapse < best_time:
                                best_time = elapse
                                best_config = tunable

                        # Save the best configuration
                        cache_manager.set(
                            function_key,
                            current_input_key,
                            {"config": best_config, "time": best_time},
                        )
                        new_entries = new_entries + 1
                        if (new_entries % 10) == 1:
                            gc.collect()
                        if (new_entries % 100) == 1:
                            cache_manager.save_cache(function_key)
                        processed_count += 1
                        if progress_bar is not None:
                            progress_bar.update(1)
                    if progress_bar is not None:
                        progress_bar.close()
                    cache_manager.save_cache(function_key)
                except Exception:
                    logger.error(
                        f"Stopping autotuning due to error: {traceback.format_exc()}"
                    )
                    if progress_bar is not None:
                        progress_bar.close()

            # After tuning, try to get the best config
            best_cached_config = cache_manager.get(function_key, input_key)
            # Only raise error if we actually attempted tuning and it failed
            # In ONDEMAND mode, if no valid configs found, proceed without autotuning
            if best_cached_config is None and aot_mode is not None:
                raise RuntimeError(
                    f"Autotuning failed: No valid configurations found for {function_key} "
                    f"with input key {input_key}. This may indicate that:\n"
                    f"1. All tile size configurations are incompatible with the input dimensions\n"
                    f"2. The kernel cannot be executed in the current environment\n"
                    f"3. There is an issue with the autotuning setup\n"
                    f"Enable debug logging to see specific configuration failures."
                )

            if best_cached_config is not None:
                all_kwargs.update(best_cached_config["config"])

            return fn(**all_kwargs)

        return wrapper

    return decorator
