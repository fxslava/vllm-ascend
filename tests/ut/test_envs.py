import inspect
import os
from unittest.mock import patch

import vllm_ascend.envs as envs_ascend
from tests.ut.base import TestBase


def _boolean_env_var_names() -> set[str]:
    """Derive the set of boolean env vars from their handlers.

    Keeping this derivation in the test avoids carrying test-only metadata in
    ``vllm_ascend/envs.py``, while still detecting a newly added boolean
    variable that no case covers.
    """
    return {name for name, handler in envs_ascend.env_variables.items() if "_bool_env(" in inspect.getsource(handler)}


TURBOQUANT_MODE_VARS = ("TURBOQUANT_QUANT_MODE", "VLLM_ASCEND_TURBOQUANT_QUANT_MODE")


class TestEnvVariables(TestBase):
    def setUp(self):
        self.env_vars = list(envs_ascend.env_variables.keys())
        self.boolean_vars = _boolean_env_var_names()

    @patch.dict(os.environ)
    def test_env_vars_behavior(self):
        for name in TURBOQUANT_MODE_VARS:
            os.environ.pop(name, None)
        for var_name in self.env_vars:
            with self.subTest(var=var_name):
                original_val = os.environ.get(var_name)
                var_handler = envs_ascend.env_variables[var_name]

                try:
                    if var_name in os.environ:
                        del os.environ[var_name]
                    self.assertEqual(getattr(envs_ascend, var_name), var_handler())

                    handler_source = inspect.getsource(var_handler)
                    if var_name in TURBOQUANT_MODE_VARS:
                        test_vals = ["UNIFORM", "LM4", "E8"]
                    elif var_name in self.boolean_vars or "_strict_binary_env(" in handler_source:
                        test_vals = ["1", "0"]
                    elif "int(" in handler_source or "_positive_int_env(" in handler_source:
                        test_vals = ["123", "456"]
                    else:
                        test_vals = [f"test_{var_name}", f"custom_{var_name}"]

                    for test_val in test_vals:
                        os.environ[var_name] = test_val
                        self.assertEqual(getattr(envs_ascend, var_name), var_handler())

                finally:
                    if original_val is None:
                        os.environ.pop(var_name, None)
                    else:
                        os.environ[var_name] = original_val

    def test_dir_and_getattr(self):
        self.assertEqual(sorted(envs_ascend.__dir__()), sorted(self.env_vars))
        for var_name in self.env_vars:
            with self.subTest(var=var_name):
                getattr(envs_ascend, var_name)

    def test_boolean_env_parsing_and_invalid_values(self):
        rejected = ["true", "false", "yes", "no", "on", "off", "2", "enabled"]
        expected_defaults = {"COMPILE_CUSTOM_KERNELS": True, "VERBOSE": False}
        self.assertEqual(set(expected_defaults), self.boolean_vars)

        for var_name, expected_default in expected_defaults.items():
            with self.subTest(var=var_name):
                original_val = os.environ.get(var_name)
                try:
                    os.environ[var_name] = "1"
                    self.assertIs(getattr(envs_ascend, var_name), True)
                    os.environ[var_name] = "0"
                    self.assertIs(getattr(envs_ascend, var_name), False)
                    os.environ[var_name] = " 1 "
                    self.assertIs(getattr(envs_ascend, var_name), True)

                    os.environ.pop(var_name, None)
                    self.assertIs(getattr(envs_ascend, var_name), expected_default)
                    os.environ[var_name] = ""
                    self.assertIs(getattr(envs_ascend, var_name), expected_default)

                    for val in rejected:
                        os.environ[var_name] = val
                        with self.assertRaises(ValueError) as ctx:
                            getattr(envs_ascend, var_name)
                        self.assertIn(var_name, str(ctx.exception))
                finally:
                    if original_val is None:
                        os.environ.pop(var_name, None)
                    else:
                        os.environ[var_name] = original_val
