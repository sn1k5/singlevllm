from dataclasses import fields

from src.config import EngineConfig


def test_public_configuration_has_no_multi_gpu_knobs():
    names = {item.name for item in fields(EngineConfig) if item.init}
    assert names.isdisjoint(
        {"tp_size", "pp_size", "dp_size", "enable_ep", "device_ids", "pp_layer_counts"}
    )
    assert EngineConfig.tp_size == 1
    assert EngineConfig.pp_size == 1
    assert EngineConfig.dp_size == 1
    assert EngineConfig.enable_ep is False

    from run import _parser

    option_strings = {
        option for action in _parser()._actions for option in action.option_strings
    }
    assert option_strings.isdisjoint({"--tp", "--pp", "--dp", "--ep", "--device-ids"})


def test_world_and_device_counts_are_fixed_to_one():
    # Class-level properties need an instance, so validate the underlying constants here;
    # model-path validation is covered by the shared configuration tests.
    assert EngineConfig.tp_size * EngineConfig.pp_size == 1
