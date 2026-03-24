from importlib import import_module


_MODEL_MODULES = {
    "LSTM": ".commen_model",
    "RNN": ".commen_model",
    "MLP": ".commen_model",
    "TCN": ".commen_model",
    "PatchTST": ".PatchTST",
    "Transformer": ".Transformer",
    "iTransformer": ".iTransformer",
    "TimeMixer": ".TimeMixer",
    "TimeXer": ".TimeXer",
    "LSTM_VIT": ".LSTM_VIT",
    "PatchTST_GRU": ".PatchTST_GRU",
    "DeepAR": ".DeepAR",
    "TMDM": ".TMDM",
    "CSDI": ".CSDI",
    "Crossformer": ".Crossformer",
    "TimesNet": ".TimesNet",
}

__all__ = list(_MODEL_MODULES)


def __getattr__(name):
    module_name = _MODEL_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
