import numpy as np
import torch
#from quanto import quantize, freeze, qint4, qint8

from transformers import (
    QuantoConfig,
    AutoModelForSequenceClassification,
)
#from accelerate.utils import compute_module_sizes

#from optimum.quanto import QuantizedTransformersModel, qint4, qint8
#class QuantizedModelForSequenceClassification(QuantizedTransformersModel):
#    auto_class = AutoModelForSequenceClassification

#NOTE this analysis confirms that qint4 or "int4" saves less memory than qint8 or "int8"

#NOTE this analysis also disproves the theory that the quantization config doesn't do any quantization by itself.

def named_module_tensors(module, recurse=False):
    for named_parameter in module.named_parameters(recurse=recurse):
      name, val = named_parameter
      flag = True
      if hasattr(val,"_data") or hasattr(val,"_scale"):
        if hasattr(val,"_data"):
          yield name + "._data", val._data
        if hasattr(val,"_scale"):
          yield name + "._scale", val._scale
      else:
        yield named_parameter

    for named_buffer in module.named_buffers(recurse=recurse):
      yield named_buffer

def dtype_byte_size(dtype):
    """
    Returns the size (in bytes) occupied by one parameter of type `dtype`.
    """
    import re
    if dtype == torch.bool:
        return 1 / 8
    bit_search = re.search(r"[^\d](\d+)$", str(dtype))
    if bit_search is None:
        raise ValueError(f"`dtype` is not a valid dtype: {dtype}.")
    bit_size = int(bit_search.groups()[0])
    return bit_size // 8

def compute_module_sizes(model):
    """
    Compute the size of each submodule of a given model.
    """
    from collections import defaultdict
    module_sizes = defaultdict(int)
    for name, tensor in named_module_tensors(model, recurse=True):
      size = tensor.numel() * dtype_byte_size(tensor.dtype)
      name_parts = name.split(".")
      for idx in range(len(name_parts) + 1):
        module_sizes[".".join(name_parts[:idx])] += size

    return module_sizes

model_path = "answerdotai/ModernBERT-base" #same decoder style model as bert just with 8,000 tokens and not 512

model = AutoModelForSequenceClassification.from_pretrained(model_path)

module_sizes = compute_module_sizes(model)# just goes over and computes the sizes of all the modules, the total sum is at key ''
print(f"The model size is {module_sizes[''] * 1e-9} GB")

#qmodel = QuantizedModelForSequenceClassification.quantize(model, weights=qint8, exclude='lm_head')
#
#module_sizes = compute_module_sizes(qmodel)
#print(f"After Quantization, the model size is {module_sizes[''] * 1e-9} GB")
##NOTE modified compute_module_sizes gives a reduced value for this with qint4
##NOTE modified compute_module_sizes gives an even lower value for this with qint8

#quantize(model, weights=qint8, activations=None)
#freeze(model)
#
#module_sizes = compute_module_sizes(model)
#print(f"After Quantization, the model size is {module_sizes[''] * 1e-9} GB")
##NOTE modified compute_module_sizes gives a reduced value for this with qint4
##NOTE modified compute_module_sizes gives an even lower value for this with qint8

quant_config = QuantoConfig(weights="int8")
model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto",
        quantization_config=quant_config
    )

module_sizes = compute_module_sizes(model)
print(f"After Quantization, the model size is {module_sizes[''] * 1e-9} GB")
#NOTE modified compute_module_sizes gives a reduced value for this with qint4
#NOTE modified compute_module_sizes gives an even lower value for this with qint8

#model_path = "google-bert/bert-base-uncased"
#model = AutoModelForSequenceClassification.from_pretrained(model_path)
#
#module_sizes = compute_module_sizes(model)
#print(f"The model size is {module_sizes[''] * 1e-9} GB")
#is about 0.43794330400000003 GB
