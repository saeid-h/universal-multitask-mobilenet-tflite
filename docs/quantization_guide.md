# Quantization Guide

Understanding how uint8 quantization works and why it matters.

## What is Quantization?

Quantization converts floating-point weights and activations to integers. Instead of storing each weight as a 32-bit float (4 bytes), we store it as an 8-bit integer (1 byte). This reduces model size by ~4x and can speed up inference on hardware that supports integer operations.

## Why Quantize?

**Size Reduction**: A 1MB FP32 model becomes ~250KB when quantized to uint8/int8.

**Speed**: Many edge devices (like microcontrollers) run integer math faster than floating-point.

**Deployment**: Smaller models fit in limited storage and memory.

**Trade-off**: Small accuracy loss (typically 1-3%) in exchange for significant size and speed benefits.

## How Quantization Works

The quantization process maps floating-point values to integers using:

```
quantized_value = round(float_value / scale) + zero_point
```

Where:
- `scale`: The quantization step size
- `zero_point`: The integer value representing zero

To convert back:
```
float_value = (quantized_value - zero_point) * scale
```

## Calibration

During quantization, the converter needs to know the range of values in your model. This is where the representative dataset comes in.

The calibration process:
1. Runs your model on representative samples
2. Observes the range of values in each layer
3. Chooses appropriate scales and zero points
4. Converts weights and activation ranges to uint8

More calibration samples give better estimates of value ranges, potentially improving quantization quality.

## Input/Output Quantization

The quantized models use uint8 for both inputs and outputs:

**Input**: Your preprocessing should produce uint8 values (0-255). The model expects these directly, no float conversion needed.

**Output**: Model outputs are uint8 but represent quantized logits (not probabilities). Models are Vela-compatible by default. To use them:

1. Get quantization parameters from the model interpreter
2. Convert uint8 outputs to float logits: `logits = (uint8_value - zero_point) * scale`
3. Apply softmax: `probabilities = softmax(logits)` (required for Vela-compatible models)

## Checking Quantization

After creating a model, check the `*_quantization_info.json` file to verify:

- `fully_quantized: true` means all tensors are quantized (uint8 or int8)
- `uint8_tensors` count should include input/output tensors
- `int8_tensors` count should be high (internal weights)
- `float32_tensors` should be 0 (or very low if some operations can't be quantized)

## Quantization Quality

Good quantization means:
- Minimal accuracy loss (< 3% typical)
- All operations quantized (no float fallbacks)
- Appropriate value ranges (no saturation)

If quantization quality is poor:
- Try more calibration samples (200-300)
- Check if your model has unusual activation patterns
- Consider using a larger alpha for more capacity
- Some operations may inherently require float (rare)

## Model Size

Measured on 2026-12-11 with TensorFlow 2.15.1, 224x224x3 input, and Vela 5.0.0 for `ethos-u55-128` (default system config). Every operator in every model ran on the NPU. All models have five heads (`--heads "2,5,5,2,3"`).

| Backbone | Width (alpha) | TFLite | Vela flash |
|---|---|---|---|
| v1 | 0.25 | 306 KB | 242 KiB |
| v1 | 0.50 | 962 KB | 867 KiB |
| v1 | 0.75 | 2,002 KB | 1875 KiB |
| v1 | 1.00 | 3,424 KB | 3265 KiB |
| v2 | 0.35 | 628 KB | 539 KiB |
| v2 | 0.50 | 962 KB | 826 KiB |
| v2 | 0.75 | 1,705 KB | 1633 KiB |
| v2 | 1.00 | 2,635 KB | 2370 KiB |
| v3 | 0.25 | 243 KB | 134 KiB |
| v3 | 0.50 | 442 KB | 311 KiB |
| v3 | 0.75 | 767 KB | 597 KiB |
| v3 | 1.00 | 1,108 KB | 866 KiB |
| v4 | 0.25 | 475 KB | 335 KiB |
| v4 | 0.50 | 1,307 KB | 1088 KiB |
| v4 | 0.75 | 2,571 KB | 2343 KiB |
| v4 | 1.00 | 4,266 KB | 3863 KiB |

MobileNetV3-Small is the smallest at every width; V4 at alpha 1.0 is the largest.

## Deployment Considerations

When deploying quantized models:

1. **Input preprocessing**: Must produce uint8 values matching the model's expected input quantization
2. **Output post-processing**: Convert uint8 outputs back to float using quantization parameters
3. **Hardware support**: Ensure your target device supports uint8/int8 operations efficiently (including Arm Ethos-U NPU via Vela compiler)
4. **Testing**: Always test quantized models on real data to verify accuracy

Most modern edge devices (ARM processors, microcontrollers with ML accelerators, Arm Ethos-U NPU) support uint8/int8 inference efficiently. Models are generated Vela-compatible by default for optimal hardware accelerator support.
