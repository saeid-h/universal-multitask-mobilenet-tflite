# Multi-Head MobileNet (V1-V4) for Edge NPUs

**Pick a MobileNet backbone (V1, V2, V3-Small or V4), attach any task heads, and export one fully quantized TFLite model for the Arm Ethos-U NPU.**

One shared backbone with several heads costs far less memory and compute than one model per task on microcontrollers and
NPUs. This tool builds that model and exports it as a fully integer (uint8 input and output) TensorFlow Lite file that
compiles with Arm's Vela compiler.

![Multi-head MobileNet architecture](docs/images/figure1_architecture.png)

## Features

- **Four backbones:** `--backbone {v1,v2,v3,v4}` (default `v3`); V4 uses a custom UIB backbone without ImageNet weights.
- **Many head types:** classification, regression, embedding, detection, segmentation, keypoint, OCR and more.
- **Full integer quantization:** uint8 input and output, with your own calibration data if you have it.
- **Vela-compatible by default:** heads output logits; apply softmax after inference.
- **Single-output option:** `--unified-output` concatenates the heads for NPUs that need one output tensor, while each head stays trainable.
- **Train, then quantize:** use it as a Python module, train the heads on your own datasets, then quantize the trained model.
- **Tested:** a pytest suite in [tests/](tests/) and a script that runs every example.

## Quick start

```bash
git clone https://github.com/saeid-h/universal-multitask-mobilenet-tflite.git
cd universal-multitask-mobilenet-tflite
pip install -r requirements.txt

python src/create_quantized_mobilenet.py \
    --backbone v3 \
    --alpha 0.25 \
    --input-shape "224x224x3" \
    --heads "5,2,3" \
    --output-dir ./models
```

Other backbones:

```bash
python src/create_quantized_mobilenet.py --backbone v1 --alpha 0.25 --heads "5,2,3" --output-dir ./models
python src/create_quantized_mobilenet.py --backbone v2 --alpha 0.35 --heads "5,2,3" --output-dir ./models
python src/create_quantized_mobilenet.py --backbone v4 --alpha 0.25 --heads "5,2,3" --output-dir ./models
```

Output files are prefixed with the backbone (`mnv1_*` ... `mnv4_*`). To compile one for Ethos-U:

```bash
pip install ethos-u-vela
vela models/mnv3_<name>_int8.tflite --accelerator-config ethos-u55-128
```

More scenarios are in [examples/](examples/) and [QUICK_CREATE.md](QUICK_CREATE.md).

## Measured model size

Measured on 2026-12-11 with TensorFlow 2.15.1, 224x224x3 input, and Vela 5.0.0 for `ethos-u55-128` (default system config). Every operator in every model ran on the NPU. Five heads each.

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

More in the [quantization guide](docs/quantization_guide.md).

## Documentation

- [Getting started](docs/getting_started.md) and [tutorial](docs/tutorial.md)
- [Training guide](docs/training_guide.md): use as a module, train with several datasets
- [Architecture](docs/architecture.md), [head types](docs/head_types_reference.md) and [task-head map](docs/task_head_reference.md)
- [Quantization guide](docs/quantization_guide.md) and [pretrained weights](docs/pretrained_weights_reference.md)
- [API reference](docs/api_reference.md), [examples](docs/examples.md), [troubleshooting](docs/troubleshooting.md)

## Requirements

Python 3.7+, TensorFlow 2.x and NumPy. See [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md).

## License

[MIT](LICENSE)
