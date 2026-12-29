# Third-party software and models

ParseEngine's own code is under the [MIT License](LICENSE). It relies on the work below, which stays under its authors' licences. None of it is copied into this repository: `pip` installs the libraries, and the OCR models come with RapidOCR or are downloaded on first use.

## OCR models

| Model | Authors | Licence | Source |
|---|---|---|---|
| PP-OCRv6 text detection and recognition | PaddleOCR authors (Baidu) | Apache-2.0 | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), ONNX files distributed by [RapidOCR](https://github.com/RapidAI/RapidOCR) |

ParseEngine adjusts these models in memory when it loads them, to take image pixels directly and, on a GPU, to run at half precision. The weights are not retrained.

## Libraries

| Library | Used for | Licence |
|---|---|---|
| [LiteParse](https://github.com/run-llama/liteparse) | Text and table positions on digital pages | Apache-2.0 |
| [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) and [PDFium](https://pdfium.googlesource.com/pdfium/) | Reading and rendering PDFs | BSD-3-Clause or Apache-2.0, plus PDFium's dependency licences |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) | Model files and download list | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Running models on the GPU | MIT |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | Running models on the CPU | Apache-2.0 |
| [ONNX](https://github.com/onnx/onnx) | Editing the model graphs | Apache-2.0 |
| [onnxconverter-common](https://github.com/microsoft/onnxconverter-common) | Half-precision conversion | MIT |
| [NumPy](https://github.com/numpy/numpy) | Arrays | BSD-3-Clause and others |
| [Pillow](https://github.com/python-pillow/Pillow) | Images | MIT-CMU |
| [OpenCV](https://github.com/opencv/opencv-python) | Image processing | Apache-2.0; its wheels include other components under their own licences |
| [PyYAML](https://github.com/yaml/pyyaml) | Reading the model list | MIT |

The GPU install also pulls NVIDIA's CUDA and cuDNN libraries, which are proprietary and under NVIDIA's licence terms.

## Development only

[Matplotlib](https://github.com/matplotlib/matplotlib) (Matplotlib licence), [ReportLab](https://www.reportlab.com/) (BSD), [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) (MIT) and [pytest](https://github.com/pytest-dev/pytest) (MIT) are used for tests and benchmarks.

## Optional OCRia reader

LiteParse can use **OCRia-nano** models. ParseEngine does not include or use them by default. Their licence forbids business use above $2M of revenue or funding, and use in a competing parser. If you install and select them yourself, check that licence first.
