# GPT-2 in the terminal

Enter a prompt and GPT-2 will continue it. The model runs on the CPU, and Python handles tokenization.

## Run

From the project folder:

```sh
inference/.venv/bin/python inference/gpt2
```

Enter your prompt and the number of new tokens you want. Submit an empty prompt to quit.

## First-time setup

Install Python 3.12 or newer, a C++20 compiler, and `uv`. Then run these commands from the project folder:

```sh
python3 -m venv inference/.venv
inference/.venv/bin/python -m pip install -r inference/requirements.txt
c++ -std=c++20 -O3 inference/main.cc -o inference/gpt2-engine
(cd modelLoader && uv run --locked --python 3.12 python main.py)
```

The last command exports the model weights to `weights/` and needs about 1.5 GB of disk space for the output.

If the compiler reports an SDK architecture error on macOS, add `-isysroot` with the path to a compatible SDK. This Mac uses `/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`.
