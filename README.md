# NeuronYard

**Build your own AIs, train them on your own GPU, and watch every version get better.**

NeuronYard is a desktop app for making small AIs of your own: chatbots, text classifiers, image
classifiers or anything else you can describe. Click **Create AI** and say what kind of AI you want, what
data it learns from and how big it should be. Claude writes the training code for it. Your computer then
trains it while a live dashboard shows progress, time left, your GPU and how the new version compares with
the last one. Every retrain makes a new version: *Kevin V1*, *Kevin V2*, *Kevin V3*…

![The live training dashboard](docs/screenshots/training.png)

## What it does

- **Create AI wizard.** Pick a name and a kind of AI, a folder for it, its data (your own files, or a public
  dataset from Hugging Face) and its size.
  - **Chatbots** can be trained **from scratch** (100% yours) or **fine-tuned** from a small open model
    with LoRA (chats well much sooner).
  - **Sizes fit your computer.** Tiny / Small / Medium / Large are worked out from your GPU's memory, or
    from your RAM if you train on the CPU, so a bigger GPU gets bigger models. A memory bar shows whether
    the model fits.
- **Claude writes the code.** For each AI, Claude writes one file, `ai.py`, that describes the model and
  how to read your data. A quick smoke test then runs it on your machine. If the test fails, the error goes
  back to Claude, which fixes the code (up to 3 tries).
- **Live training dashboard.** It shows:
  - progress, time left and when the run will finish;
  - loss and evaluation charts you can hover over for exact values;
  - training speed, and a live terminal;
  - GPU and CPU use, VRAM and temperature.
  - **Stop & save** keeps a checkpoint you can resume from. Runs also save a checkpoint at every
    evaluation, so a crash or a closed laptop loses little. Closing the app during a run asks first, then
    stops and saves before it quits.
  - A notification tells you when a run finishes while NeuronYard is in the background.
- **Versions and comparison.** Each training run is saved as a new version. The Versions tab sets the new
  version beside the previous one: scores, settings that changed, and both versions' answers to the same
  test prompts.
- **Chat.** Talk to any version of a chatbot you trained. It runs on your own computer, and pauses while
  training uses the GPU.
- **Change with Claude.** Describe a change to an AI's code; if Claude's new version doesn't pass the smoke
  test (or you cancel), your previous working `ai.py` is put back.

| | |
|---|---|
| ![Your AIs](docs/screenshots/home.png) | ![Versions and comparison](docs/screenshots/versions.png) |
| ![Create AI, sized for your GPU](docs/screenshots/create-ai.png) | ![Chat with a trained version](docs/screenshots/chat.png) |

## What you need

| | |
|---|---|
| **Operating system** | Windows 10 or 11 (this is what it's built and tested on). |
| **GPU** | An NVIDIA GPU with a recent driver is strongly recommended (tested on an RTX 4070, 12 GB). Without one, training runs on the CPU, which is much slower and limited to small models. |
| **Node.js** | Version 22 or newer ([nodejs.org](https://nodejs.org)). |
| **Python** | Version 3.10 or newer ([python.org](https://www.python.org/downloads/)), with **"Add python.exe to PATH"** ticked in the installer. Tested with 3.14. |
| **Disk space** | About 4 GB for PyTorch and the other Python libraries, plus space for your AIs. Fine-tuning also downloads the base model (1–15 GB, depending on the model). |
| **Claude API key** | Needed to write each AI's code. Get one at [console.anthropic.com](https://console.anthropic.com). Each AI costs a few cents to generate. |
| **Git** | To download the project ([git-scm.com](https://git-scm.com)). You can also use **Code → Download ZIP** on GitHub instead. |

## Install

Open **PowerShell** and run:

```powershell
git clone https://github.com/BlaineT1/NeuronYard.git
cd NeuronYard
npm.cmd install
npm.cmd run build
```

(Use `npm.cmd`, not `npm`: on many Windows machines PowerShell blocks `npm.ps1` with an "execution policy"
error.)

`npm.cmd install` also downloads Electron, the engine the app runs in.

### Python and PyTorch

The first time you start the app, it checks for its Python environment. If it's missing, click
**Install**. The app then creates a `.venv` folder inside the project and installs PyTorch (with CUDA)
plus transformers, peft and datasets. This is about 3 GB and happens only once.

To do it yourself instead, run this from the `NeuronYard` folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r python\requirements.txt
```

### Your Claude API key

Either set it as an environment variable before starting the app:

```powershell
setx ANTHROPIC_API_KEY "your-key-here"
```

(Open a new PowerShell window after `setx` so it takes effect.)

Or paste it in the app under **Settings**. It is stored encrypted with Windows' own data protection, in the
app's settings folder, never in the project folder.

The key is used for one thing only: asking Claude to write `ai.py`. So that the code can read your data's
format, the first ~1,500 characters of your data file (or the file names in a data folder) are sent with
your settings. Training, chatting and everything else run on your computer and send nothing.

## Run

```powershell
npm.cmd run start
```

Optional: put a NeuronYard shortcut on your Desktop (with the app's icon):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\make-shortcut.ps1
```

### Your first AI

1. Click **Create AI** (or press **Ctrl+N**).
2. Give it a name, for example *Kevin*, and pick **Chatbot**.
3. Choose its folder (the default is `Documents\NeuronYard\Kevin`, or `%USERPROFILE%\NeuronYard\Kevin`
   when Documents is synced by OneDrive, which doesn't cope well with multi-GB checkpoints).
4. Pick your data: a `.txt` or `.jsonl` file of your own, or one of the suggested public datasets such as
   `roneneldan/TinyStories`.
5. Pick a size. The recommended one fits your GPU.
6. Click **Generate code**, wait for Claude and the smoke test, then click **Train V1**.

When V1 is done, change the data or the settings and click **Train V2** to see whether it gets better.
If you switch to data in a different format (other column names, say), use **Change with Claude** on the
Code tab first so `ai.py` can read it.

## How it works

```
Create AI wizard ──► Claude writes ai.py ──► smoke test on your GPU ──► Train V1 ──► Train V2 …
                          ▲                        │ fails
                          └── error sent back ◄────┘ (up to 3 tries)
```

- **`python/neuronyard/runner.py`** is the hand-written training harness. It owns the training loop,
  optimizer, learning-rate schedule, mixed precision, progress and time left, checkpoints, versions, and
  Stop/Resume. It prints events (`@@NY {json}` lines) that the dashboard draws.
- **`ai.py`** (one per AI, written by Claude) only says what the model and data are and how to score them.
  The contract it follows is in [`python/neuronyard/CONTRACT.md`](python/neuronyard/CONTRACT.md). Because
  generated code never handles progress reporting, it can't break the dashboard.
- **`python/neuronyard/templates/`** holds three working examples that Claude starts from:
  - a byte-level GPT chatbot trained from scratch;
  - a LoRA fine-tune of a small open chat model;
  - a text classifier.

### An AI's folder

```
Kevin/
  neuronyard.json        settings (data, model, training, the hardware it was sized for)
  ai.py                  the model code
  versions/
    v1/  metrics.json  samples.json  model.pt (or adapter files)
    v2/  …  trainer_state.pt (while a version can still be resumed)
```

Copy the folder to back up an AI or move it to another computer; **Open AI folder…** adds it back to the
app.

### Code layout

| Path | What |
|---|---|
| `src/main/` | Electron main process: training runs (`trainer.ts`), Claude code generation (`codegen.ts`), GPU stats (`gpu.ts`), the list of AIs (`registry.ts`), the API key (`secrets.ts`), Python setup (`setup.ts`) |
| `src/renderer/src/` | React UI: home, Create AI wizard, training dashboard, versions, chat, code view. `sizing.ts` picks model sizes from the device's memory |
| `python/neuronyard/` | the harness (`runner.py`), the chat server (`ask.py`), devices, the contract and the templates |
| `python/test_templates.py` | checks every template against the harness |
| `scripts/` | the UI test, design screenshots, the Desktop shortcut and the icon generator |

## Development

```powershell
npm.cmd run dev          # the app with hot reload
npm.cmd run typecheck    # TypeScript check
npm.cmd run preview:ui   # just the UI in a browser, with sample data (no Electron or Python needed)
```

`preview:ui` serves the UI at http://localhost:5199 with fake data from `src/renderer/src/dev/mock.ts`. Add
these to the URL to preview other states:

- `?live` for a simulated training run;
- `?empty` for the first-run screen, or `?setup` for the install screen;
- `?vram=4`, `?vram=24` or `?gpu=none` to see how model sizes change on other hardware.

`node scripts/design-shots.mjs <out folder> "/|home"` saves full-size screenshots of it with Microsoft Edge.

### Tests

```powershell
# every template: smoke test plus a 300-step training run
.venv\Scripts\python.exe python\test_templates.py .uitest\templates --train 300

# drive the real app with Playwright (screenshots go to <work folder>\screenshots)
node scripts\ui-test.mjs .uitest\run1 train <an AI folder>     # train the next version, chat, compare
node scripts\ui-test.mjs .uitest\run2 resume <an AI folder>    # start, Stop & save partway, then Resume
```

The UI test gives the app its own settings folder, so your real list of AIs is untouched. It does add
versions to the AI folder you give it, so point it at a copy.

## Troubleshooting

- **The window stays blank.** Electron is pinned to version 44 because Electron 45 failed to load any
  page on the development machine. Keep the pinned version.
- **`npm.cmd install` finished but Electron is missing.** npm 11 skips install scripts until you approve
  them. The `postinstall` script downloads Electron anyway; if it didn't run, run
  `node node_modules/electron/install.js`.
- **Fine-tuning crashes on `model.train()` with a Triton error.** Hugging Face "hub kernels" need Triton,
  which has no Windows build. The harness turns them off (`USE_HUB_KERNELS=NO`); keep that if you change
  the harness.
- **"CUDA is not available" or training runs on the CPU.** Update your NVIDIA driver, then reinstall
  PyTorch with the `--index-url https://download.pytorch.org/whl/cu128` command above.
- **"Out of memory" during training.** Pick a smaller size or a lower batch size, and close games or other
  GPU-heavy programs. The memory bar in the wizard shows how much other programs are using. The run saves
  a checkpoint before it stops, so you can resume after freeing memory.
- **Stop seems stuck.** Stopping saves a checkpoint first, which can take a little while for big models.
  After 15 seconds the button becomes **Force stop**, which ends the run straight away (keeping the last
  checkpoint).
- **A version says "failed" with a Resume button.** It crashed but saved a checkpoint; **Resume** continues
  from there with the settings it started with.
