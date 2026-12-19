# Egyptian Dialect Agent

Egyptian Dialect Voice Agent: faster-whisper hears the question, a Jais-3-7B agent loop with three tools answers, and tiny-voca speaks it back, fully local and CPU-only. Twenty Egyptian prompts scored by a deterministic rubric, a four-case tool-use check, and one measured spoken turn from a real recording.

**Live demo:** https://elsayedelmandoh-egyptian-dialect-agent-demo.static.hf.space - the six recorded turns with the transcript, the tool calls and the timings for each one, and the three tools running in the browser.

## Demo

Also on YouTube: [egyptian-dialect-agent: a fully local voice agent for Egyptian Arabic](https://youtu.be/V9nLXSnrWog).

Kaggle notebook: [egyptian_dialect_agent_pipeline](https://www.kaggle.com/code/elsayedelmandoh/egyptian-dialect-agent-pipeline) - the pipeline run end to end on Kaggle.

Weights & Biases: [egyptian-dialect-agent-pipeline](https://forge.coreweave.com/wandb/elsayedelmandoh7/egyptian-dialect-agent-pipeline) - the logged run of this notebook, [version 13](https://forge.coreweave.com/wandb/elsayedelmandoh7/egyptian-dialect-agent-pipeline/runs/xglyjman).

## Table of Contents
* [Demo](#demo)
* [Overview](#overview)
* [Key Features](#key-features)
* [How it works](#how-it-works)
  - [What one turn looks like](#what-one-turn-looks-like)
  - [The two brains](#the-two-brains)
  - [Speech in](#speech-in)
  - [The agent loop and its tools](#the-agent-loop-and-its-tools)
  - [Speech out, and its credits](#speech-out-and-its-credits)
* [Results](#results)
  - [Evaluation](#evaluation)
  - [One spoken turn, stage by stage](#one-spoken-turn-stage-by-stage)
  - [Latency, honestly](#latency-honestly)
  - [Screenshots](#screenshots)
  - [Demo: one real run](#demo-one-real-run)
  - [Hear it: the recorded turns](#hear-it-the-recorded-turns)
* [Setup](#setup)
  - [0. Prerequisites](#0-prerequisites)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Create the Environment](#2-create-the-environment)
  - [3. The TTS Component](#3-the-tts-component)
  - [4. Usage](#4-usage)
* [Testing](#testing)
* [Project Structure](#project-structure)
* [Contributing](#contributing)
* [License](#license)
* [Author](#author)

## Overview
* **Problem:** an Arabic model that answers in fluent MSA can still miss what an Egyptian actually said. Proverb, slang, an Arabizi message written in Latin letters, a question that needs a calculator or a place lookup: these are the everyday cases that decide whether a model is usable in Egypt, and they are invisible in MSA benchmarks. A voice assistant makes it harder again, because the model has to hold a dialect conversation on top of hearing and speaking it.
* **Goal:** one small agent you can run yourself, with no API key and no cloud, that hears an Egyptian Arabic question, decides whether it needs a tool, and answers out loud in dialect.
* **Solution:** faster-whisper `small` on the CPU turns the recording into text. An agent loop hands that text to a 7B Jais 3 model with three local tools (calculator, clock, place lookup) and lets it call one before answering. The tiny-voca TTS reads the answer back. Every stage is timed on its own, and the same twenty Egyptian cases plus a tool-use check run against two brains behind the same interface, Jais-3-7B on the CPU and Karnak-6B on a T4.
* **Results:** On a 2 vCPU Colab box with no GPU, Jais-3-7B scores 59.2% across the twenty Egyptian cases and passes 9 of 12 tool checks, and one spoken turn that carries a real answer costs about 134 seconds: 8.2 s to hear the question, 121 s to answer it, 4.8 s to say the answer. The full stage-by-stage numbers are in [Results](#results).
* **Status:** the agent, the two brains, the voice layer, the twenty cases and the tool check are built and covered by 26 pytest tests. The Jais and voice numbers in [Results](#results) were produced on a free Colab CPU runtime on 2026-12-07 with greedy decoding and `max_new_tokens=320`, one model at a time, and re-running the notebooks reproduces them.

## Key Features
* **Voice in and out, all local:** faster-whisper for speech, tiny-voca for speech, no API key, no network at inference time. The only download is the model weights.
* **Two brains, one interface:** Jais-3-7B on the CPU and Karnak-6B on a T4 run the same loop, the same twenty cases and the same tool check.
* **Tools with a plain-text contract:** calculator, clock and a local place lookup, so the agent can do arithmetic and admit when it does not know a place instead of inventing one.
* **Deterministic scoring:** every check is a string test over folded Arabic, and the full text of every answer is saved next to its score, so a check that looks wrong can be read and fixed.
* **Every stage timed:** seconds per case, tokens per second, ASR real-time factor, TTS real-time factor, and the end-to-end time of one spoken turn.
* **Tests without a model:** 26 pytest tests cover the prompt format, the tool parser, the tool scoring, the folding and the rubric, so the pipeline can be checked with nothing downloaded.

## How it works
### What one turn looks like
```
real Egyptian audio  ->  faster-whisper small (CPU, int8)  ->  text
text                 ->  Jais 3 agent loop, up to 3 tool steps  ->  answer text
answer text          ->  tiny-voca TTS (CPU)  ->  spoken answer
```

The tools are the calculator, the clock and a local place file. A tool result goes back into the same conversation, and the model answers from it in two lines. When a tool says it found nothing, the prompt tells the model to say it does not know instead of inventing an answer.

### The two brains
The loop does not care which model answers. It needs one method, `reply(messages, max_tokens)`, and the rest of the agent is unchanged, so the same twenty cases and the same tool check run against both models with the same prompts and the same rubric.

| Brain | Hugging Face | Parameters | Runs on | Why it is here |
| --- | --- | --- | --- | --- |
| Jais-3-7B | `IFM/Jais-3-7B-GGUF` (Q4_K_M) | 7B | CPU, llama.cpp | The default brain: a 7B model that fits a free CPU box and holds Egyptian dialect |
| Karnak-6B | `Applied-Innovation-Center/Karnak-6B-v1.0` | 5.94B | T4 GPU, transformers, 4-bit | The Egyptian national model, kept as the documented alternative |

Jais-3-7B is the documented default brain. It is the brain that runs on a CPU with no GPU at all, and it is the one measured end to end here. Karnak-6B sits behind the same interface for a T4 run: same prompts, same twenty cases, same rubric, its own notebook, and nothing in the loop changes between them.

Both brains use greedy decoding, `max_new_tokens=320` per step, and the same system prompt. Jais runs with its thinking block closed up front (`--no-think`): the renderer opens the assistant turn with Jais's thinking marker and closes it again, so the model answers instead of reasoning. Left open, even at `reasoning_effort=low` the 7B model spent all 320 tokens on English analysis and never reached an answer, which took 166 seconds for one case and returned no dialect reply. The switch is in `agent/prompt.py` and the flag is on every entry point.

### Speech in
`voice/asr.py` wraps faster-whisper `small` on the CPU with `compute_type="int8"` and `beam_size=1`. The model loads once and is reused for every turn. `transcribe` returns the text plus what it cost: seconds, the audio duration, and the real-time factor.

### The agent loop and its tools
`agent/loop.py` runs one turn: system prompt, question, then up to three tool steps. The tool contract is plain text, so it works with any model that can follow an instruction:

```json
<tool>{"name": "calc", "arguments": {"expression": "35-12"}}</tool>
```

After each tool result the model is asked to answer the original question in two lines. If the step budget runs out while the model still wants a tool, it gets one more turn with tools switched off, so a turn always ends in an answer. `parse_tool_call` accepts the call with or without the tags, because models drop them.

The three tools in `agent/tools.py` are local and deterministic, so any transcript in this README can be reproduced from the repo alone:

| Tool | What it does | Argument |
| --- | --- | --- |
| `calc` | Evaluates an arithmetic expression, including Arabic-Indic digits | `expression` |
| `now` | Current date and time in Cairo | none |
| `lookup_place` | Looks a place up in `data/places.json`, and says so when it is not there | `name` |

### Speech out, and its credits
`voice/tts.py` imports the tiny-voca engine from its own repo and calls it as a component. Nothing is copied here: set `TINY_VOCA_REPO` to a clone of `egyptian-tts-tiny-voca`, or keep the two repos side by side.

* model: https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching
* dataset: https://huggingface.co/datasets/oddadmix/tiny-voca-arabic-code-switching-dataset
* demo space: https://huggingface.co/spaces/oddadmix/tiny-voca-arabic-code-switching
* author: Ahmed Wasfy (oddadmix), post: https://ae.linkedin.com/posts/ahmedwasfy_arabicai-tts-speechsynthesis-activity-7534248754854506496-fdWi

The TTS is Apache-2.0, 4.54M parameters, 24 kHz output. Credit for the model, the dataset and the demo goes to Ahmed Wasfy.

The recording used for the spoken turn is row 0 of the `train` split of [marioraafat10/arzen-clean](https://huggingface.co/datasets/marioraafat10/arzen-clean), a real human Egyptian Arabic clip under CC-BY-SA-4.0. The notebook fetches it at run time and does not redistribute it. Its transcript is "Okay و ف في ال weekends بتعملي ايه يوم اجازة؟", 4.51 seconds long.

## Results
Everything below was measured, not estimated. The agent numbers come from `notebooks/cpu_agent_run.ipynb` (Jais, CPU) and `notebooks/karnak_baseline.ipynb` (Karnak, T4), the voice numbers from `notebooks/cpu_voice_measure.ipynb`. Every run writes its own JSON next to its output.

### Evaluation
Twenty prompts across six categories: dialect, Arabizi, instruction, culture, register and honesty. Every answer is scored by a deterministic rubric, a set of string checks over folded Arabic, so no judge model and no seed are involved. The score is the share of checks the final answer passes.

| Brain | Overall | Dialect | Arabizi | Instruction | Culture | Register | Honesty | Seconds per case | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Jais-3-7B (CPU) | 59.2% | 50% | 50% | 50% | 100% | 77.8% | 0% | 32.9 | 1.73 |
| Karnak-6B (T4 GPU) | 81.2% | 80% | 72.9% | 91.7% | 66.7% | 88.9% | 100% | 13.0 | 2.44 |

The Karnak rows need a GPU: Karnak-6B runs in 4-bit through transformers on a free Colab T4, and it does not fit a CPU box. The Jais rows are the CPU-only ones, and Jais stays the default brain for that reason.

Karnak-6B on the T4 loads its 4-bit weights in 163.2 s and runs the twenty cases in 259.9 s.

Two things the measurement itself found. First, the thinking block: with it open the model spent the whole 320-token budget on English analysis and never reached an answer, 166.6 s for the first case and no dialect reply, so the renderer now closes the block up front. Second, Jais occasionally fills the answer slot with a canned English line, "No response received within 3 seconds.", instead of answering; the voice loop catches that and asks once more rather than speaking it back.

Four questions that cannot be answered without a tool: a sum, today's date, a place that is in the file, and a place that is not. Three checks per case, twelve in total: did it call the right tool, with an argument that names the right thing, and did the answer use the result.

| Brain | Checks passed | Tool called | Argument right | Answer used the result |
| --- | --- | --- | --- | --- |
| Jais-3-7B (CPU) | 9/12 (75%) | 3/4 | 3/4 | 3/4 |
| Karnak-6B (T4 GPU) | 4/12 (33.3%) | 0/4 | 1/4 | 3/4 |

On the tool check the two brains fail differently. Jais calls the tool three times out of four and answers from the result. Karnak writes the call into its reply as text, `<tool name="calc" ...>`, so the loop never sees a call and counts it as zero, while three of its four answers still land on the right number.

### One spoken turn, stage by stage
| Stage | What ran | Time | Rate |
| --- | --- | --- | --- |
| Speech in | faster-whisper `small`, int8, 2 threads | 8.19 s for 4.51 s of audio (three passes: 7.34 / 8.19 / 6.70 s) | real-time factor 0.55 |
| Agent | Jais-3-7B Q4_K_M through llama.cpp, 2 threads | 121.2 s for a 60-token answer | 0.50 tokens/s |
| Speech out | tiny-voca on the CPU | 4.84 s for 19.74 s of speech, first audio at 4.15 s | 4.08x faster than real time |
| Load, once per session | TTS 18.44 s, ASR 12.39 s, brain 30.15 s | 60.98 s cold | |


One full spoken turn on that box is the three stages added up: 8.2 s + 121.2 s + 4.8 s = about 134 s to answer a 4.51 s question, roughly thirty times the length of the question. The end-to-end run finished in 22.82 s, but the brain put its canned "No response received within 3 seconds." line in the answer slot, so that number is the pipeline moving with no real answer inside it, not a conversation. The whole summary of the run is committed at `results/voice_turn_cpu.json`. The straight answer: this is not a real-time conversation on two CPU cores, and the agent is the reason.

One dependency note worth keeping: faster-whisper passes `metadata_errors=` to PyAV's `open()`, and PyAV 14 dropped that argument, so a current `av` (19 on Colab) kills the audio decode with a `TypeError`. The voice stack pins `av<14` in `requirements-voice.txt`, and the notebook installs the same pin.

### Latency, honestly
A spoken turn is not real-time on a CPU, and the bottleneck is the brain, not the audio. Hearing a 4.51 s question takes 8.2 s (faster-whisper `small`, int8, real-time factor 0.55) and speaking a 19.74 s answer takes 4.8 s (tiny-voca, 4.1x faster than real time). The agent in the middle took 121.2 s for a 60-token answer at 0.50 tokens per second, which is 90% of the turn. Everything around the model is fast enough for a conversation; a 7B model on two CPU cores is not.

### Screenshots

A real agent turn on the CPU box, from `notebooks/cpu_agent_run.ipynb`: the question in Egyptian Arabic, the tool call the model chose, and the answer it wrote from the tool result.

![A real agent turn: question, tool call and dialect answer](docs/screenshots/agent-turn.png)

### Demo: one real run

`notebooks/cpu_voice_measure.ipynb`, run on a free Colab box with two CPU cores on 2026-12-07, is the whole voice loop in one place:

1. It installs the voice stack and clones this repo and the `egyptian-tts-tiny-voca` component.
2. It downloads the Jais-3-7B GGUF and fetches row 0 of the `train` split of `marioraafat10/arzen-clean`, a real Egyptian Arabic recording, then decodes it to 16 kHz mono.
3. It loads the three components one at a time and prints what each load cost.
4. It transcribes the clip three times, runs the agent on what it heard, and speaks the answer.
5. It finishes with one full spoken turn timed end to end and writes the whole summary to `voice_run.json`.

The stage-by-stage numbers that run produced are in the table above, and the run's own summary is committed at [`results/voice_turn_cpu.json`](results/voice_turn_cpu.json).

### Hear it: the recorded turns

Eight turns were recorded on a free Colab box with two CPU cores on 2026-12-07, and every clip in `samples/` is one of them, kept as it came out. Each clip is a full turn: the recorded question from `marioraafat10/arzen-clean`, a 0.4 s pause, then the answer the agent spoke. GitHub does not play audio inline, so a link opens or downloads the wav file.

The turn that came out clean is [samples/05_favorite_film.wav](samples/05_favorite_film.wav), 14.6 s:

* **Asked**, the dataset transcript: طيب أكتر فيلم بتحبيه؟
* **Heard**, faster-whisper `small` on the CPU: أكثر فيلم بتحبي
* **Answered**: أنا مش بحب أفلام معينة، بس لو لازم أختار، هختار فيلم فيه قصة حلوة وممثلين شاطرين. إيه رأيك إنت؟
* **Timings**: speech in 8.0 s for 4.92 s of audio, agent 56.9 s, speech out 2.84 s for 9.24 s of speech, 68.5 s for the whole turn. The model also fired a stray `calc("0")` call on the way, and the answer ignored it.

The other five are next to it: `01_weekends.wav`, `02_music.wav`, `04_best_place.wav`, `06_daily_routine.wav` and `08_travel_abroad.wav`. `samples/manifest.json` records every clip's dataset transcript, what the ASR heard, the answer, the tool calls and the stage timings. The numbering has gaps because eight turns were recorded and two were dropped: in 03 and 07 the model leaked its English thinking into the answer slot, and the TTS read that aloud, so those clips were left out rather than published.

**What the failures look like.** The ASR mishears English words inside Egyptian Arabic, and the agent then answers what it heard rather than what was said. The clearest case is the "weekends" question: "Okay و ف في ال weekends بتعملي ايه يوم اجازة؟" comes out of faster-whisper as "و في الوكانت تعمل ايه و يوم اجازة", and the agent answers the word it does not know instead of the question. That is `01_weekends.wav`, unchanged. The 7B model sometimes leaks its English thinking into the answer slot, and the TTS reads it aloud.

The clips carry CC-BY-SA-4.0 dataset audio next to this repo's own output, so the clips are CC-BY-SA-4.0 while the code stays MIT.

## Setup
### 0. Prerequisites

Before running this project, ensure you have the following installed:
* [Git](https://git-scm.com/)
* Python 3.10 or newer
* `ffmpeg` on the PATH for the audio in the notebooks
* [uv](https://docs.astral.sh/uv/) (or plain `pip`)

**Requirements:** the voice pipeline and the default Jais brain run on a CPU with 2 cores and 12 GB of RAM: the GGUF is 5.59 GB and the quantized weights stay in memory. The Karnak brain needs a GPU with 8 GB or more, which is what a free Colab T4 gives you. Disk: about 6 GB for the Jais GGUF, about 6 GB for the Karnak weights, and 500 MB for the Whisper and TTS models.

### 1. Clone the Repository
```bash
git clone https://github.com/elsayedelmandoh/egyptian-dialect-agent
cd egyptian-dialect-agent
```

### 2. Create the Environment
```bash
uv sync --extra voice
```
Without uv:
```bash
pip install -r requirements.txt -r requirements-voice.txt
```
For the Karnak brain on a GPU box, add the baseline line:
```bash
pip install -r requirements-baseline.txt
```
On a CPU-only Colab box, force the prebuilt llama.cpp wheel instead of compiling it:
```bash
pip install -q llama-cpp-python --only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

### 3. The TTS Component

The speech output lives in its own repo and is called, not copied:
```bash
git clone https://github.com/elsayedelmandoh/egyptian-tts-tiny-voca ../egyptian-tts-tiny-voca
export TINY_VOCA_REPO=../egyptian-tts-tiny-voca
```

### 4. Usage

Download the Jais GGUF once (about 5.6 GB):
```bash
mkdir -p models && curl -L -o models/Jais-3-7B-Q4_K_M.gguf \
  https://huggingface.co/IFM/Jais-3-7B-GGUF/resolve/main/Jais-3-7B-Q4_K_M.gguf
```

Ask one question in the terminal:
```bash
python -m agent.chat --brain jais --model models/Jais-3-7B-Q4_K_M.gguf "معايا ٣٥ جنيه وصرفت ١٢ جنيه، فاضل معايا كام؟"
```

Run the twenty cases and the tool check:
```bash
python -m agent.run --brain jais --model models/Jais-3-7B-Q4_K_M.gguf --summary-json --out jais_agent.json
python -m agent.toolcheck --brain jais --model models/Jais-3-7B-Q4_K_M.gguf --json --out jais_toolcheck.json
```

The other brain, on a GPU box:
```bash
python -m agent.run --brain karnak --summary-json --out karnak_agent.json
python -m agent.toolcheck --brain karnak --json --out karnak_toolcheck.json
```

One spoken turn, audio in and audio out:
```bash
python -m voice.demo --wav question.wav --out answer.wav
```

Flags: `--brain jais|karnak` picks the model, `--model` is the GGUF path for Jais, `--no-think` closes the Jais thinking block so the answer gets the whole token budget, `--effort low|medium|high` sets the thinking marker when it is left open, `--max-tokens` (default 320), `--limit` shortens the case list, `--out` writes the full run JSON, `--summary-json` prints the summary as one line.

The notebooks are the recorded runs:
* [notebooks/cpu_agent_run.ipynb](notebooks/cpu_agent_run.ipynb): the twenty cases and the tool check on a CPU box with Jais.
* [notebooks/cpu_voice_measure.ipynb](notebooks/cpu_voice_measure.ipynb): the ASR, agent and TTS stages measured one at a time, then one full spoken turn on a real Egyptian recording.
* [notebooks/karnak_baseline.ipynb](notebooks/karnak_baseline.ipynb): the same two commands against Karnak-6B on a T4.
* [notebooks/cpu_speed_check.ipynb](notebooks/cpu_speed_check.ipynb): how fast the 7B GGUF generates on a CPU box before anything else was built on it.

## Testing

26 pytest tests run with no model, no GPU and nothing downloaded: the Jais prompt
format, the tool parser, the three tools, the canned-answer retry, the rubric
folding and the tool scoring. Install the dev extra and run them:

```bash
uv sync --extra dev
uv run pytest
```

With plain pip, `pip install pytest` and then `pytest` from the repo root. CI runs
the same suite on every push and pull request (`.github/workflows/tests.yml`).

## Project Structure
```
agent/brains.py      the two brains behind one reply() interface, and build_brain()
agent/prompt.py      the Jais 3 chat format, the system prompt, the thinking split
agent/loop.py        one agent turn: question, tool calls, dialect answer
agent/tools.py       calc, now and lookup_place, all local
agent/run.py         the twenty cases, scored with the shared rubric
agent/toolcheck.py   the four-case tool-use check
agent/chat.py        one question from the command line
voice/asr.py         faster-whisper small on the CPU, timed
voice/tts.py         the tiny-voca component, imported from its own repo
voice/turn.py        one spoken turn, every stage timed
voice/demo.py        the spoken-turn CLI
eval/score.py        folding and the rubric check types
eval/tool_score.py   the three tool-use checks
eval/cases.py        case loading and validation
data/cases.jsonl     the twenty cases and their checks
data/tool_cases.jsonl  the four tool-use cases
data/places.json     the local place file behind lookup_place
notebooks/           the four recorded runs
tests/               pytest tests for the prompt, the loop, the tools and the rubric
```

## Contributing
Contributions are welcome! If you'd like to improve this project, please follow these steps:
1. Fork the repository.
2. Create a branch for your feature or bug fix (git checkout -b feature/my-new-feature).
3. Commit your changes with clear messages (git commit -m 'add some feature').
4. Push to your fork (git push origin feature/my-new-feature)
5. Open a pull request.

A new case needs a prompt, a category, a script and checks that a correct answer would pass: add it to `data/cases.jsonl` and run `pytest`. A new tool needs an entry in `TOOLS`, a line in the system prompt, and a case in `data/tool_cases.jsonl`.

## License
MIT, copyright Elsayed Elmandoh 2026. The full text is in [LICENSE](LICENSE). Jais 3 and Karnak-6B keep their own licenses, and nothing here redistributes their weights. The TTS is Apache-2.0 and the recording is CC-BY-SA-4.0; both are credited above.

## Author
Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
