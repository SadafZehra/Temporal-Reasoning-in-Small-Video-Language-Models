# Do Small Video-Language Models See Time? SFT vs RL on Synthetic Temporal Clips

A small, controlled study of whether a 256M-parameter video-language model (SmolVLM2) actually uses the order of video frames, and how that changes after supervised fine-tuning (SFT) or reinforcement learning (RL) with a program-checked reward. The study runs in one Colab notebook on a single T4 GPU.

**Status:** pilot. One seed, 60 test clips per task per split, synthetic data only. Treat the numbers as indicative, not as an established ranking.

## Question

If a model's accuracy on a temporal task goes up after training, did it learn to use time, or did it learn a shortcut? Each result is read against three controls: chance level, frame-shuffled clips, and single-frame clips.

## Setup

| Item | Choice |
|---|---|
| Model | `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` (256.5M parameters) |
| Clip | 8 frames, 128 px, drawn in code (the processor upsamples to 512 px; image splitting off, 64 tokens per frame) |
| Adaptation | LoRA, r = 16, language model only (210 modules, 4.88M trainable parameters; vision tower untouched) |
| SFT | answer-token cross-entropy, 2 epochs, batch 8, lr 2e-4, with 100, 500 and 2,000 labelled clips |
| RL | GRPO-style, reward 1 if the answer is exactly right else 0, no KL penalty; 150 steps, 8 prompts per step, 4 samples per prompt, lr 5e-5, started from the base model |
| In-context baseline | 1, 2 and 4 example clips in the prompt |
| Seeds | 1 (seed 0) |
| Test size | 60 clips per task per split |

### Tasks (the answer depends on frame order)

| Task | What happens | Answer | Chance |
|---|---|---|---|
| `direction` | one shape moves in a straight line | left / right / up / down | 25% |
| `color_order` | one shape changes colour once | did it change from A to B? yes / no | 50% |
| `appear_order` | two shapes appear one after the other | which shape appeared first | 50% |
| `speed_change` | one shape moves while speeding up or slowing down | faster / slower | 50% |

Average chance over the four tasks is 43.75%.

### Held-out splits

Unseen shapes (diamond, hexagon), unseen colours (purple, orange, cyan), unseen timing and speed (longer motion, 1-frame gaps, colour change at the very start or end), and unseen question wording.

### Controls

- **normal**: frames in order
- **shuffle**: frames randomly permuted
- **single**: one random frame only
- **reliance** = accuracy(normal) minus accuracy(shuffle). A model that ignores time scores about 0.

## Results (in-distribution, mean over 4 tasks)

| Method | Normal | Shuffle | Single | Reliance |
|---|---|---|---|---|
| zero-shot | 42.9% | 44.2% | 40.4% | -1.2 |
| in-context, k = 1 | 41.7% | 43.3% | n/a | -1.7 |
| in-context, k = 2 | 44.2% | 40.4% | n/a | +3.7 |
| in-context, k = 4 | 48.8% | 43.8% | n/a | +5.0 |
| SFT, 100 clips | 47.9% | 47.9% | 44.6% | 0.0 |
| SFT, 500 clips | 61.7% | 58.3% | 46.7% | +3.3 |
| **SFT, 2,000 clips** | **70.8%** | 52.9% | 45.4% | **+17.9** |
| RL from base (150 steps) | 57.9% | 55.8% | 47.1% | +2.1 |

### Per task (in-distribution, normal clips)

| Method | appear_order | color_order | direction | speed_change |
|---|---|---|---|---|
| zero-shot | 56.7% | 45.0% | 26.7% | 43.3% |
| SFT, 500 clips | 98.3% | 60.0% | 30.0% | 58.3% |
| SFT, 2,000 clips | 100% | 100% | 26.7% | 56.7% |
| RL from base | 83.3% | 68.3% | 23.3% | 56.7% |

### Held-out splits (normal clips, mean over 4 tasks)

| Method | id | unseen shape | unseen colour | unseen timing | unseen wording |
|---|---|---|---|---|---|
| zero-shot | 42.9% | 45.8% | 43.8% | 45.4% | 30.0% |
| SFT, 100 clips | 47.9% | 49.6% | 45.8% | 40.0% | 41.2% |
| SFT, 500 clips | 61.7% | 52.5% | 58.3% | 54.2% | 46.2% |
| SFT, 2,000 clips | 70.8% | 67.9% | 63.8% | 70.4% | 56.7% |
| RL from base | 57.9% | 50.8% | 53.8% | 49.6% | 43.3% |

## Findings

1. **The base model starts at chance.** Zero-shot accuracy is 42.9% against 43.75% chance, and shuffling or dropping frames changes nothing. It does not use temporal order on these tasks.
2. **In-context examples help little.** Four examples reach 48.8%, with a small reliance of 5 points.
3. **SFT with enough data learns to use order.** With 2,000 clips accuracy is 70.8% and shuffling frames costs 18 points. Colour order and appearance order are solved in-distribution.
4. **RL with a reward only reaches 57.9% and barely depends on order.** Shuffling costs only 2 points, so most of the gain looks like a shortcut and not temporal reasoning. Mean training reward stayed around 0.4 to 0.5 across the 150 steps, and generalisation to held-out splits is weaker than SFT-2000.
5. **Direction is not learned by any method.** `direction` stays near its 25% chance level for every method, including SFT-2000.
6. **SFT-2000 generalises better than RL** on all four held-out splits, but the gap between nearby methods should not be trusted yet (see limitations).

## Limitations

- One seed. Differences between nearby methods (for example SFT-500 against RL) are within noise. Set `SEEDS = [0, 1, 2]` before claiming an ordering.
- 60 test clips per task per split gives wide confidence intervals.
- RL uses a short budget (150 steps) with 4 samples per prompt, and was run from the base model only. RL from a small SFT adapter is supported by the code (`RL_INITS = ["sft_small"]`) but was not run.
- Synthetic clips with simple shapes. This says nothing about real-world video.
- The ICL rows were evaluated on the in-distribution split only.

## How to run

1. Open `Temporal_VLM_SFT_vs_RL.ipynb` in Google Colab and select a **T4 GPU** runtime.
2. Run the install cell (`transformers==5.26.0`, `peft==0.22.0`, `accelerate`, `num2words`). If Colab asks for a restart, restart and continue from the next cell.
3. Keep `SMOKE = True` for a quick pipeline check, then set `SMOKE = False` for the full run.
4. Run all cells. Results are written to `results/` and zipped at the end.

Rough timing on a T4 for the settings above: zero-shot evaluation about 15 minutes, SFT-2000 about 45 minutes of training, RL about 27 minutes of training, with each evaluation taking 10 to 15 minutes.

If you hit out-of-memory errors, lower `EVAL_IMG_BUDGET` (maximum images per evaluation batch). Use the 500M model (`SmolVLM2-500M-Video-Instruct`) by changing `MODEL_ID`.

## Outputs

- `results/results.csv`: every accuracy by method, split, mode and seed
- `results/example_clips.png`: one clip per task
- `results/adapters/`: saved LoRA adapters for each SFT size and RL
- `results/rl_logs.json`: RL reward curves



## Acknowledgements

Model: SmolVLM2 by Hugging Face. Libraries: Transformers, PEFT, PyTorch.
