# GPU Training Telegram Notifier

Texts you on Telegram about your model training on an NVIDIA GPU, so you don't have to keep checking on it.

You get a message when:

- **Monitoring starts**, which also confirms your Telegram setup works
- **Training finishes**, with duration, average GPU usage, peak VRAM, max temperature and final loss, plus a chart if matplotlib is installed
- **Training fails**, with the exit code and the last lines of output (only with `--run`)
- **Something needs attention:** CUDA out of memory, a CUDA error, NaN loss (these three only with `--run`), the GPU sitting idle while the process is still alive, or the GPU running hot
- **Status updates** arrive every 30 minutes while training runs

Needs Python 3.10+ and an NVIDIA GPU with its driver installed. Tested on Windows 11; Linux is supported too.

## Setup

1. Install the requirements:

   ```bash
   pip install -r requirements.txt
   ```

   `nvidia-smi` comes with the NVIDIA driver. matplotlib is optional and only adds the chart.

2. Create a Telegram bot: message [@BotFather](https://t.me/BotFather), send `/newbot` and copy the token.
3. Send your new bot any message, then open `https://api.telegram.org/bot<token>/getUpdates` in a browser and copy the number from `"chat": {"id": ...}`.
4. Copy `.env.example` to `.env` and fill it in:

   ```
   BOT_TOKEN=123456789:your-token
   CHAT_ID=987654321
   ```

   `.env` is ignored by git. You can also set `BOT_TOKEN` and `CHAT_ID` as environment variables, which take priority over `.env`.

## Usage

Pick one of three ways to choose what to monitor.

**Start the training through the monitor (recommended).** You get output parsing, failure details and the exit code. Put `--run` last; everything after it is your command.

```bash
python monitor_training.py --run train.py --epochs 3
python monitor_training.py --run accelerate launch train.py
```

Your script's output still shows in the terminal and is also saved to `training_output.log`.

**Attach to training that's already running:**

```bash
python monitor_training.py --auto          # finds the Python process using the GPU
python monitor_training.py --pid 12345     # or give the PID yourself
```

In this mode the monitor can see when the process ends, but not its output or whether it succeeded.

**Jupyter notebooks** keep their process alive after training, so add `--finish-on-idle` to count a long idle GPU as the end:

```bash
python monitor_training.py --auto --finish-on-idle --idle-minutes 10
```

### Options

| Option | Default | What it does |
|---|---|---|
| `--gpu INDEX` | `0` | Which GPU to watch |
| `--interval SEC` | `5` | Seconds between checks |
| `--log-every SEC` | `30` | Seconds between status lines in the terminal |
| `--idle-threshold PCT` | `10` | GPU usage below this counts as idle |
| `--idle-minutes MIN` | `5` | Warn once the GPU has been idle this long |
| `--finish-on-idle` | off | Treat a long idle GPU as the end of training (not with `--run`) |
| `--status-every MIN` | `30` | Minutes between Telegram status updates, `0` for none |
| `--max-temp C` | `85` | Warn at this GPU temperature, at most every 15 minutes; `0` for no warnings |
| `--shutdown-when-done` | off | Shut the PC down 5 minutes after training ends, but not after a failure. Cancel with `shutdown /a` on Windows or `shutdown -c` on Linux (where the monitor needs to run as root for this) |
| `--output DIR` | `monitor_output` | Where run folders are written |
| `--no-telegram` | off | Only log locally |
| `--no-sound` | off | No beep at the end (Windows) |

Idle detection looks at the training process's own GPU usage (from `nvidia-smi pmon`), so games, the desktop or other apps on the same GPU don't hide it. If your driver doesn't report per-process usage, it falls back to whole-card usage. An idle GPU on its own doesn't end monitoring, because training often pauses the GPU for evaluation, checkpoints or data loading. You get one warning per idle stretch, and monitoring continues until the process exits.

### Output

Each run gets its own folder, such as `monitor_output/20260917_181500/`:

| File | Contents |
|---|---|
| `monitor.log` | Everything the monitor logged |
| `gpu_samples.csv` | One row per check: GPU usage (training process and whole card), VRAM, temperature, power, latest loss and epoch |
| `training_output.log` | Your script's output (`--run` only) |
| `summary.png` | GPU usage, VRAM, temperature and loss over time (needs matplotlib) |

## Try it

`example_training.py` is a small GPU workload that prints Hugging Face-style log lines:

```bash
python monitor_training.py --run example_training.py --duration 60
python monitor_training.py --run example_training.py --duration 30 --fail oom
```

## Troubleshooting

- **No Telegram messages:** the terminal shows why at startup. `401`/`404` means the token is wrong or was revoked. `chat not found` means the chat ID is wrong, or you haven't messaged the bot yet.
- **An old token is still used after editing `.env`:** a `BOT_TOKEN` or `CHAT_ID` environment variable takes priority. Update or delete it, then open a new terminal.
- **`--auto` finds nothing:** make sure training has started using the GPU (the model is loaded), or pass `--pid`. On Windows, find the PID with `tasklist /FI "IMAGENAME eq python.exe"`.
- **No GPU stats:** run `nvidia-smi` in a terminal. If that fails, reinstall the NVIDIA driver. Monitoring the process still works without it.
- **A value shows as missing:** many laptop GPUs don't report power draw, so it's left blank.

## Security

Never commit your bot token. It belongs in `.env`, which git ignores. If a token has ever been pushed or shared, send `/revoke` to @BotFather to get a new one. Deleting the file afterwards isn't enough, because the token stays in the git history.

## Development

The tests don't need a GPU or a Telegram bot. GitHub Actions runs them on Windows and Linux for every push.

```bash
python -m unittest discover -s tests -t .
```

## License

MIT, see [LICENSE](LICENSE).
