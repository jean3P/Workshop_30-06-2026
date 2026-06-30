# Wan2.2-S2V Audio Conditioning — Workshop Container

**ML Systems Workshop · Université de Neuchâtel · July 2026**

This workshop opens up the audio path of Wan2.2-S2V. You'll implement the
Wav2Vec → audio-token pipeline yourself, then generate an audio-conditioned
video using the full **Wan2.2-S2V-14B** model on your GPU.

Everything runs inside a Docker container so we don't debug dependencies
in the room.

---

## What you need

| | |
|---|---|
| **GPU**       | NVIDIA, ≥ 24 GB VRAM (for 480P generation) |
| **Driver**    | NVIDIA driver supporting CUDA 13.0 (≥ 580.xx). Check with `nvidia-smi`. |
| **OS**        | Linux (Ubuntu 22.04 / 24.04 / 26.04 tested) |
| **Disk**      | ~40 GB free (model + Docker image + build cache) |
| **Network**   | A few GB of downloads in advance — don't do this in the workshop room |

You do **not** need:

- Conda, venv, or a pre-installed Python — the container has its own
- CUDA toolkit on the host — the container ships its own CUDA libraries
- A custom flash-attn build — the image installs a prebuilt cu130 wheel
  (no 30-min compile)

---

## The workshop files

You should have received **six** files. Drop them all into one directory:

| File | Purpose |
|---|---|
| `README.md` | This file |
| `Dockerfile` | Image definition (Python 3.11 + torch 2.11 + Wan2.2 + flash-attn wheel) |
| `.dockerignore` | Stops Docker from copying the 28 GB model into the build context |
| `run.sh` | Convenience launcher for Jupyter (wraps `docker run`) |
| `generate_part3_videos.sh` | Batch-generates the six Part-3 comparison videos |
| `wan22_audio_workshop.ipynb` | The notebook (Setup → Parts 1–4 → Wrap-up) |

If `.dockerignore` arrived as `dockerignore` (no leading dot — common over
some file-sharing systems), rename it: `mv dockerignore .dockerignore`.
Verify with `ls -la | grep dockerignore` — it must start with a dot or
Docker won't read it.

---

## Setup — six steps

1. Install Docker
2. Install the NVIDIA Container Toolkit (so Docker can see the GPU)
3. Drop the workshop files into a working directory
4. Download the Wan2.2-S2V-14B model weights (~28 GB)
5. Build the Docker image
6. Verify GPU access from inside the image

If you already have Docker + NVIDIA Container Toolkit working, skip to Step 3.

---

### Step 1 — Install Docker

On your cluster node (Ubuntu; for other distros see
<https://docs.docker.com/engine/install/>):

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg

sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
    | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io \
                        docker-buildx-plugin docker-compose-plugin
```

Add yourself to the `docker` group so you don't need `sudo` every time:

```bash
sudo usermod -aG docker $USER
```

**Log out and back in for the group change to take effect.** From your laptop:

```bash
exit
ssh your-cluster-host
```

Verify:

```bash
groups | grep docker          # should print 'docker' somewhere
docker run --rm hello-world   # should print "Hello from Docker!"
```

If `hello-world` errors with `permission denied while trying to connect to
the docker API`, the group change didn't take effect — log out / back in
again, or as a fallback run `newgrp docker` in your current shell.

---

### Step 2 — Install the NVIDIA Container Toolkit

This is what lets Docker forward your GPU into containers.

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify Docker can see your GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
```

You should see the same `nvidia-smi` table you see on the host, but from
inside a container. (Any recent CUDA base image works for this probe —
it's only checking GPU passthrough, not matching the workshop image's
CUDA 13 runtime.) If it errors, confirm `nvidia-smi` works on the host
first; you need an NVIDIA driver installed (that's outside what Docker handles).

---

### Step 3 — Get the workshop files into a working directory

```bash
mkdir wan22-workshop && cd wan22-workshop
# Place these six files here:
#   README.md
#   Dockerfile
#   .dockerignore
#   run.sh
#   generate_part3_videos.sh
#   wan22_audio_workshop.ipynb

chmod +x run.sh generate_part3_videos.sh
ls -la
```

You should see all six files plus the dot-prefixed `.dockerignore`.

---

### Step 4 — Download the model (~28 GB)

In the same directory:

```bash
pip install --user --break-system-packages "huggingface_hub[cli]"
~/.local/bin/hf download \
    Wan-AI/Wan2.2-S2V-14B \
    --local-dir ./Wan2.2-S2V-14B
```

This is the long part — start it overnight if your connection is slow.
`hf download` is resumable: if it stops, re-run the same command and it
picks up where it left off. You'll know it's done when you see:

```
Fetching 49 files: 100%|██████████| 49/49
```

> The older `huggingface-cli download` is deprecated and exits without
> downloading. Use `hf download` as shown above.

You can run Step 4 (model download) and Step 5 (image build) **in parallel**
in two tmux windows — they don't conflict.

---

### Step 5 — Build the Docker image

```bash
docker build -t wan22-workshop .
```

5–15 minutes depending on network. The biggest layer is torch 2.11 +
transformers + the flash-attn prebuilt wheel (~5 GB combined). Last
successful line should be:

```
Successfully tagged wan22-workshop:latest
```

What the build does (from the `Dockerfile`):

- Starts from `python:3.11-slim`
- Installs `ffmpeg`, `libsndfile1`, `git` (host-level deps)
- Creates a uv-managed venv at `/opt/venv`
- Installs `torch==2.11.*`, `torchaudio==2.11.*`, jupyter, transformers,
  librosa, soundfile, matplotlib, pillow, huggingface_hub
- Clones `https://github.com/Wan-Video/Wan2.2.git` to `/workspace/Wan2.2`
  and installs its requirements (minus the flash-attn line)
- Installs a **prebuilt** flash-attn wheel for cu130 + torch 2.11
- Copies `wan22_audio_workshop.ipynb` into `/workspace/`
- Exposes port 8888 and runs Jupyter with token `workshop`

---

### Step 6 — Verify GPU access from inside the image

```bash
docker run --rm --gpus all wan22-workshop \
    python -c "import torch; print('CUDA OK:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

Expected:

```
CUDA OK: True
GPU: <your GPU name>
```

If `CUDA OK: False`, something in Step 2 didn't take. Most common cause:
forgot `sudo systemctl restart docker` after `nvidia-ctk runtime configure`.

Optional deeper check — confirm the workshop stack imports cleanly:

```bash
docker run --rm --gpus all wan22-workshop \
    python -c "import torch, transformers, librosa, flash_attn; \
               print('torch', torch.__version__); \
               print('transformers', transformers.__version__); \
               print('flash_attn', flash_attn.__version__)"
```

---

## Running the workshop

### The actual `docker run` (what `run.sh` wraps)

For reference, this is the full command — useful if you want to tweak
mounts, port, or container name without editing the script:

```bash
docker run --rm -it \
    --gpus all \
    --ipc=host \
    --shm-size=16g \
    -p 8888:8888 \
    -v "$(pwd)/Wan2.2-S2V-14B:/workspace/Wan2.2-S2V-14B" \
    -v "$(pwd)/outputs:/workspace/outputs" \
    -v "$(pwd)/examples:/workspace/examples" \
    -v "$(pwd)/.hf_cache:/workspace/.hf_cache" \
    --name wan22-workshop \
    wan22-workshop
```

`run.sh` adds two things on top: it `mkdir -p`s the four mounted dirs, and
it `docker rm -f`s any stale container named `wan22-workshop` before
starting a new one.

### Local machine with a GPU

```bash
./run.sh
```

Open <http://localhost:8888/?token=workshop> in your browser.

### Remote cluster (most common case)

On your **laptop**, open an SSH tunnel to your cluster:

```bash
ssh -L 8888:localhost:8888 your-cluster-host
```

Leave that terminal open. On the **cluster**, in the workshop directory:

```bash
./run.sh
```

Back on your laptop, open <http://localhost:8888/?token=workshop>.

---

## Worked example — `genepi-3.maas`

Concrete walk-through for the workshop staging machine. Working directory:
`~/repos/pol/workshop/` on `genepi-3.maas`, accessed as user `ubuntu`.

**One-time setup (on `genepi-3`):**

```bash
ssh ubuntu@genepi-3.maas
cd ~/repos/pol/workshop

# Verify all six workshop files are present
ls -la
# Should show: README.md  Dockerfile  .dockerignore  run.sh
#              generate_part3_videos.sh  wan22_audio_workshop.ipynb

# Download the model (resumable, run in tmux/screen)
pip install --user --break-system-packages "huggingface_hub[cli]"
~/.local/bin/hf download Wan-AI/Wan2.2-S2V-14B --local-dir ./Wan2.2-S2V-14B

# Build the image
docker build -t wan22-workshop .

# Confirm GPU + stack
docker run --rm --gpus all wan22-workshop \
    python -c "import torch; print('CUDA OK:', torch.cuda.is_available()); \
               print('GPU:', torch.cuda.get_device_name(0))"
```

**Each session (interactive notebook):**

From your **laptop**:

```bash
ssh -L 8888:localhost:8888 ubuntu@genepi-3.maas
```

In the SSH session (on `genepi-3`):

```bash
cd ~/repos/pol/workshop
./run.sh
```

Open <http://localhost:8888/?token=workshop> on the laptop.

**Batch-generate the Part-3 comparison videos** (≈ 18–25 min on one GPU):

```bash
cd ~/repos/pol/workshop
./generate_part3_videos.sh
# Outputs land in ~/repos/pol/workshop/outputs/01_baseline.mp4 … 06_image_B.mp4
```

The script is idempotent — it skips any `outputs/NN_*.mp4` that already
exists, so it's safe to rerun after a crash.

**Pull results back to the laptop** when the run is done:

```bash
# From the laptop
rsync -avhP ubuntu@genepi-3.maas:~/repos/pol/workshop/outputs ~/Downloads/
```

---

## The notebook — what's inside

Open `wan22_audio_workshop.ipynb` in Jupyter and run cells top-to-bottom.
Sections:

| Section | What happens |
|---|---|
| **Setup** | Pip-install check (notebook is already in the image), `HF_HOME` set to the mounted `.hf_cache/` |
| **Part 1 — Look at the inputs** | Download the example image + audio, plot the waveform and spectrogram |
| **Part 2 — Audio becomes features** | Load Wav2Vec2 from `transformers`, push the audio through it, visualize the 25 transformer layers as heatmaps; try swapping in a different audio file |
| **Part 3 — What does this look like in practice?** | Display the six pre-rendered comparison videos (produced by `generate_part3_videos.sh`) inline. The six show: baseline · different seed · different prompt · music instead of speech · silence · different identity image |
| **Part 4 — Your turn: generate a video** | Pick your own image + audio + prompt; the cell calls `Wan2.2/generate.py` as a subprocess. Edit `MY_SIZE = "832*480"` to `"1024*704"` for 720P (needs ≥ 48 GB VRAM) |
| **Wrap-up** | Pointers to the deliberate open questions and references |

---

## What's in the container, what's mounted

Baked into the image (read-only at runtime):

- Python 3.11 venv at `/opt/venv` with the workshop ML stack
- `Wan2.2` repo cloned at `/workspace/Wan2.2`
- The notebook at `/workspace/wan22_audio_workshop.ipynb`
- Prebuilt `flash_attn 2.7.4` wheel (cu130 / torch 2.11)

Mounted from your host at runtime:

| Host path                | Container path                    | Purpose |
|---|---|---|
| `./Wan2.2-S2V-14B/`      | `/workspace/Wan2.2-S2V-14B/`      | Model weights |
| `./outputs/`             | `/workspace/outputs/`             | Generated videos (persisted on host) |
| `./examples/`            | `/workspace/examples/`            | Auto-downloaded by the notebook |
| `./.hf_cache/`           | `/workspace/.hf_cache/`           | Wav2Vec cache (avoids re-download) |

`HF_HOME=/workspace/.hf_cache` is set in the Dockerfile so all
HuggingFace downloads land on the mount.

---

## Troubleshooting

### `permission denied while trying to connect to the docker API`

Added yourself to the `docker` group but didn't log out / back in.
`exit`, reconnect, retry.

### `could not select device driver "" with capabilities: [[gpu]]`

NVIDIA Container Toolkit isn't installed or Docker wasn't restarted after
configuring it. Redo Step 2, including the final `sudo systemctl restart docker`.

### `nvidia-smi` works on the host but not in a container

Same cause as above. `sudo nvidia-ctk runtime configure --runtime=docker`
then `sudo systemctl restart docker`.

### Build is slow / hangs at "sending build context"

`.dockerignore` isn't being picked up — usually because it's literally
named `dockerignore` (no leading dot) or it's not in the same directory
as the Dockerfile. Check `ls -la | grep dockerignore`.

### `flash_attn` import error during generation

The image ships flash-attn as a prebuilt cu130 wheel. If `import flash_attn`
fails, your host driver is probably too old for CUDA 13 (need ≥ 580.xx).
Check the driver version in the top-right of `nvidia-smi` output.
Updating drivers is cluster-admin territory.

### `CUDA out of memory`

Default is 480P which fits in ~24 GB. If you still OOM, your GPU may be
shared — check `nvidia-smi` for other processes. With ≥ 48 GB free you
can try `MY_SIZE = "1024*704"` for 720P in the Part 4 cell.

### `NVIDIA driver too old`

You need a driver that supports CUDA 13.0 (≥ 580.xx) because of the
flash-attn wheel. Check with `nvidia-smi` on the host; the driver version
is in the top-right corner.

### `hf download` stops partway

Re-run the same command. It resumes.

### Port 8888 already in use

Either edit `run.sh` to use a different port:

```bash
# In run.sh, change:
    -p 8888:8888 \
# to:
    -p 8889:8888 \
```

…and open `http://localhost:8889/?token=workshop`. If you're SSH-tunneling,
update the tunnel too: `ssh -L 8889:localhost:8889 ...`.

Or run the full `docker run` from the "Running the workshop" section
directly with the port you want.

### `generate_part3_videos.sh` errors with `missing examples/...`

The example pack hasn't been downloaded yet. Open the notebook, run the
SWITCHdrive download cell at the top of Part 1 once, then re-run the script.

---

## Quick command reference

| Action | Command |
|---|---|
| Build image                  | `docker build -t wan22-workshop .` |
| Run notebook container       | `./run.sh` |
| Generate Part-3 videos       | `./generate_part3_videos.sh` |
| Stop notebook container      | `Ctrl-C` in the `run.sh` terminal, or `docker rm -f wan22-workshop` |
| List running containers      | `docker ps` |
| List built images            | `docker images` |
| Open shell inside container  | `docker exec -it wan22-workshop bash` |
| Wipe and rebuild from scratch | `docker rm -f wan22-workshop; docker rmi wan22-workshop; docker build -t wan22-workshop .` |
| Pull outputs to laptop       | `rsync -avhP <user>@<host>:<workshop-dir>/outputs ~/Downloads/` |

---

## Final directory layout

```
wan22-workshop/
├── .dockerignore                ← keeps build context small
├── Dockerfile                   ← image definition
├── README.md                    ← this file
├── run.sh                       ← Jupyter launcher
├── generate_part3_videos.sh     ← batch render of the Part-3 videos
├── wan22_audio_workshop.ipynb   ← the notebook
│
├── Wan2.2-S2V-14B/              ← model weights (Step 4)
├── examples/                    ← created on first notebook run
├── outputs/                     ← generated videos
└── .hf_cache/                   ← HuggingFace / Wav2Vec cache
```
