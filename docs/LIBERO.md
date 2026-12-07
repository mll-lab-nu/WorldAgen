<div align="center">   
  
# [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
</div>


## ⚙️ Installation

**(1) Install conda env**
```
conda create -n worldagen python=3.10
conda activate worldagen
```

**(2) Install WorldAgen dependencies**
```
cd ${YOUR_PATH_TO_WORLDAGEN}
pip install -r requirements.txt
```
`requirements.txt` pins `torch==2.2.0+cu121`, `torchvision==0.17.0+cu121`, `torchaudio==2.2.0+cu121`, and `transformers==4.52.0`.

**(3) Install LIBERO**
```
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -e . --no-deps
pip install robosuite==1.4.0 robomimic==0.2.0 bddl==1.0.1 easydict==1.9 gym==0.25.2 cloudpickle==2.1.0 opencv-python==4.6.0.66 thop==0.1.1-2209072238 future==0.18.2 mujoco==2.3.7
```
Do not install LIBERO's upstream `requirements.txt` directly in the WorldAgen environment: it pins older `numpy`, `transformers`, and Torch versions that conflict with WorldAgen's Qwen3-based model.

Notes:
- `robosuite==1.4.0` does not work with MuJoCo 3.x (it fails with an `AssertionError` in `get_joint_qpos_addr`), so keep `mujoco==2.3.7`.
- If `import libero` fails after the editable install, add the LIBERO repo root to `PYTHONPATH`.
- The first `import libero` asks interactively where to store datasets. Run it once in a terminal (or create `~/.libero/config.yaml`) before launching evaluation in the background.
- With torch >= 2.6, set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (already exported in `scripts/libero/eval_*.sh`): the LIBERO init-state files contain numpy arrays.

**(Optional) Install OpenGL for headless server**
```python
sudo apt-get install -y libegl1-mesa libegl1-mesa-dev libgles2-mesa libgles2-mesa-dev libgl1-mesa-glx libgl1-mesa-dev libosmesa6 libosmesa6-dev
```

## Before Running

**(1) Download Relevant Checkpoints**

> All checkpoints are hosted on the Hugging Face Hub: [MLL-Lab/worldagen](https://huggingface.co/MLL-Lab/worldagen).
> The easiest option is to run `bash scripts/download_checkpoints.sh`, which fetches every checkpoint and places it at the local path the scripts expect. The manual links are listed below.

Download the [MAE-Pretrained ViT-B Model](https://huggingface.co/MLL-Lab/worldagen/blob/main/mae/mae_pretrain_vit_base.pth). Place it under `checkpoints/` in this repository. The recommended path is `checkpoints/mae_pretrain_vit_base.pth`.

**(2) Update Config Files and Scripts**

The following variables should be updated to match your local paths and experiment naming (mainly in `scripts/libero/*.sh`):

* **save_dir / save_checkpoint_path**: the directory used to save checkpoints.
* **root_dir**: the root directory of your LIBERO-formatted dataset.
* **libero_path**: the path to your local LIBERO installation or benchmark assets used at runtime.
* **vit_checkpoint_path**: the path to the MAE-pretrained ViT checkpoint.
* **resume_from_checkpoint**: the checkpoint directory or checkpoint file used during evaluation.
* **LOG_DIR**: the directory used to save evaluation logs.

## 🤖 Run WorldAgen

### Convert Data
```bash
python utils/convert_libero_per_step.py
```

### Train

```bash
bash scripts/libero/train.sh
```

You will usually need to modify the following in `scripts/libero/train.sh`:
- `save_dir`
- `root_dir`
- `vit_checkpoint_path`
- `libero_path`
- `calvin_dataset_path`
- `--wandb_project`
- `--run_name`

### Evaluation

You can also download our pretrained [checkpoint](https://huggingface.co/MLL-Lab/worldagen/blob/main/libero/libero_traj7_len_1img_3act/38.pth) and place it at `checkpoints/libero_traj7_len_1img_3act/38.pth` to run evaluation. 

### Eval without Test Time Training

```bash
bash scripts/libero/eval_wo_ttt.sh
```

You will usually need to modify the following in `scripts/libero/eval_wo_ttt.sh`:
- `resume_from_checkpoint`
- `save_checkpoint_path`
- `vit_checkpoint_path`
- `pthlist` (which checkpoints to evaluate, for example `"38" "39"`)

### Eval with Test Time Training

```bash
bash scripts/libero/eval_ttt.sh
```

In addition to the variables used for evaluation without TTT, TTT evaluation also requires adjusting:
- `lora_mode`: whether to enable LoRA adaptation during TTT.
- `lora_rank`: the LoRA rank.
- `lora_alpha`: the LoRA scaling factor.
- `lora_dropout`: the LoRA dropout rate.
- `ttt_num_samples`: number of sampled segments used during TTT.
- `ttt_traj_len`: trajectory length of each sampled segment.
- `ttt_sample_repeat`: number of repeated samplings per evaluation trajectory.
- `ttt_batch_size`: batch size used during TTT optimization.
- `ttt_num_epoch`: number of optimization epochs during TTT.
- `ttt_learning_rate`: learning rate used during TTT.
- `ttt_weight_decay`: weight decay used during TTT.
- `ttt_data_dir`: directory containing the prepared TTT data.

Keep `node_num=1` (one process) for TTT evaluation. With several DDP ranks, the gradients of the trainable non-LoRA modules (e.g. the image decoder) are averaged across ranks that are adapting to different tasks, so the result is no longer per-task TTT.
