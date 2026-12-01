import torch
import torch.nn as nn
import functools
import json 
from torch.utils.data import Dataset, DataLoader
from test_time_training.lora import LoraModel
import torch.optim as optim
from tqdm.auto import tqdm, trange
import PIL.Image as Image
import random
from utils.train_utils import patchify, normalize_patchfied_image
import os 
import numpy as np
import random
from pathlib import Path
from omegaconf import OmegaConf
import math
import time
import shutil
from utils.data_utils import preprocess_image, preprocess_text_calvin
from transformers import get_cosine_schedule_with_warmup
from utils.train_utils import get_cast_dtype, get_autocast
from scipy.spatial.transform import Rotation as R

# LIBERO specific imports
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
 
def quaternion_to_euler(q):
    rot = R.from_quat(q)
    euler = rot.as_euler('xyz', degrees=False)
    return euler

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class LiberoRandomSampler():
    def __init__(self, 
                 wrapped_model, 
                 args, 
                 text_process_fn,
                 image_process_fn,
                 task_id,
                 exp_id):
        set_seed(args.seed)
        self.wrapped_model = wrapped_model
        self.args = args
        self.text_process_fn = text_process_fn
        self.image_process_fn = image_process_fn
        self.task_id = task_id
        self.exp_id = exp_id
        self.num_chunk = args.sequence_length
        
        # Initialize LIBERO environment
        benchmark_dict = benchmark.get_benchmark_dict() 
        task_suite = benchmark_dict[args.finetune_type]()
        task = task_suite.get_task(task_id)
        
        self.task = task
        self.task_description = task.language
        task_bddl_file = os.path.join(f"{args.libero_path}/libero/libero/bddl_files", 
                                     task.problem_folder, task.bddl_file)
        
        env_args = {
            "bddl_file_name": task_bddl_file,
            "camera_heights": args.libero_img_size,
            "camera_widths": args.libero_img_size,
            "render_gpu_device_id": torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        }
        
        self.env = OffScreenRenderEnv(**env_args)
        
        # Load initial states
        init_states_path = os.path.join(
            f"{args.libero_path}/libero/libero/init_files", 
            task.problem_folder, task.init_states_file
        )
        self.init_states = torch.load(init_states_path)

    def reset_env(self, exp_id=None):
        if exp_id is None:
            exp_id = self.exp_id
        self.env.reset()
        self.env.seed(self.args.seed)
        init_state = self.init_states[exp_id]
        obs = self.env.set_init_state(init_state)
        
        # Simulate physics for a few steps
        for _ in range(5):
            self.env.step(np.zeros(7))
        
        self.wrapped_model.reset()
        return obs

    def get_robot_info_from_multi_step_env(self, actions, image_process_fn):
        B, action_seq_len, _ = actions.shape
        primary_list = []
        wrist_list = []
        state_list = []
        current_info_list = []
        
        for i in range(action_seq_len):
            action = actions[0, i, ...].numpy()
            try:
                obs, reward, done, info = self.env.step(action)
                
                # Process robot state
                state_pos = obs["robot0_eef_pos"]
                state_ori = quaternion_to_euler(obs["robot0_eef_quat"])
                gripper_state = np.array([action[-1]])  # Use action gripper state
                robot_state = np.concatenate([state_pos, state_ori, gripper_state])
                
                state_list.append(torch.from_numpy(robot_state).unsqueeze(0).unsqueeze(1))
                primary_list.append(image_process_fn([Image.fromarray(obs["agentview_image"])]).unsqueeze(0))
                wrist_list.append(image_process_fn([Image.fromarray(obs["robot0_eye_in_hand_image"])]).unsqueeze(0))
                current_info_list.append(info)
                
                if done:
                    break
                    
            except ValueError as e:
                if "terminated episode" in str(e):
                    break
                else:
                    raise e
        
        if len(primary_list) == 0:
            # Return dummy data if no actions executed
            dummy_primary = torch.zeros(1, 1, 3, 224, 224)
            dummy_wrist = torch.zeros(1, 1, 3, 224, 224)
            dummy_state = torch.zeros(1, 1, 7)
            return dummy_primary, dummy_wrist, dummy_state, current_info_list
            
        primary = torch.cat(primary_list, dim=1)
        wrist = torch.cat(wrist_list, dim=1)
        states = torch.cat(state_list, dim=1)
        return primary, wrist, states, current_info_list

    def sample_one_traj(self, save_dir, traj_idx):
        obs = self.reset_env()

        # Use task description as language instruction
        lang_annotation = self.task_description
        text = self.text_process_fn([lang_annotation])
        no_text = "no lang"
        no_text = self.text_process_fn([no_text])
        
        # Process initial observation
        image_primary = Image.fromarray(obs["agentview_image"])
        image_primary = self.image_process_fn([image_primary])
        image_primary = torch.cat([image_primary.unsqueeze(1) for _ in range(self.args.image_sequence_length)], dim=1)

        image_wrist = Image.fromarray(obs["robot0_eye_in_hand_image"])
        image_wrist = self.image_process_fn([image_wrist])
        image_wrist = torch.cat([image_wrist.unsqueeze(1) for _ in range(self.args.image_sequence_length)], dim=1)

        # Process robot state
        state_pos = obs["robot0_eef_pos"]
        state_ori = quaternion_to_euler(obs["robot0_eef_quat"])
        gripper_state = np.array([-1.0])  # Initial gripper state
        robot_state = np.concatenate([state_pos, state_ori, gripper_state])
        state = torch.from_numpy(np.stack([robot_state]))
        state = torch.cat([state.unsqueeze(1) for _ in range(self.args.state_sequence_length)], dim=1)

        sub_actions = []
        sub_primary = []
        sub_wrist = []
        sub_state = []

        for i in range(self.args.ttt_traj_len):
            if i == 0:
                first_action = torch.zeros(1, self.args.action_sequence_length, 7)
                if self.args.eval_action_entropy:
                    action_pred, _, _, _, _, mean_action_entropy = self.wrapped_model.step_agent(text, state, image_primary, image_wrist, action=first_action)
                else:
                    action_pred = self.wrapped_model.step_agent(text, state, image_primary, image_wrist, action=first_action)
            else:
                if self.args.eval_action_entropy:
                    action_pred, _, _, _, _, mean_action_entropy = self.wrapped_model.step_agent(text, state, image_primary, image_wrist)
                else:
                    action_pred = self.wrapped_model.step_agent(text, state, image_primary, image_wrist)
            
            _, _, _ = self.wrapped_model.step_world_model(action_pred)
            sub_actions.append(action_pred)
            
            try:
                image_primary, image_wrist, state, _ = self.get_robot_info_from_multi_step_env(action_pred, self.image_process_fn)
                image_primary = add_noise(image_primary, mode="gaussian", noise_std=0.1, amount=0.01, kernel_size=3)
                image_wrist = add_noise(image_wrist, mode="gaussian", noise_std=0.1, amount=0.01, kernel_size=3)
                sub_primary.append(image_primary)
                sub_wrist.append(image_wrist)
                sub_state.append(state)
            except:
                break
            
            # Sample from action sequence according to image sequence length
            indices = [(j * self.args.action_sequence_length) // self.args.image_sequence_length for j in range(self.args.image_sequence_length)]

            image_primary = [image_primary[:, idx, ...].unsqueeze(1) for idx in indices]
            image_primary = torch.cat(image_primary, dim=1)

            image_wrist = [image_wrist[:, idx, ...].unsqueeze(1) for idx in indices]
            image_wrist = torch.cat(image_wrist, dim=1)

            state = [state[:, idx, ...].unsqueeze(1) for idx in indices]
            state = torch.cat(state, dim=1)

        sub_primary = torch.cat(sub_primary, dim=1)
        sub_wrist = torch.cat(sub_wrist, dim=1)
        sub_state = torch.cat(sub_state, dim=1)
        sub_actions = torch.cat(sub_actions, dim=1)

        sample_interval = self.args.ttt_traj_len // self.args.ttt_sample_repeat
        for chunk_idx in range(self.args.ttt_sample_repeat):
            random_choose = min(self.args.image_sequence_length + chunk_idx * sample_interval, self.args.ttt_traj_len-self.args.window_size-2)
            # Extract the data for this chunk
            actions = sub_actions[:, random_choose:random_choose+self.args.window_size, ...]
            image_primary_chunk = sub_primary[:, random_choose:random_choose+self.args.window_size, ...]
            image_wrist_chunk = sub_wrist[:, random_choose:random_choose+self.args.window_size, ...]
            state_chunk = sub_state[:, random_choose:random_choose+self.args.window_size, ...]
            text_chunk = no_text.unsqueeze(1).repeat(1, self.num_chunk, 1)
            # Save each trajectory as a separate .npy file
            trajectory_data = {
                'actions': actions.cpu().numpy(),
                'image_primary': image_primary_chunk.cpu().numpy(),
                'image_wrist': image_wrist_chunk.cpu().numpy(),
                'state': state_chunk.cpu().numpy(),
                'text': text_chunk.cpu().numpy(), 
            }

            save_path = save_dir / f"libero_task_{self.task_id}_exp_{self.exp_id}_data_{traj_idx:06d}.npy"
            np.save(save_path, trajectory_data)
            traj_idx += 1
        
        return traj_idx, trajectory_data

    def sample(self):
        save_dir = Path(self.args.ttt_data_dir)
        save_dir.mkdir(exist_ok=True)
        traj_idx = 0
        
        for i in tqdm(range(self.args.ttt_num_samples), desc="Sampling LIBERO Trajectories"):
            # Use different random seeds for diversity
            random.seed(self.args.seed + i)
            np.random.seed(self.args.seed + i)
            
            # Sample with same initial state but different random actions
            traj_idx, _ = self.sample_one_traj(save_dir, traj_idx)
        
        print(f"{traj_idx} Trajectories sampled for LIBERO Task {self.task_id}, Exp {self.exp_id}")
        self.env.close()
        return traj_idx

class LiberoTestTimeTrainingDataset(Dataset):
    def __init__(self, args, task_id, exp_id):
        data_dir = Path(args.ttt_data_dir)
        if args.ttt_use_all_data:
            # Use data from all tasks and experiments
            self.trajectory_files = list(data_dir.glob(f"libero_task_*_exp_*_data_*.npy"))
            if len(self.trajectory_files) > args.ttt_num_samples * args.ttt_sample_repeat:
                self.trajectory_files = random.sample(self.trajectory_files, 
                                                    args.ttt_num_samples * args.ttt_sample_repeat)
        else:
            # Use data only from specific task and experiment
            self.trajectory_files = sorted(list(data_dir.glob(f"libero_task_{task_id}_exp_{exp_id}_data_*.npy")))[:args.ttt_num_samples*args.ttt_sample_repeat]

    def __len__(self):
        return len(self.trajectory_files)
    
    def __getitem__(self, idx):
        traj_data = np.load(self.trajectory_files[idx], allow_pickle=True).item()
        
        return {
            'image_primary': torch.from_numpy(traj_data['image_primary']),
            'image_wrist': torch.from_numpy(traj_data['image_wrist']),
            'states': torch.from_numpy(traj_data['state']),
            'input_texts': torch.from_numpy(traj_data['text']),
            'input_actions': torch.from_numpy(traj_data['actions']),
        }

def create_libero_dataloader(args, task_id, exp_id, shuffle=True, num_workers=4):
    dataset = LiberoTestTimeTrainingDataset(args, task_id, exp_id)
    return DataLoader(
        dataset,
        batch_size=args.ttt_batch_size,
        shuffle=shuffle,
        collate_fn=trajectory_collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )

def add_noise(
    tensor: torch.Tensor,
    mode: str = "gaussian",
    noise_std: float = 0.05,
    amount: float = 0.01,
    kernel_size: int = 3
) -> torch.Tensor:
    B, T, C, H, W = tensor.shape
    noisy = tensor.clone()
    
    if mode == "gaussian":
        noise = torch.randn_like(tensor) * noise_std
        noisy = noisy + noise

    elif mode == "salt_pepper":
        rand = torch.rand_like(tensor)
        noisy[rand < (amount / 2)] = 0.0
        noisy[rand > (1 - amount / 2)] = 1.0

    elif mode == "blur":
        pad = kernel_size // 2
        weight = torch.ones((C, 1, kernel_size, kernel_size), device=tensor.device) / (kernel_size ** 2)
        for b in range(B):
            for t in range(T):
                frame = noisy[b, t].unsqueeze(0)
                blurred = F.conv2d(frame, weight, padding=pad, groups=C)
                noisy[b, t] = blurred.squeeze(0)
    else:
        raise ValueError(f"Unsupported noise mode: {mode}")

    return noisy

def trajectory_collate_fn(batch):
    result = {
        'image_primary': [],
        'image_wrist': [],
        'states': [],
        'input_texts': [],
        'input_actions': []
    }
    
    for item in batch:
        for key in result:
            result[key].append(item[key])
    
    result['image_primary'] = torch.cat(result['image_primary'], dim=0)
    result['image_wrist'] = torch.cat(result['image_wrist'], dim=0)
    result['states'] = torch.cat(result['states'], dim=0)
    result['input_texts'] = torch.cat(result['input_texts'], dim=0)
    result['input_actions'] = torch.cat(result['input_actions'], dim=0)

    return result

class LiberoTestTimeTrainer(nn.Module):
    def __init__(self, 
                 args,
                 image_process_fn,
                 text_process_fn,
                 wrapped_model,
                 task_id,
                 exp_id):
        super().__init__()
        self.init_model = wrapped_model.model
        self.wrapped_model = wrapped_model
        self.args = args
        self.task_id = task_id
        self.exp_id = exp_id
        set_seed(self.args.seed)
        self.device = 'cuda'
        self.text_process_fn = text_process_fn
        self.image_process_fn = image_process_fn
        
        # Create TTT data directory
        os.makedirs(self.args.ttt_data_dir, exist_ok=True)
        self.gradient_accumulation_steps = args.ttt_num_samples * args.ttt_sample_repeat
        
        if not self.args.use_sampled_data:
            # Sample trajectories for this specific task and experiment
            randomsampler = LiberoRandomSampler(
                self.wrapped_model, args, self.text_process_fn, 
                self.image_process_fn, self.task_id, self.exp_id
            )
            randomsampler.sample()
        
        # Initialize LoRA
        backbone = "qwen3" if self.args.use_qwen else "gpt2"
        self.lora = LoraModel(
            self.init_model, 
            lora_rank=self.args.lora_rank, 
            lora_alpha=self.args.lora_alpha,
            lora_dropout=self.args.lora_dropout, 
            lora_mode=self.args.lora_mode, 
            backbone=backbone
        )
        self.lora.to(device=self.device)
        self.lora_model = self.lora._apply_finetuning_to_gpt2()
        self.wrapped_model.update_model(self.lora_model)
        self.wrapped_model.model.to(self.device)

        # Create dataloader
        self.dataloader = create_libero_dataloader(args, self.task_id, self.exp_id)
        num_samples = len(self.dataloader)
        self.num_batches = max(1, math.floor(num_samples / self.args.batch_size))
        self.warmup_steps = self.num_batches * args.warmup_epochs
        self.cast_dtype = get_cast_dtype(args.precision)

    def trainer(self):
        self.init_model.to(self.device)
        self.init_model.train()

        trainable_params = self.lora._get_trainable_parameters()
        optimizer = torch.optim.AdamW(
            trainable_params, 
            lr=self.args.ttt_learning_rate, 
            weight_decay=self.args.ttt_weight_decay
        )

        epoch_pbar = tqdm(range(self.args.ttt_num_epoch), desc="LIBERO TTT Epoch", position=0)
        num_batches_per_epoch = self.num_batches
        total_training_steps = num_batches_per_epoch * self.args.ttt_num_epoch 
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_training_steps,
        )
        autocast = get_autocast(self.args.precision)
        num_chunk = self.args.sequence_length

        for epoch in epoch_pbar:
            epoch_pbar.set_description(f"LIBERO TTT epoch {epoch+1}/{self.args.ttt_num_epoch}")
            
            batch_pbar = tqdm(
                enumerate(self.dataloader),
                desc=f"Batch (Epoch {epoch+1})"
            )
            mv_avg_loss = []
            
            for num_steps, batch in batch_pbar:
                image_primary = batch['image_primary'].to(self.device, dtype=self.cast_dtype, non_blocking=True)
                image_wrist = batch['image_wrist'].to(self.device, dtype=self.cast_dtype, non_blocking=True)
                states = batch['states'].to(self.device, dtype=self.cast_dtype, non_blocking=True)
                
                # Process states (position + orientation + gripper)
                states = torch.cat([states[..., :6], states[..., [-1]]], dim=-1)
                states[..., 6:] = (states[..., 6:] + 1) // 2

                input_texts = batch['input_texts'].to(self.device, non_blocking=True)
                input_actions = batch['input_actions'].to(self.device, dtype=self.cast_dtype, non_blocking=True)
                input_actions[..., 6:] = (input_actions[..., 6:] + 1) // 2

                num_chunk = self.args.sequence_length

                input_image_primary, label_image_primary = self.sample(image_primary, self.args, num_chunk)
                input_image_wrist, label_image_wrist = self.sample(image_wrist, self.args, num_chunk)
                input_states, label_states = self.sample(states, self.args, num_chunk)

                input_texts = input_texts[:, :num_chunk, ...]
                input_actions = input_actions[:, self.args.image_sequence_length:, ...]
                label_actions = input_actions

                input_image_primary = input_image_primary.squeeze(2)
                input_image_wrist = input_image_wrist.squeeze(2)
                input_states = input_states.squeeze(2)

                with autocast():
                    _, _, image_pred, arm_pred_state, gripper_pred_state = self.init_model(
                        image_primary=input_image_primary,
                        image_wrist=input_image_wrist,
                        state=input_states,
                        text_token=input_texts,
                        action=input_actions,
                    )

                # Image reconstruction loss
                label_image_primary = patchify(label_image_primary.flatten(0, 1), patch_size=self.args.patch_size)
                label_image_wrist = patchify(label_image_wrist.flatten(0, 1), patch_size=self.args.patch_size)
                
                if image_pred is not None:
                    loss_image = 0.5 * (
                        torch.nn.functional.mse_loss(
                            image_pred[:, 0, :, :], 
                            label_image_primary.detach()
                        ) + 
                        torch.nn.functional.mse_loss(
                            image_pred[:, 1, :, :], 
                            label_image_wrist.detach()
                        )
                    )
                else:
                    loss_image = torch.tensor([0.0]).to(self.device)
                # State prediction loss (optional)
                if self.args.loss_state:
                    loss_arm_state = torch.nn.functional.smooth_l1_loss(
                        arm_pred_state.flatten(1, 2), 
                        label_states[..., :6].detach()
                    )
                    
                    loss_gripper_state = torch.nn.functional.binary_cross_entropy(
                        gripper_pred_state.flatten(1, 2), 
                        label_states[..., 6:].detach()
                    )

                else:
                    loss_arm_state = torch.tensor([0.0]).to(self.device)
                    loss_gripper_state = torch.tensor([0.0]).to(self.device)
                
                loss_ttt = 0.1 * loss_image
                loss = loss_ttt / self.gradient_accumulation_steps
                mv_avg_loss.append(loss.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.lora_model.parameters(), self.args.ttt_max_grad_norm)

                if (((num_steps + 1) % self.gradient_accumulation_steps) == 0) or (
                    num_steps == num_batches_per_epoch - 1
                ):
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
            
                avg_horizon = min(100, len(mv_avg_loss))
                batch_pbar.set_postfix({
                    "avg loss": sum(mv_avg_loss[-avg_horizon:]) / avg_horizon, 
                    "loss_image": loss_image.item(), 
                    "loss_arm_state": loss_arm_state.item(), 
                    "loss_gripper_state": loss_gripper_state.item()
                })
                
        self.wrapped_model.update_model(self.init_model)
        return self.wrapped_model

    def sample(self, input_tensor, args, num_chunk):
        input_list = []
        label_list = []
        input_list.append(input_tensor[:, :args.image_sequence_length, ...])
        
        for i in range(num_chunk):
            block = input_tensor[:, args.image_sequence_length+i*args.action_sequence_length:args.image_sequence_length+(i+1)*args.action_sequence_length, ...]
            
            if args.image_sequence_length == 1:
                indices = [args.action_sequence_length - 1]
            else:
                indices = torch.linspace(0, args.action_sequence_length-1, steps=args.image_sequence_length) \
                            .round() \
                            .long() \
                            .tolist()

            samples = [block[:, idx, ...].unsqueeze(1) for idx in indices]
            samples = torch.cat(samples, dim=1)
            if i != num_chunk - 1:
                input_list.append(samples)
            label_list.append(samples)
            
        input_list = torch.cat(input_list, dim=1)
        label_list = torch.cat(label_list, dim=1)
        return input_list, label_list