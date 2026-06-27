import os
import io
import re
import PIL
import json
import h5py
import torch
import random
import numpy as np

from tqdm import tqdm
from functools import partial
from torch.utils.data import ConcatDataset
from torchvision.transforms import v2
from torchcodec.decoders import VideoDecoder
from utils.data_utils import index_episodes, index_episodes_egodex, get_robocoin_list
from utils.transforms import _make_transform, resize_with_pad, normalize_and_pad, pad_to_dim
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata, MultiLeRobotDataset
# from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata, MultiLeRobotDataset

# datasets>=3.x passes maps_as_pydicts into ExtensionArray.to_pylist(), but Array3D's
# implementation does not accept that kwarg (needed for UniVTAC marker columns).
try:
    from datasets.features.features import ArrayExtensionArray

    _array_ext_to_pylist = ArrayExtensionArray.to_pylist

    def _array_ext_to_pylist_compat(self, *args, **kwargs):
        return _array_ext_to_pylist(self)

    ArrayExtensionArray.to_pylist = _array_ext_to_pylist_compat
except ImportError:
    pass


def _to_tactile_marker_tensor(marker_data):
    if torch.is_tensor(marker_data):
        return marker_data.float()
    return torch.as_tensor(np.asarray(marker_data, dtype=np.float32))


def _stack_tactile_markers(item, keys, time_idx=None):
    """Stack left/right marker arrays into [num_sensors, 2, num_markers, 2]."""
    markers = []
    for key in keys:
        data = item[key] if time_idx is None else item[key][time_idx]
        markers.append(_to_tactile_marker_tensor(data))
    return torch.stack(markers, dim=0)


class LeRobotTrainDataset(torch.utils.data.Dataset):
    def __init__(
        self, 
        base_dataset,
        target_transform,
        primary_image_size,
        auxiliary_image_size,
        primary_image_key,
        auxiliary_image_key,
        norm_stats,
        model_args,
        language_dataset=None,
        instruction_dict=None,
        primary_depth_key=None,
        tactile_image_key=None,
        tactile_marker_key=None,
    ):
        self.dataset = base_dataset
        self.target_transform = target_transform
        self.primary_image_key = primary_image_key
        self.primary_depth_key = primary_depth_key
        self.auxiliary_image_key = auxiliary_image_key
        self.tactile_image_key = tactile_image_key or []
        self.tactile_marker_key = tactile_marker_key or []
        self.tactile_input_type = getattr(model_args, "tactile_input_type", "image")
        self.norm_stats = norm_stats
        self.model_args = model_args
        self.language_dataset = language_dataset
        self.instruction_dict = instruction_dict
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)
        self.tactile_image_transform = v2.Compose([
            lambda img: resize_with_pad(img, auxiliary_image_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        caption = "" if random.random() < 0.05 else (
            random.choice(self.instruction_dict[item["task"]])
            if self.instruction_dict else item["task"]
        )
        
        result = {'caption': caption}
        
        images = item[self.primary_image_key]
        target_images = images[1:-1] if self.model_args.use_history_obs else images[1:]
        result["target_images"] = [self.target_transform(img) for img in target_images]
        
        if "depth" in self.model_args.training_mode and self.primary_depth_key:
            target_depths = item[self.primary_depth_key][1:]
            result["target_depths"] = [self.target_transform(img) for img in target_depths]
      
        result["states"], _ = normalize_and_pad(item['observation.state'], self.norm_stats['observation.state'], self.model_args.max_state_dim)
        normalized_actions, action_mask = normalize_and_pad(item['action'], self.norm_stats["action"], self.model_args.max_action_dim)
        padded_actions = pad_to_dim(item['action'], self.model_args.max_action_dim)[0]
        result["actions"], result["action_mask"] = normalized_actions, action_mask

        sample_num, chunk_size = self.model_args.sample_num, self.model_args.chunk_size
        
        if "raw_action" in self.model_args.action_condition_type:
            # limits = torch.arange(0, sample_num + 1, device=normalized_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
            # result["action_cond"] = normalized_actions.unsqueeze(0) * (
            #     torch.arange(normalized_actions.shape[0], device=normalized_actions.device) < limits
            # ).unsqueeze(-1)
            limits = torch.arange(0, sample_num + 1, device=padded_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
            result["action_cond"] = padded_actions.unsqueeze(0) * (
                torch.arange(padded_actions.shape[0], device=padded_actions.device) < limits
            ).unsqueeze(-1)

        elif "learnable_action_token" in self.model_args.action_condition_type:
            limits = torch.arange(1, sample_num + 1, dtype=torch.float32).unsqueeze(1) * chunk_size // sample_num
            result["action_cond"] = (torch.arange(chunk_size, dtype=torch.float32) < limits).unsqueeze(-1)

        input_imgs = [(item[self.primary_image_key][0], self.primary_image_transform)]
        if self.model_args.use_history_obs:
            input_imgs.insert(0, (item[self.primary_image_key][-1], self.auxiliary_image_transform))

        if random.random() >= self.model_args.auxiliary_drop_thresh:
            # input_imgs += [(item[key], self.auxiliary_image_transform) for key in self.auxiliary_image_key]
            input_imgs +=[(item[key], self.auxiliary_image_transform) for key in self.auxiliary_image_key if key is not None]

        null_mask = torch.rand(len(input_imgs)) < 0
        result["input_images"] = [
            transform(torch.zeros_like(img) if mask and img is not None else img) 
            if img is not None else None
            for (img, transform), mask in zip(input_imgs, null_mask)
        ]

        if self.model_args.use_tactile_encoder:
            if self.tactile_input_type == "marker" and self.tactile_marker_key:
                if getattr(self.model_args, "predict_tactile", False):
                    result["tactile_markers"] = _stack_tactile_markers(
                        item, self.tactile_marker_key, time_idx=0
                    )
                    result["target_tactile_markers"] = torch.stack([
                        _stack_tactile_markers(item, self.tactile_marker_key, time_idx=t)
                        for t in range(self.model_args.chunk_size)
                    ], dim=0)
                else:
                    result["tactile_markers"] = _stack_tactile_markers(
                        item, self.tactile_marker_key
                    )
            elif self.tactile_image_key:
                if getattr(self.model_args, "predict_tactile", False):
                    # With predict_tactile, item[key] is a tactile trajectory [T, C, H, W];
                    # use t=0 as the late-fusion condition and t=0..T-1 as the target.
                    result["tactile_images"] = torch.stack([
                        self.tactile_image_transform(item[key][0]) for key in self.tactile_image_key
                    ], dim=0)
                    target_tactile = torch.stack([
                        torch.stack([
                            self.tactile_image_transform(item[key][t])
                            for key in self.tactile_image_key
                        ], dim=0)
                        for t in range(self.model_args.chunk_size)
                    ], dim=0)  # [T, num_tac, C, H, W]
                    result["target_tactile_images"] = target_tactile
                else:
                    result["tactile_images"] = torch.stack([
                        self.tactile_image_transform(item[key]) for key in self.tactile_image_key
                    ], dim=0)
        
        if self.language_dataset is not None:
            random_idx = random.randint(0, len(self.language_dataset) - 1)
            result["language_data"] = self.language_dataset[random_idx]

        return result

class LeRobotEvalDataset(torch.utils.data.Dataset):
    def __init__(
        self, 
        base_dataset,
        primary_image_size, 
        auxiliary_image_size,
        primary_image_key,
        auxiliary_image_key,
        norm_stats,
        model_args,
        instruction_dict,
        primary_depth_key=None,
        tactile_image_key=None,
        tactile_marker_key=None,
    ):
        self.dataset = base_dataset
        self.primary_image_key = primary_image_key
        self.primary_depth_key = primary_depth_key
        self.auxiliary_image_key = auxiliary_image_key
        self.tactile_image_key = tactile_image_key or []
        self.tactile_marker_key = tactile_marker_key or []
        self.tactile_input_type = getattr(model_args, "tactile_input_type", "image")
        self.norm_stats = norm_stats
        self.model_args = model_args
        self.instruction_dict = instruction_dict
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)
        self.tactile_image_transform = v2.Compose([
            lambda img: resize_with_pad(img, auxiliary_image_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        caption = random.choice(self.instruction_dict[item["task"]]) if self.instruction_dict else item["task"]
        
        result = {'caption': caption}

        images = item[self.primary_image_key]
        result["target_images"] = images[1:-1] if self.model_args.use_history_obs else images[1:]
        
        if "depth" in self.model_args.training_mode and self.primary_depth_key:
            result["target_depths"] = item[self.primary_depth_key][1:]

        result["states"], _ = normalize_and_pad(item['observation.state'], self.norm_stats['observation.state'], self.model_args.max_state_dim)
        normalized_actions, action_mask = normalize_and_pad(item['action'], self.norm_stats["action"], self.model_args.max_action_dim)
        padded_actions = pad_to_dim(item['action'], self.model_args.max_action_dim)[0]
        result["actions"], result["action_mask"] = normalized_actions, action_mask
        
        sample_num, chunk_size = self.model_args.sample_num, self.model_args.chunk_size
        if "raw_action" in self.model_args.action_condition_type:
            # limits = torch.arange(0, sample_num + 1, device=normalized_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
            # result["action_cond"] = normalized_actions.unsqueeze(0) * (
            #     torch.arange(normalized_actions.shape[0], device=normalized_actions.device) < limits
            # ).unsqueeze(-1)
            limits = torch.arange(0, sample_num + 1, device=padded_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
            result["action_cond"] = padded_actions.unsqueeze(0) * (
                torch.arange(padded_actions.shape[0], device=padded_actions.device) < limits
            ).unsqueeze(-1)

        elif "learnable_action_token" in self.model_args.action_condition_type:
            limits = torch.arange(1, sample_num + 1, dtype=torch.float32).unsqueeze(1) * chunk_size // sample_num
            result["action_cond"] = (torch.arange(chunk_size, dtype=torch.float32) < limits).unsqueeze(-1)

        input_imgs = [(item[self.primary_image_key][0], self.primary_image_transform)]
        if self.model_args.use_history_obs:
            input_imgs.insert(0, (item[self.primary_image_key][-1], self.auxiliary_image_transform))

        if random.random() > self.model_args.auxiliary_drop_thresh:
            # input_imgs += [(item[key], self.auxiliary_image_transform) for key in self.auxiliary_image_key]
            input_imgs +=[(item[key], self.auxiliary_image_transform) for key in self.auxiliary_image_key if key is not None]

        result["input_images"] = [
            transform(img) if img is not None else None
            for (img, transform) in input_imgs
        ]
        if self.model_args.use_tactile_encoder:
            if self.tactile_input_type == "marker" and self.tactile_marker_key:
                if getattr(self.model_args, "predict_tactile", False):
                    result["tactile_markers"] = _stack_tactile_markers(
                        item, self.tactile_marker_key, time_idx=0
                    )
                    result["target_tactile_markers"] = torch.stack([
                        _stack_tactile_markers(item, self.tactile_marker_key, time_idx=t)
                        for t in range(self.model_args.chunk_size)
                    ], dim=0)
                else:
                    result["tactile_markers"] = _stack_tactile_markers(
                        item, self.tactile_marker_key
                    )
            elif self.tactile_image_key:
                if getattr(self.model_args, "predict_tactile", False):
                    result["tactile_images"] = torch.stack([
                        self.tactile_image_transform(item[key][0]) for key in self.tactile_image_key
                    ], dim=0)
                    result["target_tactile_images"] = torch.stack([
                        torch.stack([
                            self.tactile_image_transform(item[key][t])
                            for key in self.tactile_image_key
                        ], dim=0)
                        for t in range(self.model_args.chunk_size)
                    ], dim=0)  # [T, num_tac, C, H, W]
                else:
                    result["tactile_images"] = torch.stack([
                        self.tactile_image_transform(item[key]) for key in self.tactile_image_key
                    ], dim=0)
        return result


class EgodexRawDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path, model_args):
        self.chunk_size = model_args.chunk_size
        self.sample_num = model_args.sample_num
        self.history_obs_step = model_args.history_obs_step if model_args.use_history_obs else None
        
        self.dataset_path_list, self.raw_episode_lens = index_episodes_egodex(dataset_path)
        self.effective_episode_lens = [max(0, len - self.chunk_size) for len in self.raw_episode_lens]
        self.cumulative_len = np.cumsum(self.effective_episode_lens)

    def __len__(self):
        return sum(self.effective_episode_lens)
    
    def _locate_transition(self, index):
        assert index < self.cumulative_len[-1], f"Index {index} out of bounds"
        episode_index = np.argmax(self.cumulative_len > index)
        start_ts = index - (self.cumulative_len[episode_index] - self.effective_episode_lens[episode_index])
        return int(episode_index), int(start_ts)

    def __getitem__(self, idx):
        
        episode_id, frame_id = self._locate_transition(idx)
        hdf5_file = self.dataset_path_list[episode_id]
        mp4_file = hdf5_file[:-5] + '.mp4' 
        
        with h5py.File(hdf5_file, "r") as root:
            if root.attrs['llm_type'] == 'reversible':
                direction = root.attrs['which_llm_description']
                lang_instruct = root.attrs['llm_description' if direction == '1' else 'llm_description2'] 
            else:
                lang_instruct = root.attrs['llm_description']
        
        frames = VideoDecoder(mp4_file, device='cpu')
            
        history_idx = max(0, frame_id - self.history_obs_step) if self.history_obs_step else None
        target_idxs = [frame_id + self.chunk_size] +[
            frame_id + int(self.chunk_size * j / max(1, self.sample_num)) 
            for j in range(1, self.sample_num + 1)
        ]
        
        return {
            "history_image": frames[history_idx] if history_idx is not None else None,
            "current_image": frames[frame_id],
            "target_images": [frames[i] for i in target_idxs],
            "caption": lang_instruct
        }


class EgodexDatasetWrapper(torch.utils.data.Dataset):
    def __init__(
        self, 
        raw_dataset, 
        target_transform, 
        primary_image_size,
        auxiliary_image_size,
        model_args, 
        is_train=True
    ):
        self.dataset = raw_dataset
        self.target_transform = target_transform
        self.model_args = model_args
        self.is_train = is_train
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        caption = "" if (self.is_train and random.random() < 0.05) else item["caption"]
        input_images = [(item["current_image"], self.primary_image_transform)]
        if self.model_args.use_history_obs:
            input_images.insert(0, (item["history_image"], self.auxiliary_image_transform))
        
        null_mask = torch.rand(len(input_images)) < 0
        input_images = [
            transform(torch.zeros_like(img) if mask and img is not None else img) 
            if img is not None else None
            for (img, transform), mask in zip(input_images, null_mask)
        ]
        
        target_images = item["target_images"]
        if self.is_train:
            target_images = [self.target_transform(img) for img in target_images]

        action_cond = torch.zeros(
            self.model_args.sample_num + 1, 
            self.model_args.chunk_size, 
            self.model_args.max_action_dim
        )

        return {
            "caption": caption,
            "input_images": input_images,
            "target_images": target_images,
            "action_cond": action_cond
        }


class VideoRawDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path, model_args):
        self.chunk_size = model_args.chunk_size
        self.sample_num = model_args.sample_num
        self.history_obs_step = model_args.history_obs_step if model_args.use_history_obs else None
        
        self.dataset_path_list, self.raw_episode_lens, self.captions = index_episodes(dataset_path)
        self.effective_episode_lens = [max(0, len - self.chunk_size) for len in self.raw_episode_lens]
        self.cumulative_len = np.cumsum(self.effective_episode_lens)

    def __len__(self):
        return sum(self.effective_episode_lens)
    
    def _locate_transition(self, index):
        assert index < self.cumulative_len[-1], f"Index {index} out of bounds"
        episode_index = np.argmax(self.cumulative_len > index)
        start_ts = index - (self.cumulative_len[episode_index] - self.effective_episode_lens[episode_index])
        return int(episode_index), int(start_ts)

    def __getitem__(self, idx):
        
        episode_id, frame_id = self._locate_transition(idx)
        mp4_file = self.dataset_path_list[episode_id]
        caption = self.captions[episode_id]

        frames = VideoDecoder(mp4_file, device='cpu')
            
        history_idx = max(0, frame_id - self.history_obs_step) if self.history_obs_step else None
        if "raw_action" in self.model_args.action_condition_type:
            target_idxs = [frame_id + self.chunk_size] +[
                frame_id + int(self.chunk_size * j / max(1, self.sample_num)) 
                for j in range(1, self.sample_num + 1)
            ]
        elif "learnable_action_token" in self.model_args.action_condition_type:
            target_idxs = [
                frame_id + int(self.chunk_size * j / self.sample_num) 
                for j in range(1, self.sample_num + 1)
            ]
        else:
            target_idxs = [frame_id + self.chunk_size]
        
        return {
            "history_image": frames[history_idx] if history_idx is not None else None,
            "current_image": frames[frame_id],
            "target_images": [frames[i] for i in target_idxs],
            "caption": caption
        }
        

class VideoDatasetWrapper(torch.utils.data.Dataset):
    def __init__(
        self, 
        raw_dataset, 
        target_transform, 
        primary_image_size,
        auxiliary_image_size,
        instruction_dict,
        model_args, 
        is_train=True
    ):
        self.dataset = raw_dataset
        self.target_transform = target_transform
        self.model_args = model_args
        self.is_train = is_train
        self.instruction_dict = instruction_dict
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        caption = random.choice(self.instruction_dict[item["caption"]]) if self.instruction_dict else item["caption"]
        caption = "" if (self.is_train and random.random() < 0.05) else caption
            
        input_images = [(item["current_image"], self.primary_image_transform)]
        if self.model_args.use_history_obs:
            input_images.insert(0, (item["history_image"], self.auxiliary_image_transform))
        
        null_mask = torch.rand(len(input_images)) < 0
        input_images = [
            transform(torch.zeros_like(img) if mask and img is not None else img) 
            if img is not None else None
            for (img, transform), mask in zip(input_images, null_mask)
        ]
        
        target_images = item["target_images"]
        if self.is_train:
            target_images = [self.target_transform(img) for img in target_images]
        
        action_cond = None
        sample_num, chunk_size = self.model_args.sample_num, self.model_args.chunk_size
        if "learnable_action_token" in self.model_args.action_condition_type:
            limits = torch.arange(1, sample_num + 1, dtype=torch.float32).unsqueeze(1) * chunk_size // sample_num
            action_cond = (torch.arange(chunk_size, dtype=torch.float32) < limits).unsqueeze(-1)


        return {
            "caption": caption,
            "input_images": input_images,
            "target_images": target_images,
            "action_cond": action_cond
        }


def _collate_fn(batch, tokenize_func, tokenizer, model_args):
    input_images = [example.get("input_images") for example in batch]
    return_dict = {"input_images": input_images}

    if model_args.use_tactile_encoder:
        tactile_input_type = getattr(model_args, "tactile_input_type", "image")
        if tactile_input_type == "marker":
            tactile_markers = [example.get("tactile_markers") for example in batch]
            if any(item is not None for item in tactile_markers):
                if not all(item is not None for item in tactile_markers):
                    raise ValueError("Some samples are missing tactile_markers while use_tactile_encoder is enabled.")
                return_dict["tactile_markers"] = torch.stack(tactile_markers, dim=0)

            if getattr(model_args, "predict_tactile", False):
                target_tactile = [example.get("target_tactile_markers") for example in batch]
                if any(item is not None for item in target_tactile):
                    if not all(item is not None for item in target_tactile):
                        raise ValueError(
                            "Some samples are missing target_tactile_markers while predict_tactile is enabled."
                        )
                    return_dict["target_tactile_markers"] = torch.stack(target_tactile, dim=0)
        else:
            tactile_images = [example.get("tactile_images") for example in batch]
            if any(item is not None for item in tactile_images):
                if not all(item is not None for item in tactile_images):
                    raise ValueError("Some samples are missing tactile_images while use_tactile_encoder is enabled.")
                return_dict["tactile_images"] = torch.stack(tactile_images, dim=0)

            if getattr(model_args, "predict_tactile", False):
                target_tactile = [example.get("target_tactile_images") for example in batch]
                if any(item is not None for item in target_tactile):
                    if not all(item is not None for item in target_tactile):
                        raise ValueError("Some samples are missing target_tactile_images while predict_tactile is enabled.")
                    # [B, T, num_tac, C, H, W]
                    return_dict["target_tactile_images"] = torch.stack(target_tactile, dim=0)
    
    if "image" in model_args.training_mode:
        return_dict["target_images"] = torch.stack([item for example in batch for item in example["target_images"]])
        if  model_args.action_condition_type in ["raw_action", "learnable_action_token"]:
            return_dict["action_cond"] = torch.cat([torch.as_tensor(example["action_cond"]) for example in batch], dim=0)
        if "depth" in model_args.training_mode:
            return_dict["target_depths"] = torch.stack([item for example in batch for item in example["target_depths"]])
    
    if "action" in model_args.training_mode:
        return_dict["actions"] = torch.stack([
            example["actions"] if isinstance(example["actions"], torch.Tensor) 
            else torch.tensor(example["actions"])
            for example in batch
        ])
        return_dict["action_mask"] = torch.stack([
            example["action_mask"] if isinstance(example["action_mask"], torch.Tensor) 
            else torch.tensor(example["action_mask"])
            for example in batch
        ])
        return_dict["states"] = torch.stack([
            example["states"] if isinstance(example["states"], torch.Tensor) 
            else torch.tensor(example["states"])
            for example in batch
        ])

    captions = [example["caption"] for example in batch]
    language_data = [example.get("language_data") for example in batch] if "language" in model_args.training_mode else None

    if any(imgs is not None for imgs in input_images):
        (
            return_dict["input_ids"],
            return_dict["attention_mask"],
            return_dict["pixel_values"],
            return_dict["image_sizes"],
            return_dict["language_data"],
        ) = tokenize_func(tokenizer, captions, input_images, language_data=language_data, training_mode=model_args.training_mode)
    else:
        return_dict["input_ids"], return_dict["attention_mask"] = tokenize_func(
            tokenizer, captions, training_mode=model_args.training_mode
        )
    return return_dict


def get_train_datasets(data_args, training_args, model_args, tokenize_func, tokenizer):
    target_transform = v2.Compose([
        lambda img: resize_with_pad(img, data_args.target_image_size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5], [0.5]),
    ])
    ground_truth_transform = _make_transform(data_args.primary_image_size)

    collate_fn = partial(
        _collate_fn, 
        tokenize_func=tokenize_func, 
        tokenizer=tokenizer, 
        model_args=model_args,
    )

    if "egodex" in data_args.train_datasets:
        train_dataset = EgodexRawDataset(data_args.dataset_root_dir, model_args)        
        random.seed(training_args.data_seed)
        eval_dataset = torch.utils.data.Subset(
            train_dataset,
            random.sample(range(len(train_dataset)), min(len(train_dataset), training_args.world_size))
        )
        
        train_dataset = EgodexDatasetWrapper(
            train_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            model_args=model_args,
            is_train=True
        )
        
        eval_dataset = EgodexDatasetWrapper(
            eval_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            model_args=model_args,
            is_train=False
        )
        
        src_idx = 1 if model_args.use_history_obs else 0
        src_images = [ground_truth_transform(sample["input_images"][src_idx]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]
        gt_depths = None
    
    elif "robotwin_video" in data_args.train_datasets:
        train_dataset = VideoRawDataset(data_args.dataset_root_dir, model_args)        
        random.seed(training_args.data_seed)
        eval_dataset = torch.utils.data.Subset(
            train_dataset,
            random.sample(range(len(train_dataset)), training_args.world_size)
        )
        
        with open(model_args.instruction_folder_path, 'r', encoding='utf-8') as f:
            instruction_dict = json.load(f)
        
        train_dataset = VideoDatasetWrapper(
            train_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            instruction_dict=instruction_dict,
            model_args=model_args,
            is_train=True
        )
        
        eval_dataset = VideoDatasetWrapper(
            eval_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            instruction_dict=instruction_dict,
            model_args=model_args,
            is_train=False
        )
        
        src_idx = 1 if model_args.use_history_obs else 0
        src_images = [ground_truth_transform(sample["input_images"][src_idx]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]
        gt_depths = None
        

    elif "custom_lerobot" in data_args.train_datasets:
        train_dataset, norm_stats, primary_image_key, auxiliary_image_key, tactile_image_key, tactile_marker_key = load_custom_lerobot_dataset(
            data_args, model_args, training_args
        )
        random.seed(training_args.data_seed)
        eval_dataset = torch.utils.data.Subset(
            train_dataset,
            random.sample(range(len(train_dataset)), training_args.world_size)
        )

        train_dataset = LeRobotTrainDataset(
            base_dataset=train_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=None,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            language_dataset=None,
            instruction_dict=None,
            tactile_image_key=tactile_image_key,
            tactile_marker_key=tactile_marker_key,
        )

        eval_dataset = LeRobotEvalDataset(
            base_dataset=eval_dataset,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=None,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            instruction_dict=None,
            tactile_image_key=tactile_image_key,
            tactile_marker_key=tactile_marker_key,
        )

        src_idx = 1 if model_args.use_history_obs else 0
        src_images = [ground_truth_transform(sample["input_images"][src_idx]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]
        gt_depths = None

    elif "libero" in data_args.train_datasets:
        train_dataset, norm_stats, primary_image_key, auxiliary_image_key = load_libero_dataset(data_args, model_args, training_args)
        random.seed(training_args.data_seed)
        eval_dataset = torch.utils.data.Subset(
            train_dataset,
            random.sample(range(len(train_dataset)), training_args.world_size)
        )
        
        train_dataset = LeRobotTrainDataset(
            base_dataset=train_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=None,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            language_dataset=None,
            instruction_dict=None
        )
        
        eval_dataset = LeRobotEvalDataset(
            base_dataset=eval_dataset,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=None,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            instruction_dict=None
        )

        src_idx = 1 if model_args.use_history_obs else 0
        src_images = [ground_truth_transform(sample["input_images"][src_idx]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]
        gt_depths = (
            [ground_truth_transform(sample["target_depths"][0]) for sample in eval_dataset]
            if "depth" in model_args.training_mode else None
        )


    elif "piper" in data_args.train_datasets:
        train_dataset, norm_stats, primary_image_key, auxiliary_image_key = load_piper_dataset(data_args, model_args, training_args)
        random.seed(training_args.data_seed)
        eval_dataset = torch.utils.data.Subset(
            train_dataset,
            random.sample(range(len(train_dataset)), training_args.world_size)
        )
        
        train_dataset = LeRobotTrainDataset(
            base_dataset=train_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=None,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            language_dataset=None,
            instruction_dict=None
        )
        
        eval_dataset = LeRobotEvalDataset(
            base_dataset=eval_dataset,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=None,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            instruction_dict=None
        )

        src_idx = 1 if model_args.use_history_obs else 0
        src_images = [ground_truth_transform(sample["input_images"][src_idx]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]
        gt_depths = (
            [ground_truth_transform(sample["target_depths"][0]) for sample in eval_dataset]
            if "depth" in model_args.training_mode else None
        )

    elif "robotwin" in data_args.train_datasets:
        train_dataset, norm_stats, instruction_dict, primary_image_key, primary_depth_key, auxiliary_image_key = \
            load_robotwin_dataset(data_args, model_args, training_args)

        random.seed(training_args.data_seed)
        eval_dataset = torch.utils.data.Subset(
            train_dataset,
            random.sample(range(len(train_dataset)), training_args.world_size)
        )
        
        language_dataset = load_language_dataset(data_args, training_args) if "language" in model_args.training_mode else None

        train_dataset = LeRobotTrainDataset(
            base_dataset=train_dataset,
            target_transform=target_transform,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=primary_depth_key,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            language_dataset=language_dataset,
            instruction_dict=instruction_dict
        )
        eval_dataset = LeRobotEvalDataset(
            base_dataset=eval_dataset,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            primary_depth_key=primary_depth_key,
            auxiliary_image_key=auxiliary_image_key,
            norm_stats=norm_stats,
            model_args=model_args,
            instruction_dict=instruction_dict
        )

        src_idx = 1 if model_args.use_history_obs else 0
        src_images = [ground_truth_transform(sample["input_images"][src_idx]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]
        gt_depths = (
            [ground_truth_transform(sample["target_depths"][0]) for sample in eval_dataset]
            if "depth" in model_args.training_mode else None
        )
    
    elif "robocoin" in data_args.train_datasets:
        target_robots = [
            "AgiBot-g1", "AIRBOT_MMK2", "alpha_bot_2", "Cobot_Magic", 
            "G1edu-u3", "Galbot_g1", "R1_Lite", "Split_aloha", "Tianqin_A2"
        ]
        robocoin_list = get_robocoin_list(data_args.dataset_root_dir, target_robots)
        
        language_dataset = load_language_dataset(data_args, training_args) if "language" in model_args.training_mode else None
        train_list, eval_list = [], []
        
        random.seed(training_args.data_seed)        
        eval_indices = set(
            random.sample(
                range(len(robocoin_list)), 
                min(len(robocoin_list), training_args.world_size)
            )
        )

        for idx, robot_dataset in enumerate(robocoin_list):
            train_dataset, norm_stats, primary_image_key, auxiliary_image_key = \
                load_robocoin_dataset(robot_dataset, data_args, model_args, training_args)
        
            train_list.append(
                LeRobotTrainDataset(
                    base_dataset=train_dataset,
                    target_transform=target_transform,
                    primary_image_size=data_args.primary_image_size,
                    auxiliary_image_size=data_args.auxiliary_image_size,
                    primary_image_key=primary_image_key,
                    primary_depth_key=None,
                    auxiliary_image_key=auxiliary_image_key,
                    norm_stats=norm_stats,
                    model_args=model_args,
                    language_dataset=language_dataset,
                    instruction_dict=None
                )
            )
            
            if idx in eval_indices:
                eval_dataset = torch.utils.data.Subset(
                    train_dataset,
                    random.sample(range(len(train_dataset)), 1)
                )
                eval_list.append(
                    LeRobotEvalDataset(
                        base_dataset=eval_dataset,
                        primary_image_size=data_args.primary_image_size,
                        auxiliary_image_size=data_args.auxiliary_image_size,
                        primary_image_key=primary_image_key,
                        primary_depth_key=None,
                        auxiliary_image_key=auxiliary_image_key,
                        norm_stats=norm_stats,
                        model_args=model_args,
                        instruction_dict=None
                    )
                )
        
        train_dataset = ConcatDataset(train_list)
        eval_dataset = ConcatDataset(eval_list)

        src_idx = 1 if model_args.use_history_obs else 0
        src_images = [ground_truth_transform(sample["input_images"][src_idx]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"][0]) for sample in eval_dataset]
        gt_depths = (
            [ground_truth_transform(sample["target_depths"][0]) for sample in eval_dataset]
            if "depth" in model_args.training_mode else None
        )

    return train_dataset, eval_dataset, gt_images, gt_depths, src_images, collate_fn


def load_language_dataset(data_args, training_args):
    language_dataset_dir = data_args.language_dataset_dir
    language_dataset = []
    
    json_dir = os.path.join(language_dataset_dir, "json_files")
    images_dir = os.path.join(language_dataset_dir, 'images')
    
    for json_file in os.listdir(json_dir):
        if not json_file.endswith('.json'):
            continue
        
        json_name = os.path.splitext(json_file)[0]
        
        # if json_name not in "allava":
        #     continue
    
        json_path = os.path.join(json_dir, json_file)
        
        with open(json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)

        for item in json_data:
            messages = item.get('messages')
            images = item.get('images')

            images = [os.path.join(images_dir, json_name, img) for img in images] if images else None

            language_dataset.append({
                'messages': messages,
                'images': images
            })
    random.seed(training_args.data_seed)
    random.shuffle(language_dataset)
    return language_dataset


def _find_lerobot_repos(root_dir):
    if os.path.isdir(os.path.join(root_dir, "meta")):
        return [root_dir]

    repo_ids = []
    for current_root, dirs, _ in os.walk(root_dir):
        if "meta" in dirs:
            repo_ids.append(current_root)
            dirs[:] = []

    repo_ids = sorted(set(repo_ids))
    if not repo_ids:
        raise FileNotFoundError(
            f"No LeRobot dataset repo found under {root_dir}. "
            "Expected a dataset directory containing meta/."
        )
    return repo_ids


def load_custom_lerobot_dataset(data_args, model_args, training_args):
    repo_roots = _find_lerobot_repos(data_args.dataset_root_dir)
    repo_ids = [os.path.basename(repo_root.rstrip(os.sep)) for repo_root in repo_roots]
    ds_meta = LeRobotDatasetMetadata(repo_ids[0], root=repo_roots[0])
    if not ds_meta.camera_keys:
        raise ValueError(f"No camera keys found in LeRobot metadata: {repo_roots[0]}")

    camera_keys = list(ds_meta.camera_keys)
    primary_image_key = data_args.primary_image_key or camera_keys[0]
    auxiliary_image_key = (
        list(data_args.auxiliary_image_keys)
        if data_args.auxiliary_image_keys is not None
        else list(camera_keys[1:3])
    )
    tactile_input_type = getattr(model_args, "tactile_input_type", "image")
    if tactile_input_type == "marker":
        tactile_image_key = []
        tactile_marker_key = list(data_args.tactile_marker_keys or [])
    else:
        tactile_image_key = list(data_args.tactile_image_keys or [])
        tactile_marker_key = []

    selected_keys = [primary_image_key] + auxiliary_image_key + tactile_image_key
    missing_keys = [key for key in selected_keys if key not in camera_keys]
    if missing_keys:
        raise ValueError(
            f"Configured image key(s) not found in {repo_roots[0]}: {missing_keys}. "
            f"Available camera keys: {camera_keys}"
        )

    if tactile_input_type == "marker" and tactile_marker_key:
        available_features = list(ds_meta.features.keys())
        missing_marker_keys = [key for key in tactile_marker_key if key not in available_features]
        if missing_marker_keys:
            raise ValueError(
                f"Configured tactile marker key(s) not found in {repo_roots[0]}: {missing_marker_keys}. "
                f"Available features: {available_features}"
            )

    with open(data_args.norm_stats_path, "r") as f:
        all_norm_stats = json.load(f)
    norm_stats = all_norm_stats[data_args.unnorm_key]

    common_ts = [0] + [
        model_args.chunk_size * i / (model_args.sample_num * ds_meta.fps)
        for i in range(1, model_args.sample_num + 1)
    ]

    if "raw_action" in model_args.action_condition_type:
        common_ts.insert(1, model_args.chunk_size / ds_meta.fps)
    if model_args.use_history_obs:
        common_ts.append(-model_args.history_obs_step / ds_meta.fps)

    delta_timestamps = {
        primary_image_key: list(common_ts),
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    # When jointly predicting a future tactile trajectory, fetch the tactile frames
    # aligned with the action chunk (t = 0 .. chunk_size-1). The current frame (t=0)
    # is reused as the late-fusion condition.
    if model_args.use_tactile_encoder and getattr(model_args, "predict_tactile", False):
        tactile_ts = [t / ds_meta.fps for t in range(model_args.chunk_size)]
        tactile_keys = tactile_marker_key if tactile_input_type == "marker" else tactile_image_key
        for key in tactile_keys:
            delta_timestamps[key] = list(tactile_ts)

    max_episodes_per_repo = getattr(data_args, "max_episodes_per_repo", None)
    episodes = None
    if max_episodes_per_repo is not None and max_episodes_per_repo > 0:
        episode_indices = list(range(max_episodes_per_repo))
        if len(repo_ids) == 1:
            episodes = episode_indices
        else:
            episodes = {repo_id: episode_indices for repo_id in repo_ids}

    dataset_cls = LeRobotDataset if len(repo_ids) == 1 else MultiLeRobotDataset
    if len(repo_roots) == 1:
        dataset = dataset_cls(
            repo_ids[0],
            root=repo_roots[0],
            delta_timestamps=delta_timestamps,
            episodes=episodes,
        )
    else:
        common_root = os.path.commonpath(repo_roots)
        dataset = dataset_cls(
            repo_ids,
            root=common_root,
            delta_timestamps=delta_timestamps,
            episodes=episodes,
        )

    return dataset, norm_stats, primary_image_key, auxiliary_image_key, tactile_image_key, tactile_marker_key


def load_libero_dataset(data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata(
        # os.path.join(data_args.dataset_root_dir, "libero_spatial_no_noops_lerobot")
        os.path.join(data_args.dataset_root_dir, "libero_10_no_noops_lerobot")
    )
    primary_image_key, wrist_image_key = ds_meta.camera_keys[0], ds_meta.camera_keys[1]
    
    with open(data_args.norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    norm_stats = norm_stats[data_args.unnorm_key]

    common_ts = [0] + [
        model_args.chunk_size * i / (model_args.sample_num * ds_meta.fps) 
        for i in range(1, model_args.sample_num + 1)
    ]

    if "raw_action" in model_args.action_condition_type:
        common_ts.insert(1, model_args.chunk_size / ds_meta.fps)
    if model_args.use_history_obs:
        common_ts.append(-model_args.history_obs_step / ds_meta.fps)

    delta_timestamps = {
        primary_image_key: list(common_ts),
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    dataset = MultiLeRobotDataset(
        # repo_ids = [
        #     os.path.join(data_args.dataset_root_dir, item) 
        #         for item in os.listdir(data_args.dataset_root_dir) 
        #     if os.path.isdir(os.path.join(data_args.dataset_root_dir, item))
        # ],
        repo_ids = [
            "/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/mantis_libero_lerobot/libero_10_no_noops_lerobot"
        ],
        delta_timestamps=delta_timestamps,
    )

    return dataset, norm_stats, primary_image_key, [wrist_image_key]


# def load_robotwin_dataset(data_args, model_args, training_args):
#     ds_meta_dir = data_args.dataset_root_dir
#     while not os.path.isdir(os.path.join(ds_meta_dir, "meta")):
#         sub_dirs = [
#             os.path.join(ds_meta_dir, d) 
#             for d in os.listdir(ds_meta_dir) 
#             if os.path.isdir(os.path.join(ds_meta_dir, d))
#         ]
#         ds_meta_dir = sub_dirs[0]
    
#     ds_meta = LeRobotDatasetMetadata(ds_meta_dir)
#     primary_image_key, left_wrist_image_key, right_wrist_image_key = \
#         ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2]
        
#     primary_depth_key = None

#     with open(data_args.norm_stats_path, 'r') as f:
#         norm_stats = json.load(f)
#     norm_stats = norm_stats[data_args.unnorm_key]

#     common_ts = [0] + [
#         model_args.chunk_size * i / (model_args.sample_num * ds_meta.fps) 
#         for i in range(1, model_args.sample_num + 1)
#     ]

#     if "raw_action" in model_args.action_condition_type:
#         common_ts.insert(1, model_args.chunk_size / ds_meta.fps)
#     if model_args.use_history_obs:
#         common_ts.append(-model_args.history_obs_step / ds_meta.fps)

#     delta_timestamps = {
#         primary_image_key: list(common_ts),
#         "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
#     }

#     if os.path.isdir(os.path.join(data_args.dataset_root_dir, "meta")):
#         repo_ids = [data_args.dataset_root_dir]
#     else:
#         repo_ids = [
#             os.path.join(data_args.dataset_root_dir, task, cat)
#             for task in next(os.walk(data_args.dataset_root_dir))[1]
#             for cat in ("aloha-agilex_clean_50", "aloha-agilex_randomized_500")
#         ]

#     dataset = MultiLeRobotDataset(
#         repo_ids=repo_ids,
#         delta_timestamps=delta_timestamps,
#         video_backend="pyav"
#     )

#     with open(model_args.instruction_folder_path, 'r', encoding='utf-8') as f:
#         instruction_dict = json.load(f)

#     return dataset, norm_stats, instruction_dict, primary_image_key, primary_depth_key, [left_wrist_image_key, right_wrist_image_key]



def load_robotwin_dataset(data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata("/inspire/hdd/project/qproject-fundationmodel/yangyi-253108120173/yangyi/datasets/robotwin-clean-and-aug-lerobot/lerobot_robotwin_eef_clean_50/adjust_bottle-demo_clean_collect_200-50")
    primary_image_key, left_wrist_image_key, right_wrist_image_key = \
        ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2]
        
    primary_depth_key = None

    with open(data_args.norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    norm_stats = norm_stats[data_args.unnorm_key]

    common_ts = [0] + [
        model_args.chunk_size * i / (model_args.sample_num * ds_meta.fps) 
        for i in range(1, model_args.sample_num + 1)
    ]

    if "raw_action" in model_args.action_condition_type:
        common_ts.insert(1, model_args.chunk_size / ds_meta.fps)
    if model_args.use_history_obs:
        common_ts.append(-model_args.history_obs_step / ds_meta.fps)

    delta_timestamps = {
        primary_image_key: list(common_ts),
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    target_folders = ["lerobot_robotwin_eef_aug_500", "lerobot_robotwin_eef_clean_50"]
    repo_ids = []

    for folder_name in target_folders:
        full_target_path = os.path.join(data_args.dataset_root_dir, folder_name)

        if os.path.exists(full_target_path) and os.path.isdir(full_target_path):
            for item in os.listdir(full_target_path):
                sub_path = os.path.join(full_target_path, item)
                if os.path.isdir(sub_path):
                    repo_ids.append(sub_path)

    dataset = MultiLeRobotDataset(
        repo_ids=repo_ids,
        delta_timestamps=delta_timestamps,
        # video_backend="pyav"
    )

    with open(model_args.instruction_folder_path, 'r', encoding='utf-8') as f:
        instruction_dict = json.load(f)

    return dataset, norm_stats, instruction_dict, primary_image_key, primary_depth_key, [left_wrist_image_key, right_wrist_image_key]



def load_piper_dataset(data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata(data_args.dataset_root_dir)
    primary_image_key, left_wrist_image_key, right_wrist_image_key = \
        ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2]

    with open(data_args.norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    norm_stats = norm_stats[data_args.unnorm_key]

    common_ts = [0] + [
        model_args.chunk_size * i / (model_args.sample_num * ds_meta.fps) 
        for i in range(1, model_args.sample_num + 1)
    ]

    if "raw_action" in model_args.action_condition_type:
        common_ts.insert(1, model_args.chunk_size / ds_meta.fps)
    if model_args.use_history_obs:
        common_ts.append(-model_args.history_obs_step / ds_meta.fps)

    delta_timestamps = {
        primary_image_key: list(common_ts),
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    dataset = LeRobotDataset(
        data_args.dataset_root_dir,
        delta_timestamps=delta_timestamps,
        video_backend="pyav"
    )

    return dataset, norm_stats, primary_image_key, [left_wrist_image_key, right_wrist_image_key]



def load_robocoin_dataset(robot_dataset, data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata(robot_dataset)

    with open(data_args.camera_keys_path, 'r') as f:
        camera_keys = json.load(f)
    camera_keys = camera_keys[os.path.basename(robot_dataset)]
    primary_image_key, left_wrist_image_key, right_wrist_image_key = (*camera_keys, None, None, None)[:3]

    with open(data_args.norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    norm_stats = norm_stats[os.path.basename(robot_dataset)]

    common_ts = [0] + [
        model_args.chunk_size * i / (model_args.sample_num * ds_meta.fps) 
        for i in range(1, model_args.sample_num + 1)
    ]

    if "raw_action" in model_args.action_condition_type:
        common_ts.insert(1, model_args.chunk_size / ds_meta.fps)
    if model_args.use_history_obs:
        common_ts.append(-model_args.history_obs_step / ds_meta.fps)

    delta_timestamps = {
        primary_image_key: list(common_ts),
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    dataset = LeRobotDataset(
        robot_dataset,
        delta_timestamps=delta_timestamps,
    )

    return dataset, norm_stats, primary_image_key, [left_wrist_image_key, right_wrist_image_key]
