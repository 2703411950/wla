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
from torchvision.transforms import v2
from torchcodec.decoders import VideoDecoder
from datasets import Dataset, Features, Image, Value
from utils.data_utils import index_episodes
from utils.transforms import _make_transform, resize_with_pad, normalize_and_pad
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata, MultiLeRobotDataset


class LeRobotTrainDataset(torch.utils.data.Dataset):
    def __init__(
        self, 
        base_dataset,
        target_transform,
        primary_image_size,
        auxiliary_image_size,
        primary_image_key,
        auxiliary_image_key,
        task_map,
        norm_stats,
        model_args,
        language_dataset=None,
        instruction_dict=None,
        primary_depth_key=None,
    ):
        self.dataset = base_dataset
        self.target_transform = target_transform
        self.primary_image_key = primary_image_key
        self.primary_depth_key = primary_depth_key
        self.auxiliary_image_key = auxiliary_image_key
        self.task_map = task_map
        self.norm_stats = norm_stats
        self.model_args = model_args
        self.language_dataset = language_dataset
        self.instruction_dict = instruction_dict
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]

        caption = "" if random.random() < 0.05 else random.choice(self.instruction_dict[item["task"]])
        result = {'caption': caption}
        
        images = item[self.primary_image_key]
        target_images = images[1:-1] if self.model_args.use_history_obs else images[1:]
        result["target_images"] = [self.target_transform(img) for img in target_images]
        
        if "depth" in self.model_args.training_mode and self.primary_depth_key:
            target_depths = item[self.primary_depth_key][1:]
            result["target_depths"] = [self.target_transform(img) for img in target_depths]

        states = item['observation.state']        
        result["states"] = normalize_and_pad(states, self.norm_stats['observation.state'], self.model_args.max_state_dim)
        actions = item['action']
        normalized_actions = normalize_and_pad(actions, self.norm_stats["action"], self.model_args.max_action_dim)
        result["actions"] = normalized_actions

        sample_num, chunk_size = self.model_args.sample_num, self.model_args.chunk_size
        limits = torch.arange(0, sample_num + 1, device=normalized_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
        result["action_cond"] = normalized_actions.unsqueeze(0) * (
            torch.arange(normalized_actions.shape[0], device=normalized_actions.device) < limits
        ).unsqueeze(-1)

        input_imgs = [(item[self.primary_image_key][0], self.primary_image_transform)]
        if self.model_args.use_history_obs:
            input_imgs.insert(0, (item[self.primary_image_key][-1], self.auxiliary_image_transform))

        if random.random() >= self.model_args.aux_drop_thresh:
            input_imgs += [(item[key], self.auxiliary_image_transform) for key in self.auxiliary_image_key]

        null_mask = torch.rand(len(input_imgs)) < 0
        result["input_images"] = [
            transform(torch.zeros_like(img) if mask and img is not None else img) 
            if img is not None else None
            for (img, transform), mask in zip(input_imgs, null_mask)
        ]
        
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
        task_map,
        norm_stats,
        model_args,
        instruction_dict,
        primary_depth_key=None
    ):
        self.dataset = base_dataset
        self.primary_image_key = primary_image_key
        self.primary_depth_key = primary_depth_key
        self.auxiliary_image_key = auxiliary_image_key
        self.task_map = task_map
        self.norm_stats = norm_stats
        self.model_args = model_args
        self.instruction_dict = instruction_dict
        self.primary_image_transform = _make_transform(primary_image_size)
        self.auxiliary_image_transform = _make_transform(auxiliary_image_size)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        caption = random.choice(self.instruction_dict[item["task"]])
        result = {'caption': caption}

        images = item[self.primary_image_key]
        result["target_images"] = images[1:-1] if self.model_args.use_history_obs else images[1:]
        
        if "depth" in self.model_args.training_mode and self.primary_depth_key:
            result["target_depths"] = item[self.primary_depth_key][1:]
        
        states = item['observation.state']
        result["states"] = normalize_and_pad(states, self.norm_stats['observation.state'], self.model_args.max_state_dim)

        actions = item['action']
        normalized_actions = normalize_and_pad(actions, self.norm_stats["action"], self.model_args.max_action_dim)
        
        sample_num, chunk_size = self.model_args.sample_num, self.model_args.chunk_size
        limits = torch.arange(0, sample_num + 1, device=normalized_actions.device).unsqueeze(1) * chunk_size // max(1, sample_num)
        result["action_cond"] = normalized_actions.unsqueeze(0) * (
            torch.arange(normalized_actions.shape[0], device=normalized_actions.device) < limits
        ).unsqueeze(-1)

        input_imgs = [(item[self.primary_image_key][0], self.primary_image_transform)]
        if self.model_args.use_history_obs:
            input_imgs.insert(0, (item[self.primary_image_key][-1], self.auxiliary_image_transform))

        if random.random() > self.model_args.aux_drop_thresh:
            input_imgs += [(item[key], self.auxiliary_image_transform) for key in self.auxiliary_image_key]

        result["input_images"] = [
            transform(img) if img is not None else None
            for (img, transform) in input_imgs
        ]
        return result


class EgodexRawDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path, model_args):
        self.chunk_size = model_args.chunk_size
        self.sample_num = model_args.sample_num
        self.history_obs_step = model_args.history_obs_step if model_args.use_history_obs else None
        
        self.dataset_path_list, self.raw_episode_lens = index_episodes(dataset_path)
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


def _load_image(item):
    src = io.BytesIO(item["bytes"]) if item["bytes"] is not None else item["path"]
    return PIL.Image.open(src).convert("RGB")


def _delete_keys_except(batch, except_keys):
    keys_to_delete = [key for key in list(batch.keys()) if key not in except_keys]
    for key in keys_to_delete:
        del batch[key]
    return batch


def _editing_process_fn(batch, target_transform, target_image_size):
    input_image_transform = _make_transform(target_image_size)
    input_images = [_load_image(img) for img in batch["source_image"]]
    target_images = [_load_image(img) for img in batch["target_image"]]

    batch["target_images"] = [target_transform(img) if img is not None else None for img in target_images]

    rand_probs = torch.rand((len(target_images), 1))
    null_image_mask = rand_probs <= 0.1
    input_images = [
        PIL.Image.new("RGB", (img.width, img.height)) if null_image_mask[i] else img
        for i, img in enumerate(input_images)
    ]

    batch["input_images"] = [
        input_image_transform(img) if img is not None else None
        for img in input_images
    ]

    _delete_keys_except(batch, ["target_images", "input_images", "caption", "actions"])
    return batch


def _editing_eval_process_fn(batch, target_image_size):
    target_image_transform = _make_transform(target_image_size)
    batch["input_images"] = [
        target_image_transform(image) if image is not None else None 
        for image in batch["source_image"]
    ]
    
    _delete_keys_except(batch, ["input_images", "caption"])
    return batch


def _collate_fn(batch, tokenize_func, tokenizer, model_args):
    input_images = [example.get("input_images") for example in batch]
    return_dict = {"input_images": input_images}
    
    if "image" in model_args.training_mode:
        return_dict["target_images"] = torch.stack([item for example in batch for item in example["target_images"]])
        return_dict["action_cond"] = torch.cat([torch.as_tensor(example["action_cond"]) for example in batch], dim=0)
        if "depth" in model_args.training_mode:
            return_dict["target_depths"] = torch.stack([item for example in batch for item in example["target_depths"]])
    
    if "action" in model_args.training_mode:
        return_dict["actions"] = torch.stack([
            example["actions"] if isinstance(example["actions"], torch.Tensor) 
            else torch.tensor(example["actions"])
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

    if "ssv2" in data_args.train_datasets:
        train_dataset = load_ssv2_dataset(data_args, model_args, training_args)
        eval_dataset = train_dataset.select(range(training_args.world_size))

        editing_process_fn = partial(
            _editing_process_fn,
            target_transform=target_transform,
            target_image_size=data_args.target_image_size,
        )
        editing_eval_process_fn = partial(
            _editing_eval_process_fn,
            target_image_size=data_args.target_image_size,
        )

        train_dataset = train_dataset.cast_column("source_image", Image(decode=False))
        train_dataset = train_dataset.cast_column("target_image", Image(decode=False))
        train_dataset.set_transform(editing_process_fn)
        train_dataset = train_dataset.shuffle(seed=training_args.data_seed)
        
        eval_dataset = eval_dataset.cast_column("source_image", Image(decode=True))
        eval_dataset = eval_dataset.cast_column("target_image", Image(decode=True))

        gt_images = [ground_truth_transform(img.convert("RGB")) for img in eval_dataset["target_image"]]
        src_images = [ground_truth_transform(img.convert("RGB")) for img in eval_dataset["source_image"]]
        eval_dataset.set_transform(editing_eval_process_fn)

    elif "egodex" in data_args.train_datasets:
        train_dataset = EgodexRawDataset(data_args.dataset_root_dir, model_args)        
        random.seed(training_args.data_seed)
        eval_dataset = torch.utils.data.Subset(
            train_dataset,
            random.sample(range(len(train_dataset)), training_args.world_size)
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
        
        

    elif "droid" in data_args.train_datasets:
        train_dataset, task_map, norm_stats, primary_image_key, auxiliary_image_key = load_droid_dataset(data_args, model_args, training_args)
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
            auxiliary_image_key=auxiliary_image_key,
            task_map=task_map,
            norm_stats=norm_stats,
            model_args=model_args,
            language_dataset=language_dataset
        )
        eval_dataset = LeRobotEvalDataset(
            base_dataset=eval_dataset,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            auxiliary_image_key=auxiliary_image_key,
            task_map=task_map,
            norm_stats=norm_stats,
            model_args=model_args,
        )

        src_images = [ground_truth_transform(sample["input_images"][0]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"]) for sample in eval_dataset]
    
    elif "libero" in data_args.train_datasets:
        train_dataset, task_map, norm_stats, primary_image_key, auxiliary_image_key = load_libero_dataset(data_args, model_args, training_args)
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
            auxiliary_image_key=auxiliary_image_key,
            task_map=task_map,
            norm_stats=norm_stats,
            model_args=model_args,
        )
        eval_dataset = LeRobotEvalDataset(
            base_dataset=eval_dataset,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            auxiliary_image_key=auxiliary_image_key,
            task_map=task_map,
            norm_stats=norm_stats,
            model_args=model_args,
        )

        src_images = [ground_truth_transform(sample["input_images"][0]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"]) for sample in eval_dataset]

    elif "aloha" in data_args.train_datasets:
        train_dataset, norm_stats, primary_image_key, auxiliary_image_key = load_aloha_dataset(data_args, model_args, training_args)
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
            auxiliary_image_key=auxiliary_image_key,
            task_map=None,
            norm_stats=norm_stats,
            model_args=model_args,
            language_dataset=language_dataset
        )
        eval_dataset = LeRobotEvalDataset(
            base_dataset=eval_dataset,
            primary_image_size=data_args.primary_image_size,
            auxiliary_image_size=data_args.auxiliary_image_size,
            primary_image_key=primary_image_key,
            auxiliary_image_key=auxiliary_image_key,
            task_map=None,
            norm_stats=norm_stats,
            model_args=model_args,
        )

        src_images = [ground_truth_transform(sample["input_images"][0]) for sample in eval_dataset]
        gt_images = [ground_truth_transform(sample["target_images"]) for sample in eval_dataset]

    elif "robotwin" in data_args.train_datasets:
        train_dataset, task_map, norm_stats, instruction_dict, primary_image_key, primary_depth_key, auxiliary_image_key = \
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
            task_map=task_map,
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
            task_map=task_map,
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

    return train_dataset, eval_dataset, gt_images, gt_depths, src_images, collate_fn


def load_ssv2_dataset(data_args, model_args, training_args):
    src_paths, tgt_paths, captions = [], [], []

    train_json_path = os.path.join(data_args.dataset_root_dir, "labels", "train.json")
    val_json_path = os.path.join(data_args.dataset_root_dir, "labels", "validation.json")
    
    extracted_frames_dir = os.path.join(data_args.dataset_root_dir, "frames")
    with open(train_json_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(val_json_path, 'r', encoding='utf-8') as f:
        val_data = json.load(f)
    all_data = train_data + val_data
    id_to_instruction = {item["id"]: item["label"] for item in all_data}

    for video_id, instruction in id_to_instruction.items():
        video_dir = os.path.join(extracted_frames_dir, video_id)

        img_files = sorted(
            [f for f in os.listdir(video_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))],
            key=lambda x: int(os.path.splitext(x)[0])
        )
        
        selected_imgs = img_files
        for timestep_gap in range(1, 6 + 1):
            caption = f"Instruction: {instruction}. Generate the updated image observation after {timestep_gap} timesteps."
            for i in range(len(selected_imgs)):
                tgt_index = i + timestep_gap
                if tgt_index >= len(selected_imgs):
                    break
                src_paths.append(os.path.join(video_dir, selected_imgs[i]))
                tgt_paths.append(os.path.join(video_dir, selected_imgs[tgt_index]))
                captions.append(caption)

    data_dict = {
        "source_image": src_paths, 
        "target_image": tgt_paths,
        "caption": captions, 
    }
    features = Features({
        "source_image": Image(),
        "target_image": Image(),
        "caption": Value("string"),
    })
    return Dataset.from_dict(data_dict, features=features).shuffle(seed=training_args.data_seed)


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


def load_droid_dataset(data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata(data_args.dataset_root_dir)
    primary_image_key, wrist_image_key = ds_meta.camera_keys[1], ds_meta.camera_keys[0]
    
    tasks_path = os.path.join(data_args.dataset_root_dir, "meta", "tasks.jsonl")
    with open(tasks_path, 'r', encoding='utf-8') as f:
        task_map = {data["task_index"]: data["task"] for data in map(json.loads, f)}
    
    episodes_success_path = os.path.join(data_args.dataset_root_dir, "meta", "episodes_success.json")
    with open(episodes_success_path, 'r') as f:
        episodes_success = json.load(f)
    
    norm_stats_path = os.path.join(data_args.dataset_root_dir, "meta", "stats.json")
    with open(norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    
    delta_timestamps = {
        primary_image_key: [0, model_args.chunk_size / ds_meta.fps],
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    dataset = LeRobotDataset(
        data_args.dataset_root_dir,
        episodes=episodes_success['success_indices'],
        delta_timestamps=delta_timestamps
    )

    return dataset, task_map, norm_stats, primary_image_key, [wrist_image_key]


def load_libero_dataset(data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata(data_args.dataset_root_dir)
    primary_image_key, wrist_image_key = ds_meta.camera_keys[0], ds_meta.camera_keys[1]
    
    tasks_path = os.path.join(data_args.dataset_root_dir, "meta", "tasks.jsonl")
    with open(tasks_path, 'r', encoding='utf-8') as f:
        task_map = {data["task_index"]: data["task"] for data in map(json.loads, f)}

    with open(data_args.norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    norm_stats = norm_stats[data_args.unnorm_key]

    delta_timestamps = {
        primary_image_key: [0, model_args.chunk_size / ds_meta.fps],
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    # if "libero_10" in data_args.dataset_root_dir:
    #     dataset = LeRobotDataset(
    #         data_args.dataset_root_dir,
    #         episodes=[idx for idx in range(391) if idx != 210],
    #         delta_timestamps=delta_timestamps
    #     )
    # else:

    dataset = LeRobotDataset(
        data_args.dataset_root_dir,
        episodes=[idx for idx in range(1717) if idx != 1536],
        delta_timestamps=delta_timestamps
    )

    return dataset, task_map, norm_stats, primary_image_key, [wrist_image_key]


def load_aloha_dataset(data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata(os.path.join(data_args.dataset_root_dir, '7'))
    primary_image_key, wrist_image_key = ds_meta.camera_keys[0], ds_meta.camera_keys[2]
    
    with open(data_args.norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    norm_stats = norm_stats[data_args.unnorm_key]

    delta_timestamps = {
        primary_image_key: [0, model_args.chunk_size / ds_meta.fps],
        
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }

    dataset = MultiLeRobotDataset(
        repo_ids = [
            os.path.join(data_args.dataset_root_dir, item) 
                for item in os.listdir(data_args.dataset_root_dir) 
            if os.path.isdir(os.path.join(data_args.dataset_root_dir, item))
        ],
        delta_timestamps=delta_timestamps
    )

    return dataset, norm_stats, primary_image_key, [wrist_image_key]


def load_robotwin_dataset(data_args, model_args, training_args):
    ds_meta = LeRobotDatasetMetadata("/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/datasets/RoboTwin-LeRobot-v3.0/click_bell/aloha-agilex_clean_50")
    primary_image_key, left_wrist_image_key, right_wrist_image_key = \
        ds_meta.camera_keys[0], ds_meta.camera_keys[1], ds_meta.camera_keys[2]
        
    primary_depth_key = None
    task_map = None

    with open(data_args.norm_stats_path, 'r') as f:
        norm_stats = json.load(f)
    norm_stats = norm_stats[data_args.unnorm_key]

    common_ts = [0, model_args.chunk_size / ds_meta.fps] + \
        [model_args.chunk_size * i / (model_args.sample_num * ds_meta.fps) for i in range(1, model_args.sample_num + 1)]

    delta_timestamps = {
        primary_image_key: list(common_ts),
        "action": [t / ds_meta.fps for t in range(model_args.chunk_size)],
    }
    if model_args.use_history_obs:
        delta_timestamps[primary_image_key].append(-model_args.history_obs_step / ds_meta.fps)

    repo_ids =[
        os.path.join(data_args.dataset_root_dir, task, cat)
        for task in next(os.walk(data_args.dataset_root_dir))[1]
        for cat in ("aloha-agilex_clean_50", "aloha-agilex_randomized_500")
    ]
        
    # repo_ids = [
    #     "/inspire/hdd/project/robot-dna/sujiadi-p-sujiadi/cyy/datasets/RoboTwin-LeRobot-v3.0/click_bell/aloha-agilex_clean_50",
    # ]

    dataset = MultiLeRobotDataset(
        repo_ids=repo_ids,
        delta_timestamps=delta_timestamps,
        video_backend="pyav"
    )
    
    with open(model_args.instruction_folder_path, 'r', encoding='utf-8') as f:
        instruction_dict = json.load(f)

    return dataset, task_map, norm_stats, instruction_dict, primary_image_key, primary_depth_key, [left_wrist_image_key, right_wrist_image_key]
