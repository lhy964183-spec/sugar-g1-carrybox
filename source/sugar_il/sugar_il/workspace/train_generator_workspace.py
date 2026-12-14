if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import contextlib
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import tqdm
import numpy as np
import pickle

from sugar_il.common.pytorch_util import dict_apply
from sugar_il.workspace.base_workspace import BaseWorkspace
from sugar_il.policy.generator import Generator
from sugar_il.dataset.base_dataset import BaseLowdimDataset
from sugar_il.env_runner.generator_runner import GeneratorRunner
from sugar_il.common.checkpoint_util import TopKCheckpointManager
from sugar_il.common.json_logger import JsonLogger
from sugar_il.model.diffusion.ema_model import EMAModel
from sugar_il.model.common.lr_scheduler import get_scheduler
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainGeneratorWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf):
        super().__init__(cfg)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        self.model: Generator
        self.model = hydra.utils.instantiate(cfg.policy)

        self.ema_model: Generator = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        if cfg.policy.start_ckpt_path is not None:
            print(f"Starting from checkpoint {cfg.policy.start_ckpt_path}")
            payload = self.load_checkpoint(
                path=cfg.policy.start_ckpt_path,
                exclude_keys=('optimizer',),
                include_keys=(),
                map_location='cpu',
            )
            if cfg.training.use_ema and 'ema_model' not in payload['state_dicts']:
                self.ema_model = copy.deepcopy(self.model)

        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # Apply debug overrides before lr_scheduler / training step calculations
        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
        
        # Set GPU device before initializing accelerator
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        project_config = ProjectConfiguration(
            project_dir=self.output_dir,
            logging_dir=os.path.join(self.output_dir,"tb")
        )
        # Auto-select BF16 on Ampere/Ada/Blackwell (A100/L4/G4) and FP16 on Turing (T4, sm_75)
        if torch.cuda.is_available():
            mixed_precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            mixed_precision = "no"
        accelerator = Accelerator(
            log_with='tensorboard', # wandb
            project_config=project_config,
            mixed_precision=mixed_precision,
            device_placement=True
        )

        if accelerator.is_main_process:
            print(f"Using mixed precision: {accelerator.mixed_precision}")
            print(f"Using device: {accelerator.device}")
            print(f"Local rank: {local_rank}")
            if torch.cuda.is_available():
                print(f"CUDA Device: {torch.cuda.get_device_name(local_rank)}")
                print(f"CUDA Capability: {torch.cuda.get_device_capability(local_rank)}")

        # wandb_cfg = OmegaConf.to_container(cfg.logging, resolve=True)
        # wandb_cfg.pop('project')
        # wandb_cfg['mode'] = "offline"
        accelerator.init_trackers(
            project_name=cfg.logging.project,
            # config=OmegaConf.to_container(cfg, resolve=True),
            # init_kwargs={"wandb": wandb_cfg}
        )

        self.model.to(accelerator.device)
        self.optimizer = self.model.get_optimizer(**cfg.optimizer)

        if cfg.training.use_ema and self.ema_model is None:
            self.ema_model = copy.deepcopy(self.model)
        # configure dataset
        dataset: BaseLowdimDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)

        # compute normalizer on the main process and save to disk
        normalizer_path = os.path.join(self.output_dir, 'normalizer.pkl')
        if accelerator.is_main_process:
            normalizer = dataset.get_normalizer()
            with open(normalizer_path, 'wb') as f:
                pickle.dump(normalizer, f)

        # load normalizer on all processes
        accelerator.wait_for_everyone()
        with open(normalizer_path, 'rb') as f:
            normalizer = pickle.load(f)

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        # Pre-fetch a fixed validation sampling batch on the main process before
        # accelerator.prepare() so main-process sampling never iterates a DDP-sharded
        # DataLoaderShard alone (which deadlocks NCCL when shuffle=True and desyncs workers).
        val_sampling_batch = None
        if accelerator.is_main_process and len(val_dataset) > 0:
            val_sample_loader = DataLoader(
                val_dataset,
                batch_size=min(cfg.val_dataloader.batch_size, len(val_dataset)),
                shuffle=False,
                num_workers=0,
            )
            val_sampling_batch = next(iter(val_sample_loader))

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)
            self.ema_model.to(accelerator.device)

        # resume training from latest checkpoint if requested
        if cfg.training.resume:
            latest_ckpt_path = self.get_checkpoint_path()
            if latest_ckpt_path.is_file():
                if accelerator.is_main_process:
                    print(f"Resuming from checkpoint {latest_ckpt_path}")
                payload = self.load_checkpoint(
                    path=latest_ckpt_path,
                    include_keys=self.include_keys,
                    map_location=accelerator.device,
                )
                if cfg.training.use_ema and 'ema_model' not in payload['state_dicts']:
                    self.ema_model.load_state_dict(self.model.state_dict())

        # configure lr scheduler
        if cfg.training.num_epochs is None:
            raise ValueError("training.num_epochs must be specified when training.debug is False")
        # Under Accelerate with split_batches=False, each AcceleratedScheduler.step() advances the
        # underlying LR scheduler by num_processes steps to match the unsharded len(train_dataloader).
        effective_processes = 1 if accelerator.split_batches else accelerator.num_processes
        steps_per_epoch = len(train_dataloader)
        if cfg.training.max_train_steps is not None:
            steps_per_epoch = min(steps_per_epoch, cfg.training.max_train_steps * effective_processes)
        num_training_steps = max(
            1, (steps_per_epoch * cfg.training.num_epochs) // cfg.training.gradient_accumulate_every
        )
        scheduler_step = self.global_step // cfg.training.gradient_accumulate_every
        lr_scheduler_step = scheduler_step * effective_processes
        if lr_scheduler_step > 0:
            for group in self.optimizer.param_groups:
                group.setdefault('initial_lr', cfg.optimizer.lr)
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=num_training_steps,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=lr_scheduler_step - 1
        )

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)
            if scheduler_step > 0:
                ema.optimization_step = scheduler_step

        # configure env
        env_runner: GeneratorRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, GeneratorRunner)

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # accelerator
        train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler = accelerator.prepare(
            train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler
        )
        device = accelerator.device
        if self.ema_model is not None:
            self.ema_model.to(device)

        # save batch for sampling
        train_sampling_batch = None

        # training loop
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        log_context = JsonLogger(log_path) if accelerator.is_main_process else contextlib.nullcontext()
        with log_context as json_logger:
            for local_epoch_idx in range(self.epoch, cfg.training.num_epochs):
                self.model.train()

                step_log = dict()

                train_losses = list()
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                        leave=False, mininterval=cfg.training.tqdm_interval_sec,
                        disable=not accelerator.is_main_process) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # device transfer
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        # always use the latest batch
                        train_sampling_batch = batch

                        # compute loss
                        raw_loss = self.model(batch, training=True)
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        accelerator.backward(loss)

                        # step optimizer
                        if (self.global_step + 1) % cfg.training.gradient_accumulate_every == 0:
                            accelerator.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()

                            # update ema
                            if cfg.training.use_ema:
                                ema.step(accelerator.unwrap_model(self.model))

                        # logging
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': lr_scheduler.get_last_lr()[0]
                        }

                        is_last_batch = (batch_idx == (len(train_dataloader) - 1)) or (
                            cfg.training.max_train_steps is not None
                            and batch_idx >= (cfg.training.max_train_steps - 1)
                        )
                        if not is_last_batch:
                            # log of last step is combined with validation and rollout
                            accelerator.log(step_log, step=self.global_step)
                            if json_logger is not None:
                                json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and batch_idx >= (cfg.training.max_train_steps-1):
                            break

                # at the end of each epoch
                # replace train_loss with epoch average
                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss

                # ========= eval for this epoch ==========
                self.model.eval()
                policy = accelerator.unwrap_model(self.model)
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()

                # run rollout
                if (self.epoch % cfg.training.rollout_every) == 0:
                    runner_log = env_runner.run(policy)
                    # log all
                    step_log.update(runner_log)

                # run validation
                if (self.epoch % cfg.training.val_every) == 0 and len(val_dataloader) > 0:
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec, 
                                disable=not accelerator.is_main_process) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                val_model = policy if cfg.training.use_ema else self.model
                                with accelerator.autocast():
                                    loss = val_model(batch, training=False)
                                val_losses.append(loss)
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        
                        if len(val_losses) > 0:
                            # Collect validation losses from all processes
                            val_losses = torch.stack(val_losses)
                            val_losses = accelerator.gather(val_losses)
                            
                            # Calculate mean loss on main process
                            if accelerator.is_main_process:
                                val_loss = torch.mean(val_losses).item()
                                step_log['val_loss'] = val_loss

                # def log_action_mse(step_log, category, pred_action, gt_action):
                #     B, T, _ = pred_action.shape
                #     pred_action = pred_action.view(B, T, -1)
                #     gt_action = gt_action.view(B, T, -1)
                #     step_log[f'{category}_action_mse_error'] = torch.nn.functional.mse_loss(pred_action, gt_action)
                def log_action_mse(step_log, category, pred_action, gt_action):
                    B, T, D = pred_action.shape
                    overall_mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                    step_log[f'{category}_action_mse_error'] = overall_mse.item()

                    dim_mse = torch.mean((pred_action - gt_action)**2, dim=(0, 1))
                    
                    for i in range(D):
                        step_log[f'{category}_action_mse_dim_{i}'] = dim_mse[i].item()
                # run diffusion sampling on a training batch
                if (self.epoch % cfg.training.sample_every) == 0 and accelerator.is_main_process:
                    with torch.no_grad():
                        if train_sampling_batch is not None:
                            # sample trajectory from training set, and evaluate difference
                            batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                            gt_action = batch['action']
                            if cfg.training.gen_attn_map:
                                train_sample_attn_maps_dir = os.path.join(self.output_dir, 'train_sample_attn_maps')
                                os.makedirs(train_sample_attn_maps_dir, exist_ok=True)
                                output_path = os.path.join(train_sample_attn_maps_dir, f'{self.epoch}.pkl')
                            else:
                                output_path = None
                            pred_action = policy.predict_action(batch['obs'], output_path)
                            log_action_mse(step_log, 'train', pred_action, gt_action)
                            del batch, gt_action, pred_action

                        if val_sampling_batch is not None:
                            batch = dict_apply(val_sampling_batch, lambda x: x.to(device, non_blocking=True))
                            gt_action = batch['action']
                            if cfg.training.gen_attn_map:
                                val_sample_attn_maps_dir = os.path.join(self.output_dir, 'val_sample_attn_maps')
                                os.makedirs(val_sample_attn_maps_dir, exist_ok=True)
                                output_path = os.path.join(val_sample_attn_maps_dir, f'{self.epoch}.pkl')
                            else:
                                output_path = None
                            pred_action = policy.predict_action(batch['obs'], output_path)
                            log_action_mse(step_log, 'val', pred_action, gt_action)
                            del batch, gt_action, pred_action
                
                # checkpoint (eval / best / periodic epoch checkpoints use completed epoch index)
                completed_epoch = self.epoch
                if (completed_epoch % cfg.training.checkpoint_every) == 0 and accelerator.is_main_process:
                    # unwrap the model to save ckpt
                    model_ddp = self.model
                    self.model = accelerator.unwrap_model(self.model)

                    # sanitize metric names
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    
                    # Wait for any background save thread before TopK manager removes old checkpoints.
                    self.wait_for_saving_thread()
                    if topk_manager.monitor_key == 'val_loss' and 'val_loss' not in metric_dict and len(val_dataloader) == 0:
                        metric_dict['val_loss'] = metric_dict['train_loss']
                    topk_ckpt_path = (
                        topk_manager.get_ckpt_path(metric_dict)
                        if topk_manager.monitor_key in metric_dict
                        else None
                    )

                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path, exclude_keys=('optimizer',))

                    # recover the DDP model
                    self.model = model_ddp

                # Save model at specific epochs without affecting best model saving
                if (completed_epoch % 100 == 0) and accelerator.is_main_process:
                    model_ddp = self.model
                    self.model = accelerator.unwrap_model(self.model)
                    save_dir = os.path.join(self.output_dir, 'epoch_checkpoints')
                    os.makedirs(save_dir, exist_ok=True)
                    self.save_checkpoint(
                        path=os.path.join(save_dir, f'epoch={completed_epoch}.ckpt'),
                        exclude_keys=('optimizer',),
                    )
                    self.model = model_ddp

                # ========= eval end for this epoch ==========
                # end of epoch
                # log of last step is combined with validation and rollout
                accelerator.log(step_log, step=self.global_step)
                if json_logger is not None:
                    json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

                # Save resumable latest checkpoint/snapshot AFTER advancing epoch & global_step
                # (with optimizer state intact) so resume=True continues at the exact next epoch/step.
                if (completed_epoch % cfg.training.checkpoint_every) == 0 and accelerator.is_main_process:
                    if cfg.checkpoint.save_last_ckpt or cfg.checkpoint.save_last_snapshot:
                        model_ddp = self.model
                        self.model = accelerator.unwrap_model(self.model)
                        try:
                            if cfg.checkpoint.save_last_ckpt:
                                self.save_checkpoint(exclude_keys=())
                            if cfg.checkpoint.save_last_snapshot:
                                opt_wrapped = self.optimizer
                                self.optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
                                try:
                                    self.save_snapshot()
                                finally:
                                    self.optimizer = opt_wrapped
                        finally:
                            self.model = model_ddp

                if accelerator.num_processes > 1 and (
                    (completed_epoch % cfg.training.sample_every) == 0
                    or (completed_epoch % cfg.training.checkpoint_every) == 0
                    or (completed_epoch % 100) == 0
                ):
                    accelerator.wait_for_everyone()

        self.wait_for_saving_thread()
        if accelerator.num_processes > 1:
            accelerator.wait_for_everyone()
        accelerator.end_training()

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    OmegaConf.resolve(cfg)
    workspace = TrainGeneratorWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
