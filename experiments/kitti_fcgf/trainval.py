import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from tqdm import tqdm

from vfmunsupreg.modules.sc2pcr.SC2_PCR import transform

from .config import common_parser, load_config
from .dataset import make_loader, sparse_scan
from .evaluator import BEST_METRICS, student_metrics, teacher_metrics
from .loss import RegistrationLoss
from .model import create_model
from .teacher import Teacher


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def adamw(parameters, config):
    return torch.optim.AdamW(
        parameters, lr=config["lr"], weight_decay=config["weight_decay"],
        betas=tuple(config.get("betas", (0.9, 0.999))),
    )


def cosine(config, progress):
    return config["min_lr"] + 0.5 * (config["lr"] - config["min_lr"]) * (
        1 + math.cos(math.pi * min(progress, 1))
    )


def step(optimizer, rate):
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def move_scans(batch, side, device):
    return [{key: value.to(device, non_blocking=True) for key, value in item[side].items()
             if torch.is_tensor(value)} for item in batch]


class Trainer:
    def __init__(self, config, data_root, weights, output_dir, resume):
        self.cfg = config
        self.device = torch.device("cuda")
        self.output_dir = output_dir
        self.train_loader = make_loader(config, data_root, "train")
        self.val_loader = make_loader(config, data_root, "val", (5, 30))
        self.student = create_model().to(self.device)
        self.teacher = Teacher(config, weights).to(self.device)
        self.loss = RegistrationLoss(config["loss"])
        self.student_opt = adamw(self.student.parameters(), config["student_optimizer"])
        self.warmup_opt = adamw(self.teacher.model.parameters(), config["student_optimizer"])
        self.adapter_opt = adamw(self.teacher.adapter.parameters(), config["adapter_optimizer"])
        self.start_epoch = 0
        self.student_updates = 0
        self.total_student_updates = self._planned_student_updates()
        self.best_metrics = {}
        self.first_student_epoch_teacher_ir = None
        if resume:
            self.load_checkpoint(resume)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != self.cfg:
            raise ValueError("Resume requires the same training configuration")
        self.student.load_state_dict(checkpoint["model"])
        self.teacher.model.load_state_dict(checkpoint["teacher"])
        self.teacher.adapter.load_state_dict(checkpoint["adapter"])
        self.student_opt.load_state_dict(checkpoint["student_optimizer"])
        self.warmup_opt.load_state_dict(checkpoint["warmup_optimizer"])
        self.adapter_opt.load_state_dict(checkpoint["adapter_optimizer"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.student_updates = checkpoint["student_updates"]
        self.best_metrics = checkpoint.get("best_metrics") or {"IR": checkpoint["best_ir"]}
        if checkpoint.get("teacher_metric_coordinates") == "native":
            self.first_student_epoch_teacher_ir = checkpoint.get("first_student_epoch_teacher_ir")

    def save_checkpoint(self, epoch, validation, teacher):
        improved = []
        for metric, is_better in BEST_METRICS.items():
            value = validation[metric]
            if metric not in self.best_metrics or is_better(value, self.best_metrics[metric]):
                self.best_metrics[metric] = value
                improved.append(f"best_{metric}.pth")
        if "best_IR.pth" in improved:
            improved.append("best.pth")
        state = {
            "epoch": epoch, "config": self.cfg, "model": self.student.state_dict(),
            "teacher": self.teacher.model.state_dict(), "adapter": self.teacher.adapter.state_dict(),
            "student_optimizer": self.student_opt.state_dict(),
            "warmup_optimizer": self.warmup_opt.state_dict(),
            "adapter_optimizer": self.adapter_opt.state_dict(),
            "student_updates": self.student_updates, "best_ir": self.best_metrics["IR"],
            "best_metrics": self.best_metrics, "validation": validation,
            "validation_ir": validation["IR"], "teacher_metrics": teacher,
            "teacher_metric_coordinates": "native",
            "first_student_epoch_teacher_ir": self.first_student_epoch_teacher_ir,
        }
        latest = self.output_dir / "latest.pth"
        temporary = self.output_dir / ".latest.pth.tmp"
        torch.save(state, temporary)
        temporary.replace(latest)
        for name in improved:
            temporary = self.output_dir / f".{name}.tmp"
            temporary.unlink(missing_ok=True)
            temporary.hardlink_to(latest)
            temporary.replace(self.output_dir / name)

    def _training_gap(self, epoch):
        data = self.cfg["data"]
        initial = data["initial_frame_gap"]
        final = data["final_frame_gap"]
        last_epoch = max(self.cfg["train"]["epochs"] - 1, 1)
        return initial, initial + (final - initial) * epoch // last_epoch

    def _planned_student_updates(self):
        train = self.cfg["train"]
        counts_by_gap = Counter(
            self._training_gap(epoch) for epoch in range(train["teacher_warmup_epochs"], train["epochs"])
        )
        dataset = self.train_loader.dataset
        total = 0
        for gap, epochs in counts_by_gap.items():
            dataset.set_training_gaps(*gap)
            total += epochs * len(self.train_loader)
        dataset.set_training_gaps(*self._training_gap(0))
        return total

    def _adapter_rate(self, epoch, fraction):
        config = self.cfg["adapter_optimizer"]
        warmup = self.cfg["train"]["teacher_warmup_epochs"]
        if epoch < warmup:
            return config["lr"] * (epoch + fraction) / warmup
        gap = self._training_gap(epoch)
        total = self.cfg["train"]["epochs"]
        stage_start = epoch
        while stage_start > warmup and self._training_gap(stage_start - 1) == gap:
            stage_start -= 1
        stage_end = epoch + 1
        while stage_end < total and self._training_gap(stage_end) == gap:
            stage_end += 1
        return cosine(config, (epoch - stage_start + fraction) / (stage_end - stage_start))

    def _student_rate(self):
        cfg = self.cfg["student_optimizer"]
        warmup = cfg["warmup_updates"]
        if self.student_updates < warmup:
            weight = self.student_updates / warmup
            return cfg["lr"] * (cfg["warmup_start_factor"] + weight * (1 - cfg["warmup_start_factor"]))
        decay_updates = max(self.total_student_updates - warmup - 1, 1)
        return cosine(cfg, (self.student_updates - warmup) / decay_updates)

    def _measure_teacher(self, sample, source, target, labels):
        pairs, estimate = labels
        if estimate is None:
            return teacher_metrics(source["points"], target["points"], pairs, None, None)

        dataset = self.train_loader.dataset
        truth = dataset.relative_pose(sample["sequence"], *sample["frames"])
        source_aug = sample["source"]["augmentation"]
        target_inverse = np.linalg.inv(sample["target"]["augmentation"])
        matrices = np.stack((truth, source_aug, np.linalg.inv(source_aug), target_inverse))
        truth, source_aug, source_inverse, target_inverse = torch.as_tensor(
            matrices, dtype=estimate.dtype, device=self.device
        )
        return teacher_metrics(
            transform(source["points"], source_inverse), transform(target["points"], target_inverse),
            pairs, target_inverse @ estimate @ source_aug, truth,
        )

    def train_epoch(self, epoch):
        train_cfg = self.cfg["train"]
        loss_cfg = self.cfg["loss"]
        warmup = epoch < train_cfg["teacher_warmup_epochs"]
        first_student_epoch = epoch == train_cfg["teacher_warmup_epochs"]
        if first_student_epoch:
            self.student.load_state_dict(self.teacher.model.state_dict())

        self.teacher.model.train(warmup).requires_grad_(warmup)
        self.teacher.adapter.train()
        self.student.train()
        minimum, maximum = self._training_gap(epoch)
        self.train_loader.dataset.set_training_gaps(minimum, maximum)
        total_batches = len(self.train_loader)
        accumulation = train_cfg["adapter_accumulation"]
        metrics = defaultdict(list)
        progress = tqdm(self.train_loader, desc=f"Epoch {epoch + 1} ({minimum}–{maximum} frames)")
        for index, batch in enumerate(progress):
            source, target = [move_scans(batch, side, self.device) for side in ("source", "target")]
            sparse_source = sparse_scan(source, self.device)
            sparse_target = sparse_scan(target, self.device)
            source_maps = self.teacher.visual_features(source)
            target_maps = self.teacher.visual_features(target)
            teacher_features0, balance0 = self.teacher.encode(sparse_source, source, source_maps)
            teacher_features1, balance1 = self.teacher.encode(sparse_target, target, target_maps)
            teacher_desc0 = teacher_features0.decomposed_features
            teacher_desc1 = teacher_features1.decomposed_features
            labels = [
                self.teacher.labeler(*items)
                for items in zip(batch, source, target, teacher_desc0, teacher_desc1, source_maps, target_maps)
            ]
            pairs = [pair_indices for pair_indices, _ in labels]
            teacher_loss = torch.stack([
                self.loss(s, t, labels) for s, t, labels in zip(teacher_desc0, teacher_desc1, pairs)
            ]).mean() + loss_cfg["load_weight"] * (balance0 + balance1) / 2
            window_size = min(accumulation, total_batches - (index // accumulation) * accumulation)
            (teacher_loss / window_size).backward()

            fraction = (index + 1) / total_batches
            if (index + 1) % accumulation == 0 or index + 1 == total_batches:
                torch.nn.utils.clip_grad_norm_(self.teacher.adapter.parameters(), train_cfg["adapter_clip_norm"])
                step(self.adapter_opt, self._adapter_rate(epoch, fraction))
                if warmup:
                    step(self.warmup_opt, self.cfg["student_optimizer"]["lr"])

            for items in zip(batch, source, target, labels):
                for name, value in self._measure_teacher(*items).items():
                    metrics[name].append(value)
            teacher_ir = f"{100 * fmean(metrics['Teacher IR']):.1f}%" if metrics["Teacher IR"] else "n/a"
            if warmup:
                progress.set_postfix({"teacher_loss": teacher_loss.detach().item(), "Teacher IR": teacher_ir})
                continue

            desc0 = self.student(sparse_source).decomposed_features
            desc1 = self.student(sparse_target).decomposed_features
            student_loss = torch.stack([
                self.loss.student(*items, loss_cfg["mat_weight"], loss_cfg["gram_weight"])
                for items in zip(desc0, desc1, teacher_desc0, teacher_desc1, pairs)
            ]).mean()
            student_loss.backward()
            step(self.student_opt, self._student_rate())
            self.student_updates += 1
            progress.set_postfix({
                "teacher_loss": teacher_loss.detach().item(),
                "student_loss": student_loss.detach().item(),
                "Teacher IR": teacher_ir,
            })

        if not warmup:
            self.teacher.update_backbone(self.student, train_cfg["ema_decay"])
        return {name: fmean(values) for name, values in metrics.items() if values}

    @torch.no_grad()
    def validate(self, epoch):
        model = self.teacher.model if epoch < self.cfg["train"]["teacher_warmup_epochs"] else self.student
        model.eval()
        metrics = defaultdict(list)
        rng = torch.Generator(device=self.device).manual_seed(self.cfg["seed"])
        for batch in tqdm(self.val_loader, desc="Validation"):
            source, target = [move_scans(batch, side, self.device) for side in ("source", "target")]
            desc0 = model(sparse_scan(source, self.device)).F
            desc1 = model(sparse_scan(target, self.device)).F
            pose = torch.as_tensor(batch[0]["transform"], device=self.device, dtype=torch.float32)
            scores = student_metrics(source[0]["points"], target[0]["points"], desc0, desc1, pose, rng)
            for name, value in scores.items():
                metrics[name].append(value)
        return {name: fmean(values) for name, values in metrics.items()}

    def run(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.start_epoch, self.cfg["train"]["epochs"]):
            seed_everything(self.cfg["seed"] + epoch)
            teacher = self.train_epoch(epoch)
            validation = self.validate(epoch)
            print(
                f"Epoch {epoch + 1} validation IR {100 * validation['IR']:.2f}%, "
                f"FMR {100 * validation['FMR']:.2f}%, RMSE {validation['RMSE']:.3f} m",
                flush=True,
            )
            teacher_summary = [
                f"{name} {100 * value:.2f}%" if name in {"Teacher IR", "Teacher Coverage", "Teacher RR"}
                else f"{name} {value:.3f}"
                for name, value in teacher.items()
            ]
            print(f"Epoch {epoch + 1} " + ", ".join(teacher_summary), flush=True)
            warmup = self.cfg["train"]["teacher_warmup_epochs"]
            if epoch < warmup:
                self.student.load_state_dict(self.teacher.model.state_dict())
            if epoch == warmup:
                self.first_student_epoch_teacher_ir = teacher.get("Teacher IR")
                if self.first_student_epoch_teacher_ir is not None:
                    print(f"tIR@1st student epoch {self.first_student_epoch_teacher_ir:.2%}", flush=True)
            self.save_checkpoint(epoch, validation, teacher)


def main():
    parser = common_parser("Train PROMOTER on KITTI")
    parser.add_argument("--vfm-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["seed"])
    Trainer(config, args.data_root, args.vfm_weights, args.output_dir, args.resume).run()


if __name__ == "__main__":
    main()
