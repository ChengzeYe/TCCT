import hydra
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from tcct.data import VolumeDataset
from tcct.model import TCCTModule


@hydra.main(version_base=None, config_path="config", config_name="train_tcct")
def main(cfg: DictConfig):
    torch.set_float32_matmul_precision(cfg.get("matmul_precision", "medium"))
    params = dict(cfg)

    dataset = VolumeDataset(
        train=True,
        data_path_train=params["data_path_train"],
        data_path_validation=params.get("data_path_validation"),
    )
    train_dataset, validation_dataset = train_test_split(
        dataset,
        test_size=params["test_size"],
        random_state=params.get("split_seed", 42),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=params.get("num_workers", 0),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=params.get("num_workers", 0),
    )

    model = TCCTModule(
        learning_rate=params["base_lr"],
        num_data=len(train_dataset),
        num_epoch=params["num_epochs"],
    )

    callbacks = [
        ModelCheckpoint(
            dirpath=params["checkpoints_path"],
            filename=params["checkpoint_filename"],
            verbose=True,
            monitor="Validation Loss",
            mode="min",
        ),
        EarlyStopping(
            monitor="Validation Loss",
            min_delta=1e-6,
            patience=params.get("early_stopping_patience", 50),
            mode="min",
        ),
    ]

    logger = None
    if params.get("use_wandb", False):
        logger = WandbLogger(
            project=params.get("wandb_project", "TCCT"),
            name=params["checkpoint_filename"] + f"_lr{params['base_lr']}",
            offline=params.get("wandb_offline", True),
        )
        logger.watch(model, log="parameters", log_freq=10)

    trainer = pl.Trainer(
        max_epochs=params["num_epochs"],
        callbacks=callbacks,
        logger=logger,
        accelerator=params.get("accelerator", "auto"),
        devices=params.get("devices", 1),
        precision=params.get("precision", 32),
        fast_dev_run=params.get("fast_dev_run", False),
        log_every_n_steps=1,
        gradient_clip_val=params.get("gradient_clip_val", 1.0),
        enable_checkpointing=True,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=validation_loader)

    plt.plot(model.train_loss_history, label="Training Loss")
    plt.plot(model.validation_loss_history, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("training_curve.png")


if __name__ == "__main__":
    main()
