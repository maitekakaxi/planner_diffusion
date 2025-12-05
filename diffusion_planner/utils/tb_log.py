import os
from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    """
    Logger that supports both TensorBoard and optionally wandb logging.
    """
    
    def __init__(self, name, notes, args, wandb_resume_id=None, save_path=None, rank=0):
        """
        Initialize the logger.
        
        Args:
            name: Name of the run
            notes: Notes for the run
            args: Arguments object (should have use_wandb attribute)
            wandb_resume_id: wandb run id to resume from (optional)
            save_path: Path to save logs
            rank: Process rank (only rank 0 should log)
        """
        self.name = name
        self.notes = notes
        self.args = args
        self.rank = rank
        self.save_path = save_path
        self.wandb_resume_id = wandb_resume_id
        self.id = None  # wandb run id
        
        # Only initialize loggers on rank 0
        if rank == 0:
            # Initialize TensorBoard writer
            if save_path is not None:
                tb_dir = os.path.join(save_path, 'tb')
                os.makedirs(tb_dir, exist_ok=True)
                self.tb_writer = SummaryWriter(log_dir=tb_dir)
            else:
                self.tb_writer = None
            
            # Initialize wandb if requested
            if hasattr(args, 'use_wandb') and args.use_wandb:
                try:
                    import wandb
                    # Initialize wandb
                    wandb.init(
                        project=name,
                        notes=notes,
                        resume=wandb_resume_id if wandb_resume_id else None,
                        id=wandb_resume_id if wandb_resume_id else None,
                        dir=save_path if save_path else None,
                        config=vars(args) if args else None,
                    )
                    self.wandb = wandb
                    self.id = wandb.run.id if wandb.run else None
                except ImportError:
                    print("Warning: wandb not installed, wandb logging disabled")
                    self.wandb = None
            else:
                self.wandb = None
        else:
            self.tb_writer = None
            self.wandb = None
    
    def log_metrics(self, metrics_dict, step):
        """
        Log metrics to TensorBoard and optionally wandb.
        
        Args:
            metrics_dict: Dictionary of metric names to values
            step: Step/epoch number
        """
        if self.rank != 0:
            return
        
        # Log to TensorBoard
        if self.tb_writer is not None:
            for key, value in metrics_dict.items():
                if isinstance(value, (int, float)):
                    self.tb_writer.add_scalar(key, value, step)
        
        # Log to wandb if enabled
        if self.wandb is not None:
            try:
                self.wandb.log(metrics_dict, step=step)
            except Exception as e:
                print(f"Warning: Failed to log to wandb: {e}")
    
    def close(self):
        """Close the loggers."""
        if self.rank == 0:
            if self.tb_writer is not None:
                self.tb_writer.close()
            if self.wandb is not None:
                try:
                    self.wandb.finish()
                except Exception:
                    pass

