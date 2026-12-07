"""torchrun entry point for training: python -m torch.distributed.run --standalone --nproc_per_node=2 ft_train.py"""
import ft_core as C

if __name__ == "__main__":
    C.train()
