"""torchrun entry point for inference: ... ft_infer.py [best|final]"""
import sys
import ft_core as C

if __name__ == "__main__":
    C.infer(sys.argv[1] if len(sys.argv) > 1 else "best")
