# LeRobot Remote Notes

This directory is now driven by generated Kaggle notebooks, not by hand-edited
`train.ipynb` and `inference_server.ipynb` files.

Current flow:

1. Local machine reads [config.yaml](/home/ahad/lerobot_ur5/lerobot-remote/config.yaml).
2. The bridge generates a Kaggle notebook bundle on demand.
3. Kaggle secrets provide `HF_TOKEN` and `NGROK_AUTH_TOKEN`.
4. Training pushes the final model to Hugging Face.
5. Inference publishes a fresh tunnel URL to Hugging Face.

Relevant entrypoints:

- [pipeline/orchestrator.py](/home/ahad/lerobot_ur5/lerobot-remote/pipeline/orchestrator.py)
- [pipeline/kaggle_runner.py](/home/ahad/lerobot_ur5/lerobot-remote/pipeline/kaggle_runner.py)
- [pipeline/notebook_builder.py](/home/ahad/lerobot_ur5/lerobot-remote/pipeline/notebook_builder.py)
- [README.md](/home/ahad/lerobot_ur5/lerobot-remote/README.md)
