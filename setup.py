from setuptools import setup, find_packages

setup(
    name="webagent_rl_plus",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.5.0",
        "playwright>=1.44.0",
        "gymnasium>=0.29.0",
        "numpy>=1.26.0",
        "transformers>=4.44.0",
        "accelerate>=0.33.0",
        "hydra-core>=1.3.0",
        "omegaconf>=2.3.0",
        "wandb>=0.17.0",
        "beautifulsoup4>=4.12.0",
        "lxml>=5.0.0",
        "pydantic>=2.0.0",
        "rich>=13.0.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "llm": [
            "transformers[torch]>=4.44.0",
            "flash-attn>=2.6.0",
            "bitsandbytes>=0.43.0",
        ],
        "dev": [
            "pytest>=8.0.0",
            "ruff>=0.5.0",
            "mypy>=1.10.0",
        ],
    },
)
