"""Launch SliceTool desktop app."""

from slicetool.hf_env import apply_hf_mirror_defaults

# 必须在 import transformers / huggingface_hub 之前设置 HF_ENDPOINT
apply_hf_mirror_defaults()

from slicetool.ui.main_window import main

if __name__ == "__main__":
    main()
