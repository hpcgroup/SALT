# Megatron-LM patch

Base repository:
- https://github.com/NVIDIA/Megatron-LM.git

## Usage

Clone the upstream repository and move into it:

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
```

Checkout the exact base commit used for this patch:

```bash
git checkout 2f1027d222e23b1ac5d917802bdddd01dfd10598
```

Apply the patch with `git am`:

```bash
git am path/to/Megatron-LM_patch/0001-local-megatron-lm-changes.patch
```
