# [NTIRE 2026 Twilight Cowboy Challenge Baseline](https://www.codabench.org/competitions/13591/)

Baseline implementation for multi-frame image denoising.

## 📦 Installation

### 1. Clone this repository
```bash
git clone https://github.com/Zufarovich/TWILIGHT-COWBOY-CHALLENGE-BASELINE.git
cd TWILIGHT-COWBOY-CHALLENGE-BASELINE
```

### 2. Install ASpanFormer dependencies
Follow the official installation instructions from the [ASpanFormer repository](https://github.com/apple/ml-aspanformer).

### 3. Download pre-trained weights
Download the  pre-trained weights and place them in the appropriate directory like in instructions from the [ASpanFormer repository](https://github.com/apple/ml-aspanformer).

### 4. Install project dependencies
```bash
pip install -r requirements.txt
```

## ⚙️ Usage

Run denoising with the following command:

```bash
python baseline.py --images_paths <path_to_multi-frame_images>
```

### Command-line arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--config_path` | `ml_aspanformer/configs/aspan/outdoor/aspan_test.py` | Path to ASpanFormer configuration file |
| `--weights_path` | `ml_aspanformer/weights/outdoor.ckpt` | Path to pre-trained model weights |
| `--long_dim` | `1920` | Resize images so that the longest dimension equals this value |
| `--images_paths` | `—` | Path to directory with images |

## Example

For testing denoising you can run the following command:

```bash
python baseline.py --images_paths ./demo_images
```

After running you will see a result at folder `baseline_output`