<div align='center'>

# [ICLR 2025] Open-Vocabulary Customization from CLIP via Data-Free Knowledge Distillation

</div>

## Abstract

Vision-language models such as CLIP have demonstrated strong zero-shot performance, but their considerable size and inefficient inference limit customizable deployment for users. While knowledge distillation is a solution, it still requires the original data, which is not always available due to copyrights and privacy concerns. For many users seeking open-vocabulary customization, Data-Free Knowledge Distillation (DFKD) emerges as a promising direction. Upon rethinking DFKD, we find that existing methods fail on CLIP due to their heavy reliance on BatchNorm layers, which are unexpectedly unusable in CLIP. Based on our findings, we adopt image-text matching to achieve DFKD for CLIP, enabling customization based on arbitrary class texts. This involves (i) inversing a surrogate dataset from CLIP based on text prompts; and (ii) distilling a student model from CLIP using the surrogate dataset. Specifically, we introduce style dictionary diversification to enhance the diversity of synthetic images. To prevent uncontrollable semantics introduced by diversification, we propose a class consistency maintaining strategy to ensure the consistency of synthetic images. Based on synthetic images with various styles, we further propose meta knowledge distillation to train the student model with good generalization ability. Moreover, we introduce a simple yet effective method to enable customization based on few example images. Comprehensive experiments showcase the superiority of our approach across twelve customized tasks, achieving a 9.33\% improvement compared to existing DFKD methods.

## Requirements

```
pip install -r requirements.txt
```

## Datasets & Pre-trained Modes:

**Datasets:**

* **ImageNet:** 

  * Please download the ILSVRC2012 val set, and use `dataset/extract_imagenet.py` to prepare the testing sets. The directory structure is presented as follows:

    ```css
    imagenet
    ├─imagenet1
    	├─Afghan Hound (label_directory)
    		└─ ***.JPEG (image_file)
    	...
    ├─imagenet2
    	├─ ...
    		├─ ...
    └─imagenet3
    	├─ ...
    		├─ ...
    ```

  * Place it in "./imagenet".

* **Caltech-101:** Please manually download it, and then place it in "./caltech101".

* **Flower-102:** Please manually download it, and then place it in "./oxford_flowers".

**Pre-trained models:**

- In our development environment CLIP is present in the local directory, and so isn't present in the `requirements.txt`.
The pre-trained models of CLIP can be automatically downloaded.
- Download the VQGAN checkpoint with the command. By default, the model .yaml and .ckpt files are expected in the checkpoints directory.
  ```shell
    curl -L -o checkpoints/vqgan_imagenet_f16_16384.ckpt -C - 'https://heibox.uni-heidelberg.de/d/a7530b09fed84f80a887/files/?p=%2Fckpts%2Flast.ckpt&dl=1'
  ```

## Quick Start:

1. Make sure that the root directory is "./CVLM".

2. Generate the surrogate dataset.

   - For text-based customization:

     ```shell
     python text_customization.py
     ```

     After running, you will obtain the surrogate dataset under `./datapool/dataset/`.
     
     Some options you may change:

        |     Option     |           Help            |
        | :------------: | :-----------------------: |
        |   --dataset    | imagenet/caltech101/oxford_flowers |
        |   --clip_model    | ViT-B/32 / ViT-B/16 / RN50 |

   - For image-based customization:
     ```shell
     python image_customization.py
     ```
     
3. Perform knowledge distillation and testing.
   - For text-based customization:
     ```shell
      python meta_distillation.py
     ```
   - For image-based customization:
     ```shell
      python image_distillation.py
     ```


## 
Compared DFKD methods are implemented using their official code repository (https://github.com/zju-vipa/Fast-Datafree),
and recommended hyperparameter settings are utilized.
To reproduce the results on CLIP, please use `DFKD/datafree_kd.py` to replace the `datafree_kd.py` file in their code.

## Citation
If you find CVLM useful for your research and applications, please cite using this BibTeX:
```bash
@inproceedings{wei2025open,
  title={Open-vocabulary customization from clip via data-free knowledge distillation},
  author={Wei, Yongxian and Hu, Zixuan and Shen, Li and Wang, Zhenyi and Yuan, Chun and Tao, Dacheng},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025}
}