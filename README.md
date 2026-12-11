# LRC-DHVC: Local Rate Control - Deep Hierarchical Video Compression

This repository contains training and inference code for the papers "[Towards Local Rate Control in Neural Video Compression (ICIPW2026)](https://arxiv.org/abs/2601.14240)" and "[Task-Adaptive Local Rate Control for Neural Video Coding for Machines (ICIP2026)](https://arxiv.org/abs/2612.01327)".

## Usage

### Training

The links to the training datasets need to be accessible via environment variables.

The compression network can be trained with:

```bash
python ./dhvc1/train.py -c <config_dhvc_file> -d <dataset_name>
```

The task-specific mask generator can be trained with:

```bash
python ./dhvc1/train_masker.py -c <config_masker_file> -d <dataset_name>
```

### Inference

```bash
python dhvc1/test.py -d <dataset_name> -c <coder_ckpt> -p <dataset_path> -m <masker_ckpt> -g <gop_size> -f <num_frames> -s <output_path> -sm -tmp <temporary_output_path>
```

## Models

Pretrained checkpoints for the compression networks are available at [Google Drive](https://drive.google.com/drive/folders/1IODJGvFqo5eUqKs7V7hHhHOGglQg_8ig?usp=sharing).

## Acknowledgement

* The implementation is based on [CompressAI](https://github.com/InterDigitalInc/CompressAI) and [DHVC](https://github.com/NJUVISION/DHVC).
* Founding was provided by Deutsche Forschungsgemenschaft (DFG, German Research Foundation) under project number 426084215.
* HPC resources were provided by Erlangen National High Performance Computing Center (NHR@FAU) of the Friedrich-Alexander-Universität Erlangen-Nürnberg (FAU). The hardware is funded by the German Research Foundation (DFG).

## Citation

If you find this work useful for your research, please cite:

```
@InProceedings{Windsheimer2026Towards,
  title={Towards Local Rate Control in Neural Video Compression},
  author={Marc Windsheimer, Simon Deniffel and Andr{\'e} Kaup},
  booktitle={IEEE International Conference on Image Processing Workshops (ICIPW)},
  year={2026},
  pages={1-6},
}

@InProceedings{Windsheimer2026TaskAdaptive,
  title={Task-Adaptive Local Rate Control for Neural Video Coding for Machines},
  author={Marc Windsheimer, Simon Deniffel and Andr{\'e} Kaup},
  booktitle={IEEE International Conference on Image Processing (ICIP)},
  year={2026},
  pages={1-6},
  doi={10.1109/ICIP61757.2026.11630222}
}
```