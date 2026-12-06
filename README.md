# Harm-GIF: Benchmarking Chinese Harmful GIF Detection via Cross-modal Adaptive Fusion of Enhanced Evidence

This repository contains the dataset and source code for the paper "Harm-GIF: Benchmarking Chinese Harmful GIF Detection via Cross-modal Adaptive Fusion of Enhanced Evidence".

**Warning: The samples presented by this paper may be considered offensive or vulgar.**


## Chinese Harmful GIF Detection Beachmark: Harm-GIF

Download the `Harm-GIF` benchmark from the [Baidu Netdisk link](https://pan.baidu.com/s/153CeigYB0ui-gVfnMpV0Tg?pwd=3psc) (extraction code: `3psc`) and place all `.gif` files in the `./data/gif/` directory.


## Detector 

All required dependencies and their versions are specified in `requirements.txt`. Install them using the following command:

```bash
pip install -r requirements.txt
```

Run the code using the following command:

```bash
python train.py [arguments list]
```


## Cite
If you want to use the resources, please cite the following paper. 
~~~
@inproceedings{han2026harm-gif,
title={Harm-GIF: Benchmarking Chinese Harmful GIF Detection via Cross-modal Adaptive Fusion of Enhanced Evidence},
author={Ridong Han, Mingrui Zhang, Zhongnian Li, Tongfeng Sun, Xinzheng Xu},
booktitle={},
year={2026},
url={}
}
~~~