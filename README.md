<h2 align="center" width="100%">
MVSPG-SR: Generalizable Surface Reconstruction via Multi-View Stereo and Planar Gaussian Splatting
</h2>

## 🌟 Abstract
Image-based 3D reconstruction and novel view synthesis (NVS) play a critical role in applications such as virtual/augmented reality, 3D content generation, and autonomous driving. Recent studies have explored the integration of multi-view stereo (MVS) priors with 3D Gaussian splatting (3DGS) to improve cross-scene NVS. However, significant challenges remain in recovering fine rendering details and achieving accurate geometric surface reconstruction. To address these limitations, we propose MVSPG-SR, a generalizable surface reconstruction method that combines MVS with planar Gaussian splatting. 

## 🔨 Installation
### Clone our repository

  ```
  git clone https://github.com/yangyongjuan/MVSPG-SR.git 
  cd MVSPG-SR
  ```

### Set up the python environment

  ```
  conda create -n MVSPG-SR python=3.8.18
  conda activate MVSPG-SR
  pip install -r requirements.txt
  pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1+rocm5.2 -f https://download.pytorch.org/whl/torch_stable.html
  ```

### Installation
  ```
  pip install lib/submodules/diff-gaussian-rasterization
  pip install lib/submodules/diff-plane-rasterization
  pip install lib/submodules/simple-knn
  ```

## 📦 Datasets

+ DTU
  ```
  mvs_training
      ├── dtu                   
          ├── Cameras                
          ├── Depths   
          ├── Depths_raw
          └── Rectified
  ```

+ Download [NeRF Synthetic], [Real Forward-facing], and [Tanks and Temples]datasets.


## 🚂 Training
### Train generalizable model

  To train a generalizable model from scratch on DTU, specify ``data_root`` in ``configs/dtu_pretrain.yaml`` first and then run:
  ```
  python train_net.py --cfg_file configs/dtu_pretrain.yaml train.batch_size 2
  ```

### Per-scene optimization
   ```
  bash scripts/llff_ft.sh
  bash scripts/nerf_ft.sh
  bash scripts/tnt_ft.sh
  ```

## 🎯 Evaluation

### Evaluation on DTU

  The pretrained model is already available at trained_model/dtu_pretrain/latest.pth.

  Use the following command to evaluate the pretrained model on DTU:
  ```
  python run.py --type evaluate --cfg_file configs/dtu_pretrain.yaml mvsgs.cas_config.render_if False,True mvsgs.cas_config.volume_planes 48,8 mvsgs.eval_depth True
  ```
  The rendered images will be saved in ```result/dtu_pretrain```. 

### Evaluation on Real Forward-facing, NeRF Synthetic and Tanks and Temples

  ```
  python run.py --type evaluate --cfg_file configs/llff_eval.yaml
  python run.py --type evaluate --cfg_file configs/nerf_eval.yaml
  python run.py --type evaluate --cfg_file configs/tnt_eval.yaml
  ```


## 📝 Citation
If you find our work useful for your research, please cite our paper.


## 😃 Acknowledgement
This project is built on source codes shared by [MVSGaussian](https://github.com/TQTQliu/MVSGaussian), [PGSR](https://github.com/zju3dv/PGSR), [MambaVision](https://github.com/NVlabs/MambaVision) and [2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting). Many thanks for their excellent contributions!
