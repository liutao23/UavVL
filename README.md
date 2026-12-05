# UavVisualLocalization

[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-UavVL-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/happyPHD/UavVL)

弱纹理环境下物理引导几何校验的无人机视觉定位完整实现。

## 注意

1. 本代码包含论文中的无人机两阶段定位，同时扩展了一个YOLO检测模块，与论文内容不冲突
2. 原始数据体积较大，未直接存放在 GitHub 仓库中。约 5 GB 的示例数据压缩包 `demo_data.zip` 可通过 [Hugging Face](https://huggingface.co/datasets/happyPHD/UavVL) 获取，下载后解压至工作目录即可。也可邮件联系作者咨询数据获取及卫星图处理脚本。
3. 有任何问题都可以发邮件询问，看到都会及时回复，也可以在issue里面提问
 <img width="131" height="153" alt="image" src="https://github.com/user-attachments/assets/e6400dba-cab3-492d-a89c-340081f8e606" />

## 示例数据下载 / Demo Data

- **Hugging Face 数据集：** [happyPHD/UavVL](https://huggingface.co/datasets/happyPHD/UavVL)
- **ZIP 直接下载：** [demo_data.zip](https://huggingface.co/datasets/happyPHD/UavVL/resolve/main/demo_data.zip)

也可以在项目工作目录中使用 Hugging Face CLI 下载并解压：

```bash
pip install -U huggingface_hub
hf download happyPHD/UavVL demo_data.zip --repo-type dataset --local-dir .
unzip demo_data.zip
```

如数据集访问受限，请先使用有访问权限的账号登录（`hf auth login`）。

## 支持的模型

### 粗检索模型
- FSRA
- Sample4geo

### 细匹配模型
- SuperPoint+LightGlue
- SIFT+LightGlue 
- DISK+LightGlue
- ALIKED+LightGlue
- DoGHardNet+LightGlue
- LoFTR_fp16
- LoFTR_mp
- ASFormer
- TopicFM

## 论文状态
代码可能有错误，欢迎指正！
如有建议和疑问可以在issue咨询：
我们论文已经被录用。如使用本仓库代码，请引用我们论文。
## 引用
引用格式：	
[1] 刘涛, 任侃, 温世博, 等．弱纹理下物理引导几何校验无人机视觉定位[J]．航空学报, 2026, 47(23): 333437．LIU T, REN K, WEN S B et al. Physics-Guided Geometric Verification for UAV Visual Localization under Weak-Texture Conditions [J]. Acta Aeronautica et Astronautica Sinica, 2026, 47(23): 333437 (in Chinese). doi: 10.7527/S1000-6893.2026.33437


## 致谢

感谢以下仓库的作者提供的启发和灵感：

- https://github.com/Dmmm1997/FSRA.git
- https://github.com/Skyy93/Sample4Geo.git  
- https://github.com/magicleap/SuperPointPretrainedNetwork.git
- https://github.com/cvg/LightGlue.git
- https://github.com/zju3dv/LoFTR.git
- https://github.com/zju3dv/EfficientLoFTR.git
- https://github.com/danini/magsac.git


