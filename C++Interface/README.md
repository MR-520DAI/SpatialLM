# SpatialLM 的 C++ CPU 推理

在 Windows x64 上使用 PCL 1.14.1 读取 PLY，运行 SpatialLM1.1-Llama-1B 并保存布局 TXT。当前机器已编译程序并转换好模型，日常推理无需启动 Python、Conda 或 CUDA。以下命令都在 SpatialLM 仓库根目录的 PowerShell 中运行。

## 直接推理

默认使用与 Python 单束采样相同的处理顺序，先调整温度，再执行 Top-K 和 Top-P，最后按概率抽取一个 Token。

```powershell
.\C++Interface\bin\SpatialLM.exe --model_path 'C++Interface/models/SpatialLM1.1-Llama-1B' --point_cloud 'data/pointclouds/jiaheqingshui_subsample.ply' --output 'C++Interface/results/sample.txt' --detect_type arch --threads 8 --seed 42 --decode sample --temperature 0.6 --top_k 10 --top_p 0.95
```

使用上一版的贪心解码，每一步取概率最大的 Token。

```powershell
.\C++Interface\bin\SpatialLM.exe --model_path 'C++Interface/models/SpatialLM1.1-Llama-1B' --point_cloud 'data/pointclouds/jiaheqingshui_subsample.ply' --output 'C++Interface/results/greedy.txt' --detect_type arch --threads 8 --seed 42 --decode greedy
```

- `--model_path` 指向转换后的目录，内含 34 个 ONNX 子图、`decoder.gguf` 和提示词文件。原始 safetensors 仅供离线转换使用。
- `--point_cloud` 输入单个以米为单位的 PLY，推荐包含 XYZ 和 RGB。对中文路径，程序会临时复制点云到系统临时目录，读取后清理。
- `--output` 使用新的 `.txt` 路径，自动创建父目录。为避免覆盖预测结果，重复运行时请更换文件名。
- `--detect_type` 默认 `arch`，输出墙、门、窗。另有 `object` 和 `all` 提示词，本次仅验证了 `arch`。
- `--threads` 默认 8。C++ 默认使用固定种子 42，`--seed` 控制点云编码的随机排列和采样模式的 Token 抽取，取值范围是 0 到 4294967294。
- `--decode` 默认为 `sample`。温度必须大于零，`--top_k 0` 关闭 Top-K，`--top_p 1` 关闭 Top-P。贪心模式不使用采样参数。
- `--no_cleanup` 跳过 PCL 体素降采样及统计离群点过滤，仍执行模型所需的体素化。

控制台实时显示模型生成的离散数值，TXT 保存还原到点云坐标系的布局。最多生成 4096 个 token，达到上限仍未结束会报错。检查退出码 `$LASTEXITCODE`，成功时为 0。

## 本机验证

使用 `data/pointclouds/jiaheqingshui_subsample.ply` 的 4,306,351 个点，经过五级编码得到 3,686 个点云特征向量，每个 2,048 维。以下记录均保留模型原始预测，墙面数包含零长度墙，门窗数量包含同一洞口在不同墙面上的记录。

| 文件 | 墙面 | 门 | 窗 | 零长度墙 | CPU 用时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C++Interface/results/嘉禾清水_sample_42.txt` | 54 | 15 | 10 | 3 | 182.9 秒 |
| `C++Interface/results/嘉禾清水_greedy_42.txt` | 49 | 12 | 10 | 1 | 172.9 秒 |
| 既有 Python 文件 `data/predicts/llama1B/嘉禾清水_arch.txt` | 58 | 9 | 10 | 0 | — |

两份 C++ 文件均通过 `spatiallm.Layout` 解析。默认采样与显式指定相同参数的两次输出逐字节一致，贪心结果与原版 C++ 输出逐字节一致。采样结果中右侧房间有围合墙面，`wall_38`、`wall_40`、`wall_44` 长度为零。对比图见 `C++Interface/results/嘉禾清水_解码对比.png`。两端预处理、随机数实现和计算精度仍有差异，未评估实际误检率。

## 单独验证 Sonata 稀疏卷积

先按下文完成构建和权重转换。验证脚本使用原始权重运行 CPU 版 `spconv.SubMConv3d`，另从部署的 24 个 ONNX 子图各提取第一个卷积矩阵运算，调用与正式程序相同的 C++ 邻域查找、分块、补零、ONNX Runtime 执行和输出重排。每层使用相同的 1,207 个合成活跃体素和对应的随机特征，覆盖完整邻域、稀疏邻域、孤立点、网格上下界和跨 1,024 点分块。各层独立验证，不包含后续注意力计算。

本机已在 `deps/verify` 安装验证依赖。以下命令只用于新环境准备，Windows 上的 spconv 包导入时需要加载 CUDA 运行库，验证使用 CPU。

```powershell
conda activate agent
python -m pip install --target C++Interface/deps/verify torch==2.8.0 spconv-cu126==2.3.8 "numpy<2.3" nvidia-cuda-runtime-cu12==12.6.77 nvidia-cuda-nvrtc-cu12==12.6.85
```

复测时在仓库根目录执行以下命令。

```powershell
conda activate agent
$env:PYTHONPATH = "$PWD\C++Interface\deps\verify;$PWD\C++Interface\deps\python"
cmake --build C++Interface/build --config Release --target VerifyConv --parallel 4
python -B -X utf8 C++Interface/tests/verify_conv.py 'models/SpatialLM1.1-Llama-1B'
```

逐元素容差为 `atol=1e-5, rtol=1e-4`，本机 24 层全部通过，最大绝对误差为 `5.722046e-6`。

## 重新编译

需要支持 AVX2 的 x64 CPU、Visual Studio 2022 C++ 桌面开发工具、CMake 3.22 以上、Visual C++ x64 运行库和本机 PCL 1.14.1 安装目录。该安装包的 OpenNI2 位于 PCL 同级目录的 `OpenNI2/Redist`。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'C++Interface/build.ps1' -PclRoot 'D:\c_project\mes3d\mes3d\3rd\PCL_1_14_1'
```

首次构建联网下载 ONNX Runtime 1.22.0 和 llama-cpp-python 0.3.16 源码包中固定版本的 llama.cpp，校验压缩包后只编译 C++ 静态库。脚本会收集 PCL 所需的 DLL 到 `bin` 并运行 `--help`。可在 VS 2022 打开 `C++Interface/build/SpatialLM_CPU.sln`，使用 Release x64。

## 重新转换权重

仅在需要从原始模型重新生成文件时运行。请先关闭正在使用这套权重的推理程序。以下命令会写入同名转换目录。

```powershell
conda activate agent
$env:PYTHONPATH = "$PWD\C++Interface\deps\python"
python -m pip install --target "$env:PYTHONPATH" onnx==1.19.1 gguf==0.17.1 jinja2==3.1.6
python -X utf8 C++Interface/convert.py 'models/SpatialLM1.1-Llama-1B'
```

已安装本地转换依赖时可以跳过 pip。转换器读取原模型配置、分词器、safetensors 和仓库根目录的 `code_template.txt`。输出在 `C++Interface/models/SpatialLM1.1-Llama-1B`。

## 代码分工

| 文件 | 作用 |
| --- | --- |
| `src/main.cpp` | 命令行、流程和 TXT 保存 |
| `src/cloud.cpp` | PCL 读取、降采样、去噪和体素化 |
| `src/encoder.cpp` | C++ 生成稀疏邻域、空间排序和池化，ONNX Runtime CPU 执行 Sonata 子图和投影层 |
| `src/decoder.cpp` | llama.cpp 插入点云特征并自回归解码，还原坐标和尺寸 |
| `convert.py`、`export_encoder.py` | 离线生成 FP16 GGUF 解码器、FP32 ONNX 子图和提示词 |

部署时保留整个 `bin` 目录及转换后的模型目录。构建缓存、运行库、模型和结果仅保存在本机，不随 Git 提交。
