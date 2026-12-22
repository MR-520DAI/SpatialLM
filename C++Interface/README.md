# SpatialLM 的 C++ CPU 推理

在 Windows x64 上使用 PCL 1.14.1 读取 PLY，运行 SpatialLM1.1-Llama-1B 并保存布局 TXT。当前机器已编译程序并转换好模型，日常推理无需启动 Python、Conda 或 CUDA。以下命令都在 SpatialLM 仓库根目录的 PowerShell 中运行。

## 直接推理

```powershell
.\C++Interface\bin\SpatialLM.exe --model_path 'C++Interface/models/SpatialLM1.1-Llama-1B' --point_cloud 'data/pointclouds/嘉禾清水_subsample.ply' --output 'C++Interface/results/嘉禾清水_cpu.txt' --detect_type arch --threads 8 --seed 42
```

- `--model_path` 指向转换后的目录，内含 34 个 ONNX 子图、`decoder.gguf` 和提示词文件。原始 safetensors 仅供离线转换使用。
- `--point_cloud` 输入单个以米为单位的 PLY，推荐包含 XYZ 和 RGB。对中文路径，程序会临时复制点云到系统临时目录，读取后清理。
- `--output` 使用新的 `.txt` 路径，自动创建父目录。为避免覆盖预测结果，重复运行时请更换文件名。
- `--detect_type` 默认 `arch`，输出墙、门、窗。另有 `object` 和 `all` 提示词，本次仅验证了 `arch`。
- `--threads` 默认 8，控制 ONNX Runtime 和 llama.cpp 的推理线程数。`--seed` 默认 42，控制点云编码阶段的排序。解码采用贪心策略。
- `--no_cleanup` 跳过 PCL 体素降采样及统计离群点过滤，仍执行模型所需的体素化。

控制台实时显示模型生成的离散数值，TXT 保存还原到点云坐标系的布局。最多生成 4096 个 token，达到上限仍未结束会报错。检查退出码 `$LASTEXITCODE`，成功时为 0。

## 本机验证

使用 `data/pointclouds/嘉禾清水_subsample.ply` 的 4,306,351 个点，经过五级编码得到 3,686 个点云特征向量，每个 2,048 维。8 线程两次运行耗时分别为 183.3 秒和 180.0 秒，TXT 内容逐字节相同。第二次运行时 PATH 仅包含 Windows 系统路径。

| 文件 | 墙 | 门 | 窗 |
| --- | ---: | ---: | ---: |
| C++ 实测 `C++Interface/results/嘉禾清水_arch.txt` | 49 | 12 | 10 |
| 现有 Python 结果 `data/predicts/llama1B/嘉禾清水_arch.txt` | 58 | 9 | 10 |

项目的 `spatiallm.Layout` 可以读入 C++ 的全部 71 条记录。两条流程在点云滤波、体素选点、稀疏算子实现、数值精度和解码策略上存在差异。原版 `inference.py` 使用随机采样，同一个种子不能保证两套程序输出相同。上述测试验证了流程和格式，未用人工真值评估几何精度。未验证其他模型。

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
