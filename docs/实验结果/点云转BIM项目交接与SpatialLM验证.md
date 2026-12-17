# 室内点云转 BIM 项目交接与 SpatialLM 验证

## 目标与当前任务

**产品目标是将室内原始点云自动转换成可编辑的 IFC BIM 模型。** 首版覆盖单层室内的楼板、直墙和矩形门窗。墙体保持竖直，俯视方向可以是任意角度，L 形和 T 形交接应连续且避免重复占据。门窗应归属正确的墙，并在墙上形成对应洞口。输出在平面几何和连接上尽量接近手工绘制的 `model.ifc`。多楼层、曲墙、管道和家具留待后续扩展。

**接手后的首项任务是验证 SpatialLM 1.1 能否改善嘉禾清水的构件识别。** 用原始点云完成整户推理，保留模型输出，再生成一份最小可编辑 IFC，与手绘参考和现有 v6 基线对照。优先检查吊顶被识别为全高墙、转角堆叠或缺口、重复墙、斜墙和门窗宿主。SpatialLM 在这套数据上尚无本地推理和 IFC 结果。

## 数据和基线文件

原工程位于 `/home/dzy/py_project/PointTransformerV3`。在同一台机器的新工程中可继续读取下列绝对路径。迁移到其他机器时，至少复制原始 PCD、参考 IFC 和 v6 基线三个文件。

| 用途 | 文件 |
| --- | --- |
| 主测输入 | `/home/dzy/data/pointcloud/BIM/嘉禾清水/嘉禾清水户2套四18分钟.pcd`，原始 XYZRGB 点云，约 372 MiB |
| 旧流程输入及新流程可选数据源 | `/home/dzy/data/pointcloud/BIM/嘉禾清水/嘉禾清水户2套四18分钟.npz`，含 `coord`、`color`、`normal`，约 418 MiB |
| 手绘参考 IFC | `/home/dzy/data/pointcloud/BIM/嘉禾清水/model.ifc` |
| 手绘参考 DXF | `/home/dzy/data/pointcloud/BIM/嘉禾清水/2d矢量/嘉禾清水户2套四18分钟_dxf_2.dxf`，同目录有绘制时用的 `floorplan.background.png` |
| 自动重建基线 | `/home/dzy/data/pointcloud/BIM/嘉禾清水/reconstruction_v6/automatic_utonia_v6.ifc`，同目录有构件 JSON、拓扑图、门窗匹配表和 `嘉禾清水转角复核.md` |
| 三种语义标签的对照 | 数据根目录下的 `*_labels.npz`，以及 `reconstruction_v4/嘉禾清水重建对比.md` 和 `dxf_review/opening_review.csv` |

点云有 **16,217,179 点**，XYZ 包围盒约 **16.63 × 12.79 × 3.32 m**，工程坐标单位为米。参考 IFC 来自用户在点云投影底图上描绘的 DXF，墙统一拉伸到 3 m，可用来核对墙线、墙宽、角点和门窗平面位置。实际构件标高以扫描及可用的现场尺寸为准。DXF 和参考 IFC 仅用于离线配准及评估。历史对比在将导出模型从原始点云坐标转换到手绘参考坐标时使用了 **X +13.83 m、Y −3.11 m**。新结果先核对坐标系，再应用一次相应转换。

## 算法调研汇总

| 路线 | 输入、输出与本项目取舍 |
| --- | --- |
| BIMStruct3D | 语义分割、实例分割、平面和包围盒提取、拓扑修正。参考楼板、墙和门窗的构件化流程。其正交约束无法覆盖本项目要求的任意方向斜墙。[论文](https://arxiv.org/abs/2604.24311) |
| Bassier 等、Yang 等 | 前者用平面片段组装并连接 IFC 墙，后者从水平投影恢复直墙和曲墙并分析开口。用于旧版墙体拟合、接合和开口方法参考。[Bassier 等](https://isprs-annals.copernicus.org/articles/IV-2/33/2018/) · [Yang 等](https://doi.org/10.3390/s19173798) |
| Ochmann 等 | 用无标签合并点云提出墙面和体积候选，再联合优化墙、楼板和空间边界，支持平面内非正交墙。可借鉴全局一致性约束，当前实现优先级让位于 SpatialLM 验证。[论文](https://arxiv.org/abs/1907.00631) |
| Cloud2BIM | 从 E57 或 XYZ 用点密度、切片和几何直接生成 IFC，支持非正交墙、楼板及矩形开口。开源版本可用作独立对照。[论文](https://arxiv.org/abs/2503.11498) · [仓库](https://github.com/VaclavNezerka/Cloud2BIM) |
| Floor-SP、RoomFormer | 优化相邻房间共享边界，或从俯视点密度图预测房间多边形。适合恢复二维布局，三维墙厚、标高和宿主关系需结合其他证据。[Floor-SP](https://arxiv.org/abs/1908.06702) · [RoomFormer](https://arxiv.org/abs/2211.15658) |
| SceneScript、SpatialLM | 点云直接预测结构化建筑构件。SpatialLM 用 XYZRGB 输出墙端点、高度和厚度，以及门窗位置、尺寸和宿主墙 ID，能用整户上下文做判断。首测选 `SpatialLM1.1-Qwen-0.5B`。[SceneScript](https://arxiv.org/abs/2403.13064) · [SpatialLM 论文](https://arxiv.org/abs/2506.07491) · [仓库](https://github.com/manycore-research/SpatialLM) |
| CRAB、BIMScript | CRAB 联合预测体积构件和连接关系，BIMScript 研究 BIM 命令和原生建模交付。作为学习式端到端重建的后续调研对象。[CRAB](https://arxiv.org/abs/2610.29257) · [BIMScript](https://arxiv.org/abs/2608.21447) |

## 已完成的实验

旧流程先用 `demo/pcd_to_npz.py` 计算法向量，再用 `demo/ptv3_scannet.py`、`demo/sonata.py` 或 `demo/utonia.py` 生成彩色 PLY 和逐点语义标签。`BIM_process` 按语义筛选候选、提取墙面实例、拟合平面与墙厚、统一标高、合并共线墙并修正交点，继而识别开口、分配宿主，输出 IFC4 和构件 JSON。重建可输入已有标签，也可在同一命令中自动运行 Utonia。代码和三套分割权重都在原工程，旧实验使用 Conda `ptv3` 环境。

首版在嘉禾住宅点云上导出了 1 块楼板、47 段墙、1 门和 4 窗，47 段墙中有 8 段由双面点估厚。虚拟合成数据导出了 1 块楼板和 13 段墙，当时的开口候选未达到阈值。后续针对真实户型重点改进了外墙重新拟合、墙角连接和门窗几何检测。

### 嘉禾清水结果

| 实验 | 墙体截面 IoU | 手绘直门洞匹配 | 手绘直窗匹配 |
| --- | ---: | ---: | ---: |
| Utonia，固定旧标签，v3 → v4 | 44.7% → 61.4% | 1/9 → 9/9 | 1/6 → 6/6 |
| PTv3 ScanNet，固定旧标签，v3 → v4 | 39.4% → 46.9% | 1/9 → 8/9 | 2/6 → 3/6 |
| Sonata，固定旧标签，v3 → v4 | 44.4% → 54.4% | 1/9 → 9/9 | 2/6 → 2/6 |
| Utonia 自动标签版，v4 | 60.3% | 9/9 | 6/6 |
| Utonia 自动标签工作流，固定 v5 标签对比 v5 → v6 | 62.2% → 66.5% | v6 为 9/9 | v6 为 6/6 |

截面统一在各模型距地 2.85 m 处计算，使用墙体截面并集。门窗分母是评估纳入的直段，折角窗另行核对。v6 实际输出 12 扇门、8 扇窗，仍存在多出的构件。固定标签的 v5 到 v6 对照中，四处指定墙角补接成功，参考漏覆盖从 5.78 降到 4.89 m²，超出参考的面积从 3.63 降到 3.37 m²。多份 IFC 已通过 IFC4 规则、实体几何和 JSON 回导检查。斜墙接合在合成点云中做过验证，跨真实户型的通用性尚未验证。

### 已定位的误差

- **语义错误。** 在 13 号窗的同批 8,757 个采样点中，PTv3 ScanNet 约 55% 判为门、18% 判为窗，Utonia 约 90% 判为窗。用户也确认部分吊顶被标为墙。DXF 能定位局部语义问题，全场逐点精度需要逐点标注。
- **几何化遗漏和误保留。** 有真实墙点的短转角曾因高度筛选被删除。已有一段误建全高墙的 723 个支撑点中，711 个在距地 2.4 m 以上，v6 已移除该段。单面可见的墙厚仍依赖先验，右下横向分界的实体墙与玻璃隔断仍有歧义。
- **接缝与重复。** v6 修复了四处指定断点，用户仍在 Blender 看到部分转角和正常墙旁的重叠。截图中的剩余构件尚未逐件找到成因。单截面并集 IoU 对完全重合的重复墙不敏感，重叠需要另用体积指标检查。

## SpatialLM 首测

### 输入与推理

1. 使用目标工程的 Conda 环境。原机实测硬件是 **RTX 3060 12 GiB**，已有 `nvcc` 为 **CUDA 12.6**。用户要求保留本机 CUDA，不能改动或安装新版本。官方示例基于 PyTorch 2.4.1/CUDA 12.4，直接照抄其中的 CUDA Toolkit 安装命令会触及这一约束。先核对目标环境里的 PyTorch、CUDA 以及 SpatialLM 1.1 需要的 FlashAttention、`torch-scatter`、`spconv` 兼容性。[官方环境配置](https://github.com/manycore-research/SpatialLM/blob/8913c44d84a450c53e9340b13317f8cf7144a738/pyproject.toml)
2. 用 Open3D 读取原始 PCD，验证 RGB、米制和 Z 轴向上。如果目标工程从 NPZ 读取，取 `coord`、`color` 并写成彩色 PLY。保持点云原坐标和整户范围，先体素降采样以控制显存，例如从 **5 cm** 开始并记录点数。嘉禾清水跨度小于源码的 32 m 单轴坐标范围。显存不足时先降低点密度，分块时保留重叠并记录跨块构件。SpatialLM 推理本身只需要 XYZRGB。[输入与推理代码](https://github.com/manycore-research/SpatialLM/blob/8913c44d84a450c53e9340b13317f8cf7144a738/inference.py)
3. 在 SpatialLM 仓库根目录执行下列命令，使用已经就绪的 Conda 环境。记录代码提交、权重、种子、采样间距、处理耗时和峰值显存。首次可用官方样例检查环境，再处理嘉禾清水。下列参数已按官方脚本核对，推理尚未在本项目运行。[官方仓库](https://github.com/manycore-research/SpatialLM)

```bash
set -o pipefail
run_dir="$PWD/runs/jiahe-qingshui"
source_pcd='/home/dzy/data/pointcloud/BIM/嘉禾清水/嘉禾清水户2套四18分钟.pcd'
mkdir -p "$run_dir"
python - "$source_pcd" "$run_dir/jiahe_rgb_5cm.ply" <<'PY' || exit 1
import sys

import open3d as o3d

source, output = sys.argv[1:]
cloud = o3d.io.read_point_cloud(source)
if cloud.is_empty() or not cloud.has_colors():
    raise SystemExit("PCD 为空或缺少 RGB")
sampled = cloud.voxel_down_sample(0.05)
if not o3d.io.write_point_cloud(output, sampled):
    raise SystemExit(f"无法写入 {output}")
print(f"降采样点数 {len(cloud.points):,} → {len(sampled.points):,}")
PY

python inference.py \
  --point_cloud "$run_dir/jiahe_rgb_5cm.ply" \
  --output "$run_dir/spatiallm_arch.txt" \
  --model_path manycore-research/SpatialLM1.1-Qwen-0.5B \
  --detect_type arch --seed 42 2>&1 | tee "$run_dir/inference.log"
```

### IFC 与对照验收

1. **保留 `spatiallm_arch.txt`、日志和俯视叠加图。** 先检查建筑构件预测。逐件查看墙端点和高度、短墙是否漏检、吊顶附近是否出现假全高墙、同一堵墙是否出现两次。门窗通过 `wall_id` 核对宿主，再检查洞口范围、宽和高。[模型输出结构](https://github.com/manycore-research/SpatialLM/blob/8913c44d84a450c53e9340b13317f8cf7144a738/code_template.txt)
2. **做最小 IFC4 转换。** 将墙端点和厚度转换为 `IfcWall` 轴线及实体，门窗转换为宿主墙上的 `IfcOpeningElement` 及对应填充构件。由原始点云估计楼板轮廓和标高。可复用原工程的 `BIM_process/ifc_export.py`；新工程也可以直接用 IfcOpenShell 实现。将墙厚回拟、墙端拼接及去重后的构件状态保存在单独产物中，便于重现模型输出与校正结果的差异。
3. **用统一口径比较 SpatialLM、v6 和手绘参考。** 复算距地 2.85 m 的历史截面 IoU，再加低、中、高截面的漏覆盖与多出面积。统计墙实体体积之和减去并集体积，定位超出几何容差的重叠。检查 L/T 形节点、短墙、轴线和墙厚误差，分别报告门窗查准率、召回率、尺寸误差和宿主正确率。在 BIM 软件中试编辑墙和门窗。对每个明显差异记录坐标、原始点云证据、模型输出和 IFC 构件，以判断问题来自识别、尺寸估计、接缝处理还是观测不足。
4. **报告技术结果和部署边界。** 对外比较时注明，官方 Structured3D 微调后的布局 F1 为 93.5（IoU 0.5，薄面投影匹配），无法直接对应这里的体积、接缝或商用交付。官方 SpatialLM 1.1 权重为 **CC BY-NC 4.0**，商业部署需另行授权或采用许可覆盖商业用途的权重。嘉禾清水完成后，再用带斜墙、开放通道或遮挡的第二个实景检验可迁移性。[官方基准和许可](https://github.com/manycore-research/SpatialLM/blob/8913c44d84a450c53e9340b13317f8cf7144a738/README.md#benchmark-results)
