# VapourSynth-BM3DSYCL (Arc B580 Edition)

本项目基于 [WolframRhodium/VapourSynth-BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA)（**R2.17**，GPL-2.0）移植与适配，将原本面向 NVIDIA CUDA 的 BM3D / V-BM3D 降噪滤镜及最新的 **Rolling 时域流式管线**适配到 **SYCL（Intel oneAPI DPC++）**，并专门针对 **Intel Arc B580（Battlemage / `BMG-G21` / Xe2 架构）** 进行优化。后续版本会同步更新。

---

## 一、原理与适配细节

### 1. BM3D / V-BM3D 核心原理
BM3D（Block-Matching and 3D Filtering）是一种结合空间非局部相似性与变换域协同滤波的高质量降噪算法：
1. **块匹配（Block-Matching）**：按步长 `block_step` 遍历图像，在空间窗口 `bm_range` 与时域窗口 `[-radius, +radius]` 内搜索与当前 `8×8` 参考块最相似的候选块，组成三维群组（3D Group）。
2. **3D 协同滤波（Collaborative Filtering）**：对相似块群组执行 2D 空间变换（DCT）+ 1D 群组变换（WHT/Haar）。
   - **Basic 估计（不传 `ref`）**：在变换域做硬阈值截断（Hard Thresholding），滤除高频随机噪声。
   - **Final 估计（传入 `ref`）**：以 Basic 结果作为参考，对原图执行经验维纳滤波（Empirical Wiener Filtering），进一步保留纹理与细节。
3. **加权聚合（Aggregation）**：将滤波后的 `8×8` 块逆变换回图像空间，按块内非零系数（或维纳权重）加权累加并归一化。

### 2. R2.17 Rolling 时域流式模式
在旧版接口中，开启时域降噪（`radius > 0`）时 `BM3D()` 只负责前段计算并输出多倍高度的中间缓冲，必须再手动连接 CPU 端 `VAggregate()`。  
本项目完整移植了上游 R2.17 的 **Rolling `BM3Dv2(radius > 0)`** 管线：
- 在单个有序 SYCL 队列（`sycl::property::queue::in_order`）上按 `rolling_chunk + 4 * radius` 分片上传源帧；
- 顺序计算 `rolling_chunk + 2 * radius` 个时间中心帧并在 GPU 端直接完成时域加权累加与归一化；
- 仅将最终归一化后的输出帧回传至主机内存，并配合 LRU 输出缓存降低重复计算与显存占用。

### 3. Intel Arc B580（`BMG-G21` / Xe2）底层适配
- **Sub-group 宽度匹配（`SUBGROUP_SIZE = 16`）**：CUDA 原版将 32 线程 Warp 拆为 4 组 8-lane 子单元；上游早期 R2.14 SYCL 曾按 Arc A770 写死 `SUBGROUP_SIZE = 8`。B580（Xe2）原生 SIMD 宽度为 **16**，本适配将默认 `SUBGROUP_SIZE` 设为 `16`，通过 `sub_lane_id = lane_id % 8` 在 16-wide sub-group 内并行运行 2 组 8-lane 虚拟子群完成块匹配归约与 Hadamard/DCT 协同变换。
- **SYCL 2020 API 现代化**：全面迁移至 oneAPI 2026.2 支持的标准 SYCL 2020 原语（`sycl::select_from_group`、`sycl::permute_group_by_xor`、`sycl::group_barrier`、`khr_get_default_context`），实现 0 警告编译。
- **AOT + SPIR-V 双目标编译**：默认开启 `-fsycl-targets=spir64,spir64_gen` 并通过 `ocloc` 针对 `bmg-g21` 进行 AOT 预编译，大幅减少首次运行时的 JIT 编译延迟，同时保留 `spir64` 作为通用回退。

---

## 二、运行环境要求

- **显卡**：Intel Arc B580（`BMG-G21` / Xe2），亦可通过 `spir64` 回退运行在其他兼容 SYCL 的 Intel GPU 上。
- **显卡驱动**：建议安装最新版 **Intel Arc 显卡驱动**（Windows 自带 OpenCL 与 Level Zero 运行时；Linux 需安装 `intel-opencl-icd` / `intel-level-zero-gpu`）。
- **Windows 运行时依赖**：直接下载 Release 中的 `VapourSynth-BM3DSYCL-*.7z` 与 `SYCL-Runtime-*.7z` 即可，**无需在目标机器安装完整 Intel oneAPI Toolkit**。

---

## 三、Windows / StaxRip 安装与使用

Windows 下 `bm3dsycl.dll` 依赖 `SYCL-Runtime` 目录中的 Intel 运行时（`sycl9.dll`、`ur_*.dll`、`umf.dll`、`libhwloc-15.dll`、`libmmd.dll`、`svml_dispmd.dll` 等）。

### 方式一：写入 VapourSynth 主目录 
1. 将 `SYCL-Runtime` 中的**全部 `.dll`** 复制到 VapourSynth 主目录（StaxRip 便携版为 `<StaxRip目录>\Apps\FrameServer\VapourSynth\`）。
2. 将 `bm3dsycl.dll` 放入 StaxRip 插件目录（如 `<StaxRip目录>\Apps\Apps\Plugins\VS\BM3DSYCL\`）。
3. 之后在脚本中 `core.std.LoadPlugin(r"<StaxRip目录>\Apps\Plugins\VS\BM3DSYCL\bm3dsycl.dll", altsearchpath=True)`，可直接调用 `core.bm3dsycl.BM3Dv2(...)`。

### 方式二：放在独立插件目录（适合隔离管理）
将 `bm3dsycl.dll` 与 `SYCL-Runtime` 里的全部 `.dll` 放入同一文件夹（例如 `C:\soft\StaxRip\Apps\Plugins\VS\BM3DSYCL\`）。  
**注意**：由于 `ur_win_proxy_loader.dll` 运行时会按系统 `PATH` 查找适配器，脚本中**不要只依赖 `altsearchpath=True`**，需先将该目录加入 `PATH` 与 DLL 搜索路径：

```python
import os
bm3d_dir = r"C:\soft\StaxRip\Apps\Plugins\VS\BM3DSYCL"
os.environ["PATH"] = bm3d_dir + os.pathsep + os.environ.get("PATH", "")
os.add_dll_directory(bm3d_dir)
core.std.LoadPlugin(os.path.join(bm3d_dir, "bm3dsycl.dll"))
```

---

## 四、接口与参数说明

插件命名空间为 `bm3dsycl`，提供以下函数：

```python
core.bm3dsycl.BM3Dv2(
    clip clip,
    clip ref=None,
    float[] sigma=3.0,
    int[] block_step=8,
    int[] bm_range=9,
    int radius=0,
    int[] ps_num=2,
    int[] ps_range=4,
    bint chroma=False,
    int device_id=0,
    bint fast=True,
    int extractor_exp=0,
    string temporal_mode="rolling",
    int rolling_chunk=4,
    int rolling_cache_chunks=1,
    int rolling_cache_limit=16,
)
```

此外保留底层兼容接口：
- `core.bm3dsycl.BM3D(...)`：当 `radius > 0` 时输出未聚合的中间帧，需手动接 `VAggregate`。
- `core.bm3dsycl.VAggregate(clip src, clip agg[, int radius, int[] planes])`：时域中间帧聚合。
- `core.bm3dsycl.DeviceInfo([int device_id=0])`：查看当前选择的 SYCL 设备名称与信息。

### 关键参数说明
- **`clip`**：输入视频，**必须为 32-bit 浮点格式**（如 `YUV420PS`、`YUV444PS`、`GRAYS`）。
- **`ref`**：参考帧（格式、分辨率、帧数须与 `clip` 一致）。留空为 Basic（硬阈值）阶段；传入 Basic 输出则为 Final（经验维纳滤波）阶段。
- **`sigma`**：降噪强度，支持按平面传数组（如 `[3.0, 3.0, 3.0]`），默认 `3.0`。
- **`block_step` / `bm_range` / `ps_num` / `ps_range`**：
  - `block_step`（默认 `8`）：块采样步长。调小（如 `4`）可减少块效应但显著增加耗时。
  - `bm_range`（默认 `9`）：空间块匹配搜索半径。
  - `ps_num`（默认 `2`）、`ps_range`（默认 `4`）：时域邻近块匹配数与搜索半径（`radius > 0` 时生效）。不建议把 `ps_num` 设得过大。
- **`radius`**：时域半径，默认 `0`（仅空域）；设为 `1` 或 `2` 可开启前后帧时域联合降噪（V-BM3D）。
- **`chroma`**：是否开启 CBM3D 联合色度降噪（用 Y 平面指导 U/V 块匹配），默认 `False`。**设为 `True` 时输入必须为 `YUV444PS`**；若只需降噪亮度保留原色度，保持 `chroma=False` 即可直接输入 `YUV420PS`。
- **`device_id`**：多显卡环境下指定 SYCL GPU 设备索引，默认 `0`。
- **`extractor_exp`**：确定性浮点求和预舍入指数（`0` 为关闭；需要严格逐比特确定性输出时可设为 `>= 3` 的整数）。
- **`temporal_mode`**：`radius > 0` 时的时域模式，可选 `"rolling"`（默认，GPU 端流式聚合）或 `"legacy"`（经典 `BM3D + VAggregate`）。
- **`rolling_chunk`**（`[1, 64]`，默认 `4`）：Rolling 每次批处理的帧数。线性压制建议调大（如 `16`）提高吞吐；交互预览建议保持 `4`。
- **`rolling_cache_chunks`**（`[1, 64]`，默认 `1`）与 **`rolling_cache_limit`**（`[1, 64]`，默认 `16`）：Rolling 输出 LRU 缓存分片数与自适应上限。

---

## 五、使用范例

### 范例 1：常规 1080p 压制（仅对亮度做时域降噪，速度最快）
```python
import vapoursynth as vs
core = vs.core

# 假设输入为 10bit YUV420，先转为 32-bit float
src = core.resize.Bicubic(clip, format=vs.YUV420PS)

# 线性压制可将 rolling_chunk 提高到 16 以提升 GPU 吞吐
denoised = core.bm3dsycl.BM3Dv2(
    src,
    sigma=[3.0, 0.0, 0.0],
    radius=1,
    block_step=8,
    bm_range=9,
    ps_num=2,
    ps_range=4,
    chroma=False,
    rolling_chunk=16,
)

# 转回 10bit 输出给编码器
out = core.resize.Bicubic(denoised, format=vs.YUV420P10)
out.set_output()
```

### 范例 2：高质量两步精修（CBM3D Basic + Final 经验维纳滤波）
```python
import vapoursynth as vs
core = vs.core

# 开启 chroma=True 时，输入必须为 YUV444PS
src = core.resize.Bicubic(clip, format=vs.YUV444PS)

# 第一步：Basic 硬阈值估计
basic = core.bm3dsycl.BM3Dv2(
    src,
    sigma=3.0,
    radius=1,
    chroma=True,
    rolling_chunk=8,
)

# 第二步：以 Basic 为 ref 进行 Final 维纳滤波
final = core.bm3dsycl.BM3Dv2(
    src,
    ref=basic,
    sigma=3.0,
    radius=1,
    chroma=True,
    rolling_chunk=8,
)

# 转回目标格式（如 YUV420P10）
out = core.resize.Bicubic(final, format=vs.YUV420P10)
out.set_output()
```
### 范例 3：性价比最高的折中方案（只要 2 倍耗时，拿到 90% 精修画质）
```python
src = core.resize.Bicubic(clip, format=vs.YUV420PS)

# 仅对亮度做 Basic + Final，省掉 YUV444PS 色度放大与计算
basic = core.bm3dsycl.BM3Dv2(src, sigma=[3.0, 0.0, 0.0], radius=1, chroma=False, rolling_chunk=16)
final = core.bm3dsycl.BM3Dv2(src, ref=basic, sigma=[3.0, 0.0, 0.0], radius=1, chroma=False, rolling_chunk=16)

out = core.resize.Bicubic(final, format=vs.YUV420P10)
```
这样耗时只有范例 2 的一半（范例 1 的 2 倍），并且能完整保留维纳滤波带来的亮度细节优势。

### 范例 4：查看识别到的 B580 设备信息
```python
info = core.bm3dsycl.DeviceInfo(clip, device_id=0)
info.set_output()
```

---

## 六、从源码编译

### 编译依赖
- **Intel oneAPI DPC++/C++ Compiler `2026.2+`**（`icpx` / `icx`）
- **Intel Graphics Offline Compiler (`ocloc`)**
  - Ubuntu 24.04 需同时安装 `intel-ocloc` 与 `intel-opencl-icd`（否则 `ocloc` 链接阶段会缺少 `libigc.so.1`）
- **CMake `3.23+`** 与 **Ninja**
- **VapourSynth 头文件**（如 R57+ 的 `vapoursynth/include`）

### Linux（Ubuntu 24.04）编译命令
```bash
source /opt/intel/oneapi/compiler/latest/env/vars.sh

cmake -S . -B build_sycl -G Ninja -LA \
  -D CMAKE_BUILD_TYPE=Release \
  -D ENABLE_CPU=OFF -D ENABLE_CUDA=OFF -D ENABLE_HIP=OFF -D ENABLE_SYCL=ON \
  -D SYCL_TARGETS="spir64,spir64_gen" \
  -D SYCL_AOT_DEVICE="bmg-g21" \
  -D SYCL_SUBGROUP_SIZE=16 \
  -D VAPOURSYNTH_INCLUDE_DIRECTORY="/path/to/vapoursynth/include" \
  -D CMAKE_CXX_COMPILER=icpx \
  -D CMAKE_CXX_FLAGS="-Wall -ffast-math -march=x86-64-v3"

cmake --build build_sycl --verbose
cmake --install build_sycl --prefix artifact
```

### Windows（MSVC + oneAPI 2026.2）编译命令
在 **x64 Native Tools Command Prompt for VS** 中执行：
```bat
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib\ocloc;C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"

cmake -S . -B build_sycl -G Ninja -LA ^
  -D CMAKE_BUILD_TYPE=Release ^
  -D ENABLE_CUDA=OFF -D ENABLE_CPU=OFF -D ENABLE_HIP=OFF -D ENABLE_SYCL=ON ^
  -D SYCL_TARGETS="spir64,spir64_gen" ^
  -D SYCL_AOT_DEVICE="bmg-g21" ^
  -D SYCL_SUBGROUP_SIZE=16 ^
  -D VAPOURSYNTH_INCLUDE_DIRECTORY="%cd%\vapoursynth\include" ^
  -D CMAKE_CXX_COMPILER=icx ^
  -D CMAKE_CXX_FLAGS="/EHsc -ffast-math -mavx"

cmake --build build_sycl --verbose
cmake --install build_sycl --prefix install
```

### GitHub Actions 自动发布
- `.github/workflows/windows.yml` 已配置自动构建：
  - **`push` 触发**：自动打包并更新 `alpha` 预发布版（`VapourSynth-BM3DSYCL-alpha.7z` 与 `SYCL-Runtime-alpha.7z`）。
  - **`Run workflow` 触发**：填入 `tag` 版本号后，自动打包并发布为正式 Release。

---

## 七、协议与致谢

- 上游原项目：[WolframRhodium/VapourSynth-BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA)
- 算法参考：[VapourSynth-BM3D](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D)
- 开源协议：遵循 [GPL-2.0 License](LICENSE)
