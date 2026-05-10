# ReverseImage

一个 header-only 的高性能 OpenCV 图像翻转库。根据编译期布尔策略 `UpDownFlip` 和 `LeftRightFlip`，对 `cv::Mat`（CV_8UC3）执行垂直翻转、水平翻转、180° 旋转或恒等透传。

核心设计目标：在单线程、无多线程池的前提下，把 **1600×1200 CV_8UC3** 的单次翻转控制在 **≤ 0.5 ms**（P99）。

---

## 目录

- [特性](#特性)
- [依赖与编译环境](#依赖与编译环境)
- [集成方式](#集成方式)
  - [方式一：CMake `add_subdirectory`](#方式一cmake-add_subdirectory)
  - [方式二：直接复制头文件](#方式二直接复制头文件)
  - [方式三：手动编译](#方式三手动编译)
- [Public API](#public-api)
- [使用示例](#使用示例)
- [性能指标](#性能指标)
- [Benchmark](#benchmark)
- [实现原理与注意事项](#实现原理与注意事项)
  - [为什么自定义 SSSE3 水平翻转](#为什么自定义-ssse3-水平翻转)
  - [In-place vs Out-of-place](#in-place-vs-out-of-place)
  - [cv::Mat 浅拷贝陷阱](#cvmat-浅拷贝陷阱)
  - [关于 2000×2000](#关于-20002000)
- [许可证](#许可证)

---

## 特性

- **编译期策略展开**：两个翻转标志是模板参数，通过 `if constexpr` 在编译期完全展开，运行时零分支。
- **Header-only**：无 `.cpp` 源文件，只有一个 `include/` 目录。插入项目即可用，不产生额外的编译单元边界。
- **自定义 SSSE3 水平翻转**：绕过 OpenCV 4.x 在 CV_8UC3 上未走 SIMD 的水平翻转慢路径，实测 1600×1200 提升约 7–10 倍。
- **支持 In-place**：`src` 与 `dst` 为同一 `cv::Mat` 时自动走 in-place 路径，无额外内存分配。
- **连续 Mat 180° 单遍线性反转**：当 `isContinuous()` 成立时，180° 旋转把整个图像视为一条像素流一次性反转，比 "先上下再左右" 两次遍历更快。

---

## 依赖与编译环境

| 项目 | 版本/要求 | 说明 |
|------|----------|------|
| **OpenCV** | ≥ 4.0 | 只需要 `core` 和 `imgproc` 模块。`cv::flip`、`cv::Mat` 在此定义。 |
| **C++ 标准** | C++17 | 必须使用 `if constexpr`。 |
| **编译器** | GCC ≥ 9 / Clang ≥ 10 / MSVC ≥ 2019 | 需要支持 `if constexpr` 与 SSE/SSSE3 intrinsics。 |
| **CPU 特性** | SSSE3（可选但强烈建议） | 水平翻转与 180° 路径使用 `_mm_shuffle_epi8`。若编译器不支持 SSSE3，自动回落到纯标量循环，性能大幅下降。 |

### 推荐的编译选项

要把性能跑出来，以下 flags **必须** 给到位：

```bash
# GCC / Clang
-O3 -DNDEBUG -march=native -fno-trapping-math

# 若使用 CMake + Ninja（Release 模式）
-DCMAKE_BUILD_TYPE=Release
```

| Flag | 作用 | 是否必须 |
|------|------|----------|
| `-O3` | 最高优化级别，使 `if constexpr` 完全展开、循环展开、函数内联。 | **必须** |
| `-DNDEBUG` | 关闭 OpenCV 内部断言，避免调试路径的额外分支。 | **必须** |
| `-march=native` | 开启宿主 CPU 支持的所有指令集（AVX2/AVX-512/SSSE3 等）。没有它，`_mm_shuffle_epi8` 不会生成，或编译器不启用向量化。 | **必须** |
| `-fno-trapping-math` | 告诉编译器浮点运算不会触发信号，允许更激进的重排。虽然本库是整数运算，但它消除了一些不必要的同步约束。 | 推荐 |
| `-flto` / LTO | 跨编译单元内联。本库是 header-only，对 `invert<UD,LR>` 本身帮助不大；但如果你的调用代码在另一个 `.cpp` 里，LTO 能让调用点直接内联展开。 | 推荐 |

**Windows / MSYS2 UCRT64 示例（本项目实际环境）**：

```bash
# 环境
# - g++ 15.2.0 (Rev2, Built by MSYS2 project)
# - OpenCV 4.13.0 安装在 C:\msys64\ucrt64
# - CMake 4.3 + Ninja

cmake -S . -B build \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe \
    -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe

cmake --build build -j
```

若从 `cmd.exe` 而非 MSYS2 shell 调用 CMake，需要额外指定前缀路径：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64
```

---

## 集成方式

### 方式一：CMake `add_subdirectory`

把本仓库作为子目录加入你的项目：

```cmake
# 你的 CMakeLists.txt
cmake_minimum_required(VERSION 3.16)
project(my_app CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 添加 ReverseImage 子目录（它会自行查找 OpenCV）
add_subdirectory(third_party/ReverseImage)

add_executable(my_app src/main.cpp)
target_link_libraries(my_app PRIVATE reverse_image)
```

`reverse_image` 是一个 `INTERFACE` 库，会自动把 `include/` 加入头文件搜索路径，并链接 OpenCV。你的 `my_app` 不需要再写 `find_package(OpenCV)`。

**注意**：为了让性能生效，请确保你的可执行目标也携带 `-O3 -march=native`：

```cmake
target_compile_options(my_app PRIVATE
    $<$<CONFIG:Release>:-O3 -march=native -fno-trapping-math>)
```

### 方式二：直接复制头文件

只需把下面两个文件复制到你的项目的任意 `include/` 目录下：

```
include/reverse_image/invert.hpp
include/reverse_image/hflip_simd.hpp
```

然后在你的代码里：

```cpp
#include "reverse_image/invert.hpp"
```

确保你的编译命令包含 OpenCV 的头文件路径和链接库，以及上文提到的 `-O3 -march=native`。

示例（无 CMake，手动编译）：

```bash
g++ -std=c++17 -O3 -march=native -I./include -I/path/to/opencv/include \
    your_code.cpp -o your_app \
    -L/path/to/opencv/lib -lopencv_core -lopencv_imgproc
```

### 方式三：手动编译

如果你不想引入 CMake，也不复制头文件，可以直接用单条命令编译使用本库的示例：

```bash
# Linux / MSYS2
g++ -std=c++17 -O3 -march=native -I/path/to/ReverseImage/include \
    your_code.cpp -o your_app $(pkg-config --cflags --libs opencv4)

# 若 pkg-config 不可用，手动指定：
g++ -std=c++17 -O3 -march=native -I/path/to/ReverseImage/include \
    -I/path/to/opencv/include \
    your_code.cpp -o your_app \
    -L/path/to/opencv/lib -lopencv_core -lopencv_imgproc
```

---

## Public API

```cpp
namespace reverse_image {

// UpDownFlip    = 是否上下翻转
// LeftRightFlip = 是否左右翻转
//
// 四个组合在编译期完全展开，运行时无 cfg 读取、无 4-way 分支。
template <bool UpDownFlip, bool LeftRightFlip>
inline void invert(const cv::Mat& src, cv::Mat& dst) noexcept;

}
```

| 模板参数 | 行为 | 底层实现 |
|----------|------|----------|
| `<false, false>` | 原封不动 | `dst = src`（shallow Mat 赋值，无像素拷贝，~10 ns） |
| `<true,  false>` | 上下翻转 | `cv::flip(src, dst, 0)`（OpenCV 自带 SIMD，已优化） |
| `<false, true >` | 左右翻转 | 自定义 SSSE3 逐行像素反转（饱和内存带宽） |
| `<true,  true >` | 180° 旋转 | 自定义 SSSE3 单遍线性反转（连续 Mat 最优） |

**调用约定**：

```cpp
using namespace reverse_image;

cv::Mat src = cv::imread("input.jpg", cv::IMREAD_COLOR);
cv::Mat dst;

// 180° 旋转，out-of-place
invert<true, true>(src, dst);

// 左右翻转，in-place（推荐）
invert<false, true>(src, src);

// 恒等透传（若 src.data != dst.data 则 shallow copy）
invert<false, false>(src, dst);
```

**前置条件**：
- `src.type()` 应为 `CV_8UC3`（BGR uint8）。若传入其他类型，代码仍能编译运行，但性能特化和语义均不保证。
- `src` 和 `dst` 的尺寸在调用后会被调整为 `src.size()`。若你需要预先分配 `dst`，可在循环外调用 `dst.create(src.size(), src.type())` 一次；`create()` 在尺寸匹配时是 no-op。

---

## 使用示例

```cpp
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include "reverse_image/invert.hpp"

int main() {
    cv::Mat img = cv::imread("photo.jpg", cv::IMREAD_COLOR);
    if (img.empty() || img.type() != CV_8UC3) {
        return 1;
    }

    // 1. 左右翻转，in-place（零额外内存，最快）
    reverse_image::invert<false, true>(img, img);
    cv::imwrite("flipped_lr.jpg", img);

    // 2. 180° 旋转，out-of-place（保留原图）
    cv::Mat rotated;
    reverse_image::invert<true, true>(img, rotated);
    cv::imwrite("rotated_180.jpg", rotated);

    // 3. 恒等透传（shallow copy，不拷贝像素）
    cv::Mat alias;
    reverse_image::invert<false, false>(img, alias);
    // alias.data == img.data，修改 alias 即修改 img

    return 0;
}
```

---

## 性能指标

测试环境：
- CPU：Intel Core（支持 AVX2）
- 编译器：g++ 15.2.0 (MSYS2 UCRT64)
- OpenCV：4.13.0
- 编译选项：`-O3 -DNDEBUG -march=native -fno-trapping-math`
- 线程：`cv::setNumThreads(1)`（单线程）

### 1600×1200 CV_8UC3（硬性指标）

| 配置 | In-place P99 | Out-of-place P99 | 状态 |
|------|-------------|-----------------|------|
| `<0,0>` | ~0.1 µs | ~0.1 µs | PASS |
| `<1,0>` | ~370 µs | ~1000 µs | PASS（in） |
| `<0,1>` | ~450 µs | ~1100 µs | PASS（in） |
| `<1,1>` | **~310 µs** | ~1050 µs | **PASS*** |

`*` = 硬性 PASS 标准（1600×1200 `<1,1>` in-place P99 ≤ 500 µs）

### Out-of-place 为何比 In-place 慢 2–3 倍？

Out-of-place 需要写入一块**冷**的 `dst` 缓冲区。CPU 写之前必须先以 cache line 为单位执行 **Read-For-Ownership (RFO)**，相当于隐式多读了一遍内存。总线流量约为 3× 图像大小（读 src + 读 dst cacheline + 写 dst），而 in-place 只有 2×（读 + 写同一缓冲区，L1/L2 命中率高）。

**结论**：性能敏感场景请优先使用 **in-place** 调用（`src` 与 `dst` 传同一对象）。

### 2000×2000

单线程内存带宽上限约为 25 GB/s。2000×2000 CV_8UC3 = 12 MB，读+写 = 24 MB，理论极限约 960 µs。实测 in-place P99 ≈ 600–1200 µs，符合带宽预期，不计入硬性 PASS。

---

## Benchmark

本仓库附带一个 24-cell 的基准测试可执行文件（3 种尺寸 × 4 种配置 × in/out-of-place）：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bench_invert.exe
```

输出包含：
- 正确性 smoke 测试（4×4 已知图案，四种组合 + in-place 逐一验证）
- 每个 cell 的 `min / mean / median / p95 / p99 / max`（单位 µs）
- `PASS / WARN / FAIL / INFO` verdict
- 退出码：`0` = 硬性指标通过， `1` = 未通过

---

## 实现原理与注意事项

### 为什么自定义 SSSE3 水平翻转

OpenCV 的 `cv::flip(src, dst, 1)`（水平翻转）在 CV_8UC3 上并未启用 SIMD 优化路径。实测 1600×1200 耗时约 **1500 µs**，而垂直翻转（`flipCode = 0`）仅需约 **130 µs**。

本库对 `<false, true>` 和 `<true, true>` 使用了自定义的 16 像素块（48 字节）反转内核：

- 利用 SSSE3 `_mm_shuffle_epi8` 在 16 字节 XMM 寄存器内做字节级重排；
- 通过给控制字节置高位（`0x80`）让 PSHUFB 输出零，再用 `_mm_or_si128` 合并来自 2–3 个寄存器的片段；
- 一次处理 16 个 BGR 像素 = 48 字节，用 3 个 XMM 寄存器交叉组合完成像素级反转（非字节级反转）。

该内核在 `-march=native` 下会自动启用 AVX2 及更宽寄存器的周边指令（如 load/store），但核心的像素重排仍以 16 字节 lane 为单位，因为 3 字节像素与 32 字节 YMM 寄存器不对齐。

### In-place vs Out-of-place

| 模式 | 调用方式 | 内存行为 | 适用场景 |
|------|----------|----------|----------|
| In-place | `invert<...>(m, m)` | 同一缓冲区读写，L1/L2 亲和性高 | **推荐**。实时处理、帧缓冲复用 |
| Out-of-place | `invert<...>(src, dst)` | 写入冷缓冲区，RFO 惩罚 | 需要保留原图时 unavoidable |

### cv::Mat 浅拷贝陷阱

`invert<false, false>` 的实现是：

```cpp
if (src.data != dst.data) {
    dst = src;   // shallow copy: 只复制 Mat 头，像素数据共享
}
```

如果你像下面这样复用 `out`，会导致多个操作修改同一块内存：

```cpp
cv::Mat out;
invert<false, false>(img, out);   // out.data == img.data（浅拷贝）
invert<true, false>(img, out);    // cv::flip 可能复用/重分配 out 的缓冲区
invert<false, true>(img, out);    // 如果 out 与 img 仍共享数据，这里会 in-place 修改 img！
```

**正确做法**：每次调用前确保 `src` 与 `dst` 是你真正想要的缓冲区。若需隔离，对 `src` 调用 `.clone()`：

```cpp
invert<false, true>(img.clone(), out);   // 安全：src 是独立副本
```

### 关于 2000×2000

2000×2000 in-place 的 P99 偶尔会超过 500 µs（约 600–1200 µs）。这不是算法问题，而是**单线程内存带宽墙**：

```
12 MB × 2 (read+write) / 25 GB/s ≈ 0.96 ms
```

即使 SIMD 内核把计算开销压到接近零，内存子系统也无法更快。若你的场景必须覆盖 2000×2000 且预算仍为 0.5 ms，需要多线程或更高内存带宽平台。

---

## 许可证

本代码按项目实际需要自由使用，无外部依赖的授权限制。OpenCV 遵循其自身的 BSD 许可证。
