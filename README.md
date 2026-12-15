# openflow-rs

开源 2D 有限体积法（FVM）流体仿真软件：**纯 Rust 数值内核 + Fluent 级工程验证 +
SolidCraft 式 AI 闭环 MCP 控制架构**。目标收官版本 v0.7.0（含稳态/瞬态求解器、
卡门涡街动画、旋转机械 MRF 离心叶轮与完整 MCP 工具链）。

## 架构（四 Crate，职责边界严禁越界）

| Crate | 职责 |
|---|---|
| `crates/cfd-core` | 纯数值计算内核，**严格零 I/O**（不读写文件、不调子进程、不打印日志），仅通过回调/令牌与外部交互 |
| `crates/cfd-io` | 网格与场文件 I/O：Gmsh `.msh` 4.1 解析（含多区域 2D Physical Surface）、VTK/VTU 写出、ParaView `.pvd` 时间序列导出；`case.toml`/JSON 解析 |
| `crates/cfd-cli` | 命令行入口，与 MCP 共用同一 `CaseDefinition` 声明式配置及完全一致的默认参数 |
| `crates/cfd-mcp` | stdio MCP 服务端（rmcp + tokio + schemars，独立 binary `cfd-mcp`），按 `config/state/runner/tools/mesh_gen/render/lib` 拆分 |

工程红线（Phase 0 起生效）：全程 `f64`；`thiserror` 结构化错误；生产与库代码
零 `unwrap()`/`expect()`/`panic!()`（workspace clippy lints 强制）；热循环零堆分配
（Phase 1 起）；MCP stdout 只输出合法 JSON-RPC 帧、日志走 stderr。

已固化的数值约定（详见各模块文档）：稳态 `limiter_k = 5.0`、瞬态 `1.0`；
压力 PCG 内迭代相对容差默认 `0.05`（IC(0) 预条件）；瞬态默认 BDF2；
`wall_force` 为流体作用在壁面上的力（顺流阻力 `Fx > 0`）。

外部工具：划网格与出图统一子进程调用同一 Python 环境的 `gmsh` + `matplotlib`。
解释器解析顺序：`OPENFLOW_PYTHON` → 本地 `.venv/bin/python` → `python3`。

## 快速开始

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # 若 cargo 不在 PATH
cargo test --workspace
cargo run -p cfd-cli -- default-case
cargo run -p cfd-cli -- validate-case case.toml
cargo run --release -p cfd-cli -- inspect-mesh validation/phase2/cylinder_half.msh
cargo run --release -p cfd-cli -- solve validation/phase2/cylinder_re40.toml \
    --output /tmp/cylinder_re40.vtu --summary /tmp/cylinder_re40.json
.venv/bin/python scripts/validate_phase2.py   # Phase 2 量化验收（约 7 分钟）
cargo build --release -p cfd-mcp              # MCP 服务端 binary
./target/release/cfd-mcp                      # stdio MCP（stdout 只输出 JSON-RPC）
.venv/bin/python scripts/validate_phase3.py   # Phase 3 MCP E2E 验收
```

MCP 服务端配置（环境变量）：`OPENFLOW_CASES_DIR`（算例根目录，默认
`./cases`，每算例独立子目录落盘 `case.toml`/`summary.json`/`result.vtu`）、
`OPENFLOW_PYTHON`（Gmsh/matplotlib 解释器，默认本地 `.venv/bin/python`
→ `python3`）。在 MCP 客户端中将命令指向 `target/release/cfd-mcp`
（工作目录设为仓库根）即可。工具清单（13 个）：`generate_mesh`
（channel/backward_step/cylinder/impeller/custom_geo）、`inspect_mesh`、
`create_or_update_case`、`start_simulation`（异步 + `timeout_seconds` +
取消 + `notifications/progress`）、`get_case_status`、`cancel_simulation`、
`list_cases`、`query_wall_forces`、`query_wall_torque`、`sample_line`、
`get_centerline_profile`、`export_case_result`（VTU/VTK；PVD 为 Phase 4）、
`render_case_result`（velocity/pressure/streamlines/residuals/centerline/
vorticity，支持 `xlim`/`ylim`；force_history/animation 为 Phase 4）。

Python 环境（Gmsh + Matplotlib）：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install gmsh matplotlib
.venv/bin/python -c "import gmsh, matplotlib"
```

> 注意：Python `gmsh` 需要系统库 `libGLU.so.1`（Ubuntu 包 `libglu1-mesa`）。
> 缺失时 import 会失败；安装系统包需要管理员批准，项目不会静默跳过该验证。

## 分阶段路线与验收

| Phase | 交付 | 量化验收门禁 | Tag |
|---|---|---|---|
| 0 | 骨架与工程底座：4-crate workspace、Git/CI、`CaseDefinition`/`SolveControl`、环境检查 | fmt/clippy/test 全绿；确认 Gmsh 可导入 | v0.1.0 |
| 1 | 稳态双路径内核与加速（结构化方腔基准 + 非结构化 SIMPLE、扩展 LSQ、Venkatakrishnan、Rhie-Chow、IC(0)+PCG、inletOutlet、后处理） | Ghia 方腔 Re=100/400/1000；38.7° 倾斜与 AR=8 网格收敛至 <1e-6 且 IC(0)/0.05 内迭代显著下降；Poiseuille `Fx>0` | v0.4.0 |
| 2 | 真实 Gmsh 稳态几何（后台阶 1:2 突扩、圆柱绕流 Re=20/40） | 后台阶 Re=100 `xr/h≈2.85–3.2`；圆柱 Re=20/40 `Cd`/`Lw/D` 达标 | v0.4.1 |
| 3 | SolidCraft 式 MCP 闭环（多算例 CaseManager、异步/进度/取消、网格/后处理/无头出图） | 真实 stdio JSON-RPC E2E 全链路 | v0.5.0 |
| 4 | 瞬态 PIMPLE 与卡门涡街（BDF1/BDF2、时间一致 Rhie-Chow、`.pvd`、GIF） | Couette 时间收敛阶 ≈1/≈2；圆柱 Re=100 `St∈[0.162,0.175]` 等 | v0.6.0 |
| 5 | 旋转机械 MRF 与 2D 离心叶轮（多区域 CellZone、绝对速度 MRF、叶片扫掠通量、wall_torque） | Taylor-Couette 扭矩误差 <2.5%；叶轮 `0<η<1`；MCP E2E | v0.7.0 |

## 当前状态

**Phase 1 已验收（`v0.4.0`，2026-12-15）**：稳态双路径内核落地于
`cfd-core`（零 I/O）：

- 非结构化面基 `UnstructuredMesh` SIMPLE：扩展邻居模板 LSQ 梯度
  （Tri3 误差收敛有单元测试）、Van Leer/二阶迎风延迟修正 +
  Venkatakrishnan 限制器（稳态 `limiter_k=5.0`）、Rhie-Chow 插值、
  过松弛非正交扩散分解、动量 BiCGSTAB、压力 PCG + CSR IC(0)
  （仅下三角 `L`、对角偏移兜底，Jacobi 可切换）、默认
  `pressure_inner_tolerance=0.05`、压力出口 `inletOutlet` 回流稳定化
  与回流面诊断、与网格加密无关的残差归一化。强非正交网格
  （>10°）自动启用 2 轮非正交校正器（38.7° 倾斜网格单校正器会发散，
  实测后固化的经验）。
- 结构化方腔基准（Van Leer TVD，仅内部回归对照）。
- 后处理 `postprocess.rs`：`wall_force`（流体作用在壁面上，
  顺流 `Fx>0`）、壁面法向有限差分切应力
  `tau_w = mu (u_P-u_w)_parallel / d_perp`、质量守恒与出口回流诊断；
  `wall_torque` 接口含 `-mu*omega` 曲率修正（Phase 5 验证）。

量化验收（`scripts/validate_phase1.py` 可复现，明细见
[`validation/phase1.json`](validation/phase1.json)，图见 `figures/`）：

| 算例 | 结果 |
|---|---|
| Ghia 方腔 96×96 非结构化 Re=100/400/1000 | 残差 <1e-6；max\|Δu\| = 0.0033/0.0048/0.0102，max\|Δv\| = 0.0073/0.0025*/0.0043（*Re=400 剔除 Ghia 已知异常点 v(0.9063)=-0.23827，含该点 max\|Δv\|=0.145，如实记录） |
| Ghia 方腔 96×96 结构化 Re=100/400/1000 | 残差 <1e-6；max\|Δu\| = 0.0033/0.0043/0.0086，max\|Δv\| = 0.0074/0.0024*/0.0043 |
| 38.7° 倾斜方腔 Re=100（48×48） | 364 步收敛至 9.9e-7 |
| AR=8 各向异性方腔 Re=100（16×128） | 两组均收敛 <1e-6（外迭代均为 1338）；压力内迭代/外步 IC(0)+0.05 为 16.6，Jacobi+0.01 为 339.3，**降低 20.4×** |
| Poiseuille 管道 4×1（80×20） | 上下壁 `Fx` 均为正，总 `Fx=0.4776`（解析 0.48，误差 0.50%），质量相对不平衡 1.3e-8，出口回流面 0 |

工程门禁：`cargo fmt --check`、`cargo clippy --workspace --all-targets
-- -D warnings`、`cargo test --workspace` 全绿。Phase 0 环境与门禁明细见
[`validation/phase0.json`](validation/phase0.json)。

**Phase 2 已验收（`v0.4.1`，2026-12-15）**：真实 Gmsh 稳态几何落地：

- `cfd-io` 实现 Gmsh `.msh` 4.1 ASCII 解析（节点、Tri3/Quad4、Physical
  命名、entity 映射；物理曲线→边界 patch、物理曲面→cell_zones，为
  Phase 5 多区域 MRF 预留；二进制/不支持单元类型结构化报错）与稳态
  VTU 写出（ParaView 可读，cell data `u/v/p/velocity`）；`.pvd` 仍为
  Phase 4 的结构化 `NotImplemented`。
- `CaseDefinition` 新增 per-patch 边界赋值（wall/inlet/pressure_outlet/
  symmetry、抛物线入口剖面、参考长度/速度），CLI 与 MCP 共用；未赋值
  patch 按名称推断。CLI 新增 `inspect-mesh` 与 `solve`（case.toml/JSON +
  `.msh` → JSON summary + VTU）。
- 算例固化于 `validation/phase2/`（case.toml + 代表性 `.msh` 入库，
  共约 2.4 MB；`scripts/generate_phase2_meshes.py` 用 Gmsh Python API
  可复现生成，`scripts/validate_phase2.py` 全量验收）。

量化验收（明细见 [`validation/phase2.json`](validation/phase2.json)，
图 `figures/phase2_backward_step.png`、`figures/phase2_cylinder.png`；
三算例残差均 <1e-6、出口回流面均为 0、质量相对不平衡 ≤2.3e-9）：

| 算例 | 网格 | 结果 | 门禁/参考 |
|---|---|---|---|
| 后台阶 1:2，`Re_D=U_mean·2h/ν=100`（`Re_h=50`），抛物线入口 | 20,160 Quad4 | `xr/h=2.904`（下壁 τw 变号），1064 步 | [2.85, 3.2]；Erturk 2.922 |
| 圆柱镜像半域 Re=20（阻塞比 D/30） | 22,349 Tri3 | `Cd=2.096`（压 1.261+粘 0.835），`Lw/D=0.948`，1689 步 | Cd [2.00, 2.15]，Lw/D [0.90, 0.95]；Dennis & Chang 2.05/0.94 |
| 圆柱镜像半域 Re=40 | 22,349 Tri3 | `Cd=1.560`（压 1.022+粘 0.538），`Cl=0`（镜像对称精确），`Lw/D=2.307`，1172 步 | Cd [1.50, 1.61]，Lw/D [2.20, 2.35]；Dennis & Chang 1.52/2.35 |

口径说明：`Lw` 自圆柱后缘（`x=D/2`）量至中心线 `u=0` 交点；半域
`Fx` 加倍得全圆柱阻力，半域 `Fy` 与镜像相消故 `Cl=0`。圆柱算例
case 级动量松弛 0.8（共享默认 0.7，粗网格核查 Cd 不变、迭代近半）。
未实现功能（瞬态 PIMPLE、MRF、`.pvd`）一律返回结构化
`NotImplemented` 错误，不做假配置。

**Phase 3 已验收（`v0.5.0`，2026-12-15）**：SolidCraft 式 MCP 闭环落地：

- `cfd-mcp` 为真实 rmcp（3.14）+ tokio + schemars stdio 服务端（独立
  binary `cfd-mcp`，启动方式见快速开始）；stdout 严格只输出 JSON-RPC 帧，
  诊断全走 stderr（E2E 逐行断言）。模块保持
  `config/state/runner/tools/mesh_gen/render/lib` 拆分。
- 多算例 `CaseManager` 一步到位：唯一 `case-0001…`/`mesh-0001…` id、
  独立工作目录（`$OPENFLOW_CASES_DIR` 或 `./cases/<id>/`，落盘
  `case.toml`/`summary.json`/`result.vtu`）、
  Created/Running/Completed/Failed/Cancelled 状态机；后台
  `spawn_blocking` 求解，`SolveControl` 取消令牌 + 进度回调，支持
  `timeout_seconds`（超时取消并等待求解线程退出）、随时取消、只读查询
  不阻塞；带 `progressToken` 时推送 `notifications/progress`。
- 13 个工具真实实现（稳态范围）：网格模板 channel/backward_step/
  cylinder/impeller（叶轮为真实几何网格：hub 眼入口、外缘出口、径向
  叶片，MRF 求解属 Phase 5）+ custom_geo；后处理
  wall forces/torque（含 `-mu*omega` 修正）、sample_line、
  centerline（最近单元 LSQ 重构采样）；导出 VTU/legacy VTK（PVD 为
  Phase 4 结构化报错）；matplotlib 无头出图 velocity/pressure（1%–99%
  分位数截断）/streamlines/residuals/centerline/vorticity（对称
  `RdBu_r` 截断并在色标注明），支持 `xlim`/`ylim` 局部放大；
  force_history/animation 为 Phase 4 结构化报错。瞬态/MRF 算例定义可
  接收，求解返回标注 Phase 4/5 的结构化 `not_implemented` 错误。
- Python 子进程规范：Gmsh 划网格与 matplotlib 出图统一子进程，
  解释器 `OPENFLOW_PYTHON` → 本地 `.venv/bin/python` → `python3`，
  180 s 超时 + 进程终止；缺 gmsh/libGLU 返回含修复提示的结构化错误，
  不吐原始堆栈。

量化验收（`scripts/validate_phase3.py` 真实 stdio JSON-RPC E2E 可复现，
明细见 [`validation/phase3.json`](validation/phase3.json)，图
`figures/phase3_cylinder_velocity.png`、
`figures/phase3_cylinder_vorticity.png`；E2E 全程约 26 s，不含 release
构建）：

| 步骤 | 实测结果 |
|---|---|
| initialize / tools/list | 协议 2025-06-18；13 工具齐备且 inputSchema 均为 object schema；stdout 每行合法 JSON-RPC |
| generate_mesh(cylinder) → inspect_mesh | 7,586 Tri3（较 Phase 2 的 22,349 粗化以控制 E2E 时长，surface/near/wake = 0.03/0.07/0.14）；patch/cell_zones/非正交角/长宽比齐备 |
| 异步求解 Re=20 | `start_simulation` 1.3 ms 返回 running；571 步、11.0 s 收敛至残差 9.98e-7，出口回流面 0，质量相对不平衡 3.1e-10；收到 29 条 `notifications/progress`（token 一致、单调）；运行期状态轮询最大耗时 1.2 ms（不阻塞） |
| query_wall_forces | `Cd=2.0837`（半域 `symmetry_multiplier=2`），落在 Phase 2 门禁 [2.00, 2.15] 内，与细网格 2.0959 相差 0.0123；`Fx>0` |
| torque / sample_line / centerline | 扭矩有限（半域加倍 -0.270）；中心线回流区 `u_min=-0.159`，x=8 处尾迹恢复 u=0.493 |
| export / render | VTU 1,247,082 B、VTK 1,219,851 B；velocity/pressure/streamlines/vorticity/residuals/centerline 六种 PNG 均非空（1500×900，66–287 KB）；PVD 与 animation 返回 Phase 4 结构化错误 |
| 其它模板 / custom_geo | channel 400 Quad4、backward_step 1,260、impeller 2,740（inlet/outlet/blades patch 齐备）、custom_geo 486 单元均生成并可 inspect |
| 取消 / 超时 / 瞬态 | 运行中取消 → `cancelled` 且进程不挂死；`timeout_seconds=1` → `failed` + timeout 错误；瞬态算例 → Phase 4 结构化错误 |
| gmsh 缺失 | `OPENFLOW_PYTHON=/usr/bin/python3`（无 gmsh）→ 结构化错误含 pip 安装与 `libglu1-mesa` 修复提示，无原始堆栈 |

工程门禁：`cargo fmt --check`、`cargo clippy --workspace --all-targets
-- -D warnings`、`cargo test --workspace`（65 个测试）全绿。依赖说明：
rmcp 3.14 要求 Rust ≥1.88、schemars 1.x，workspace `rust-version`
相应提升至 1.88。
