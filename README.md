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
| `crates/cfd-mcp` | stdio MCP 服务端（rmcp + tokio + schemars，Phase 3 接入协议层），按 `config/state/runner/tools/mesh_gen/render` 拆分 |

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
```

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
未实现功能（MCP 协议层、瞬态 PIMPLE、MRF、`.pvd`）一律返回结构化
`NotImplemented` 错误，不做假配置；自 Phase 3 起推进 MCP 闭环。
